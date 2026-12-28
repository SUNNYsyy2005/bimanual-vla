"""Read-only acquisition of stationary overhead RGB-D and right CAN observations."""
from collections import deque
from pathlib import Path
import tempfile
import time

import numpy as np

from . import mounts, rgbd, right_arm, wrist, wrist_tracking as tracking

ROOT = Path.home() / ".local/share/bimanual-vla/wrist-tracking"
FRAMES = 5


def create_session():
    ROOT.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=time.strftime("%Y%m%d-%H%M%S-"), dir=ROOT))


def save(directory, number, sample):
    tracking.validate(sample)
    target = directory / f"pose-{number:02d}.npz"
    with target.open("xb") as handle:
        np.savez_compressed(handle, q=sample.q, raw=sample.raw, color=sample.color,
                            T=sample.camera, K=sample.intrinsics, devices=sample.devices)


def load(directory):
    files = sorted(directory.glob("pose-*.npz"))
    if not 1 <= len(files) <= tracking.MAX_POSES:
        raise ValueError("Choose a tracking session containing pose-*.npz")
    samples = []
    for file in files:
        with np.load(file, allow_pickle=False) as data:
            sample = tracking.Sample(data["q"], data["raw"], data["color"], data["T"],
                                     data["K"], tuple(data["devices"].tolist()))
        tracking.validate(sample, samples[0] if samples else None)
        samples.append(sample)
    return samples


class StablePoses:
    def __init__(self, camera):
        self.camera = camera
        self.frames = deque(maxlen=FRAMES)
        self.accepted = []

    def push(self, frame, before, after):
        stamp = frame.timestamp_s
        if (not before[0] <= stamp <= after[0] or
                max(stamp - before[0], after[0] - stamp) > .1):
            self.frames.clear()
            return None, "Camera / CAN time gap exceeds 100 ms"
        if self.frames:
            elapsed = stamp - self.frames[-1][0].timestamp_s
            if elapsed <= 0 or elapsed > .25:
                self.frames.clear()
            elif elapsed < .085:
                # Still check motion between the frames used for depth voting.
                reference = self.frames[0][1]
                drift = np.maximum(abs(before[1] - reference), abs(after[1] - reference))
                if drift[:6].max() > .003 or drift[6] > .0006:
                    self.frames.clear()
                    return None, "Arm or gripper moving · waiting for stable feedback"
                return None, "Checking stability…"
        self.frames.append((frame, before[1], after[1]))
        joints = np.stack([q for _, a, b in self.frames for q in (a, b)])
        spread = np.ptp(joints, axis=0)
        if (not np.isfinite(joints).all() or spread[:6].max() > .003 or spread[6] > .0006):
            self.frames.clear()
            return None, "Arm or gripper moving · waiting for stable feedback"
        if len(self.frames) < FRAMES:
            return None, f"Checking stability  {len(self.frames)}/{FRAMES}"
        q = np.median(joints, axis=0)
        pose = mounts.transforms(q)["link5"]
        if any(not tracking.distinct(pose, old) for old in self.accepted):
            return None, "Repeated pose · need 25 mm or 12° link5 separation"
        raw = np.stack([item[0].points_xyz_m for item in self.frames])
        valid = rgbd.valid(raw)
        # Keep a real sample on the middle RGB exposure, with three-frame support.
        middle = FRAMES // 2
        good = valid[middle] & (np.sum(valid & (abs(raw[..., 2] - raw[middle, ..., 2]) <= .005), axis=0) >= 3)
        if good.mean() < .25:
            return None, f"Stable overhead depth {good.mean():.0%} · need 25%"
        center_camera = tracking.to_local(pose[:3, 3], self.camera)
        distance = np.linalg.norm(raw[middle][good] - center_camera, axis=1)
        if np.count_nonzero(distance <= tracking.RADIUS) < rgbd.MIN_DEPTH_SAMPLES:
            return None, "Too few stable depth samples near link5 · check overhead view"
        center = self.frames[middle][0]
        cloud = raw[middle].copy()
        cloud[~good] = 0
        self.frames.clear()
        self.accepted.append(pose)
        return (q, cloud, center), f"Saved pose {len(self.accepted)}"


def collect(devices, directory, stop, notify):
    """Open the bound overhead camera. CAN access is feedback-only, even in teaching mode."""
    serial = devices["overhead"].removeprefix("serial:")
    identity = right_arm.binding()
    if identity[0] != devices["right"] or not serial.isalnum() or serial == "auto":
        raise ValueError("Apply the right CAN and overhead serial in Devices first")
    matrix = rgbd.calibration(rgbd.overhead_path(serial), serial, arm=identity[0])
    camera = rgbd.RealSenseDepthCamera(serial, width=640, height=360, fps=15)
    sampler = StablePoses(matrix)
    try:
        camera.open()
        warm = time.monotonic() + 1.
        while not stop.is_set() and len(sampler.accepted) < tracking.MAX_POSES:
            if right_arm.binding() != identity:
                raise RuntimeError("Right CAN binding changed")
            q0, _ = wrist.read_state(identity[1])
            before = time.monotonic(), q0
            frame = camera.read(timeout_ms=1000)
            q1, _ = wrist.read_state(identity[1])
            after = time.monotonic(), q1
            if stop.is_set():
                break
            if frame.timestamp_s < warm:
                notify("Warming up overhead camera", frame.color_rgb, 0)
                continue
            result, status = sampler.push(frame, before, after)
            if result is not None:
                q, raw, center = result
                sample = tracking.Sample(q, raw, center.color_rgb, matrix,
                                         np.asarray(center.intrinsics), (serial, identity[0]))
                save(directory, len(sampler.accepted), sample)
            notify(status, frame.color_rgb, len(sampler.accepted))
    finally:
        camera.close()
