"""Aligned RealSense views. Depth stays local and belongs to exactly one RGB exposure."""
import json
import os
from pathlib import Path
import threading
import time

import numpy as np
from PIL import Image

from bimanual_vla.collection.realsense_depth import RealSenseDepthCamera

CONFIG = Path.home() / ".config/bimanual-vla/rua"
DEFAULT = Path(__file__).resolve().parents[2] / "docs/calibration/overhead.json"
LABELS = {"cam_high": "Overhead", "cam_right_wrist": "Right wrist"}
MAX_DEPTH_M = 2.0
MIN_DEPTH_SAMPLES = 30


def rigid(matrix):
    t = np.asarray(matrix, dtype=float)
    if (t.shape != (4, 4) or not np.isfinite(t).all() or not np.allclose(t[3], [0, 0, 0, 1])
            or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-5)
            or abs(np.linalg.det(t[:3, :3]) - 1) > 1e-5):
        raise ValueError("Invalid camera transform")
    return t


def calibration(path, serial, wrist=False, arm=None):
    info = json.loads(path.read_text())
    if arm is not None and info.get("right_can") != arm:
        raise ValueError("Calibration belongs to a different arm")
    expected = ("right_arm_eef", "right_wrist_color_optical") if wrist else (
        "right_arm_base", "overhead_realsense_color_optical")
    if (info["status"] != "calibrated" or info["camera"]["serial"] != serial or
            (info["frames"]["eef" if wrist else "base"], info["frames"]["camera"]) != expected):
        raise ValueError(f"Camera serial or calibration mismatch: {path.name}")
    return rigid(info["transforms"]["T_eef_camera" if wrist else "T_base_camera"])


def profile_path(role, serial, arm):
    if (role not in LABELS.values() or not serial.isalnum() or not arm.startswith("serial:")
            or not arm[7:].isalnum()):
        raise ValueError("Bind the camera and right CAN by serial in Devices")
    stem = "overhead" if role == "Overhead" else "wrist"
    return CONFIG / f"{stem}-{serial}-{arm[7:]}.json"


def arm_selector():
    from bimanual_vla.hardware_config import load_hardware_config, role_selector
    return role_selector(load_hardware_config(), "right")


def overhead_path(serial):
    arm = arm_selector()
    if arm.startswith("serial:") and serial.isalnum():
        saved = profile_path("Overhead", serial, arm)
        if saved.is_file():
            return saved
    return Path(os.environ.get("RUA_OVERHEAD_CALIBRATION", DEFAULT)).expanduser()


def configured(selectors):
    serial = selectors.get("cam_high", "").removeprefix("serial:")
    if not serial or not serial.isdigit():
        return False
    path = overhead_path(serial)
    if not path.is_file():
        return False
    record = json.loads(path.read_text())
    return serial == record["camera"]["serial"] and record.get("right_can") == arm_selector()


def transform(points, matrix):
    return points @ matrix[:3, :3].T + matrix[:3, 3]


class TargetDepthError(ValueError):
    """A target lacks usable depth in this exposure."""


class Views(dict):
    """Only RGB images appear in the mapping sent to the model."""

    def __init__(self, frames, matrices):
        super().__init__((k, Image.fromarray(f.color_rgb)) for k, f in frames.items())
        self.frames = frames
        self.matrices = matrices.copy()
        self.wrist = None
        self.arm = None

    def bind_wrist(self, binding, pose):
        if binding[0] != self.arm:
            raise ValueError("Arm changed after starting the camera")
        if self.wrist is not None:
            self.matrices["Right wrist"] = pose @ self.wrist

    def cloud(self, label="Overhead"):
        raw = self.frames[label].points_xyz_m
        return transform(raw[valid(raw)], self.matrices[label])

    def measure(self, label, mask):
        raw = self.frames[label].points_xyz_m
        inside = np.asarray(mask) > 0
        if inside.shape != raw.shape[:2]:
            raise ValueError("Depth and SAM3 mask dimensions differ")
        samples = raw[inside & valid(raw)]
        if len(samples) < max(MIN_DEPTH_SAMPLES, inside.sum() * .4):
            raise TargetDepthError(f"{label}: insufficient aligned depth ({len(samples)}/{inside.sum()} pixels)")
        z = samples[:, 2]
        median = np.median(z)
        keep = abs(z - median) <= max(.01, 3 * np.median(abs(z - median)))
        if keep.sum() < MIN_DEPTH_SAMPLES or np.percentile(z, 90) - np.percentile(z, 10) > .20:
            raise TargetDepthError(f"{label}: ambiguous depth")
        return np.median(transform(samples[keep], self.matrices[label]), axis=0)


def valid(points):
    return np.isfinite(points).all(axis=-1) & (points[..., 2] > .05) & (points[..., 2] < MAX_DEPTH_M)


def check_depth(views):
    """Apply the same camera health checks at capture and during route monitoring."""
    labels = set(LABELS.values())
    if set(views.matrices) != labels or not labels.issubset(views.frames):
        raise ValueError("Both overhead and right wrist calibrations are required")
    for label in LABELS.values():
        points = views.frames[label].points_xyz_m
        usable = valid(points)
        count = np.count_nonzero(usable)
        total = usable.size
        if label == "Right wrist":
            # Exclude measured distant scenery only. Holes, NaNs and near clipping
            # still count against coverage, even when most of the frame is distant.
            distant = np.count_nonzero(np.isfinite(points).all(axis=-1)
                                       & (points[..., 2] >= MAX_DEPTH_M))
            total -= distant
            if count < MIN_DEPTH_SAMPLES:
                raise ValueError(f"{label}: insufficient depth ({count} usable pixels, "
                                 f"need {MIN_DEPTH_SAMPLES}, {distant} distant)")
        if not total or count * 4 < total:
            area = "non-distant pixels" if label == "Right wrist" else "all pixels"
            raise ValueError(f"{label}: insufficient depth "
                             f"({count}/{total} {area} usable, need 25%)")


class Stream:
    """One reader per camera. Do not pair a cached depth frame with a new RGB frame."""

    def __init__(self, selectors, fps):
        self.ids = {v: selectors[k].removeprefix("serial:") for k, v in LABELS.items()
                    if selectors.get(k) and selectors[k].lower() != "auto"}
        self.arm = arm_selector()
        serial = self.ids["Overhead"]
        self.matrices = {"Overhead": calibration(overhead_path(serial), serial, arm=self.arm)}
        self.wrist = None
        path = profile_path("Right wrist", self.ids["Right wrist"], self.arm) if "Right wrist" in self.ids else None
        if path and path.exists():
            self.wrist = calibration(path, self.ids["Right wrist"], wrist=True, arm=self.arm)
        self.cameras = {k: RealSenseDepthCamera(v, width=640, height=360,
                                               fps=30 if fps >= 30 else 15) for k, v in self.ids.items()}
        self.cv = threading.Condition()
        self.closed = False
        self.latest = {}
        self.error = None
        self.workers = []

    def start(self):
        try:
            for name, camera in self.cameras.items():
                camera.open()
                thread = threading.Thread(target=self._read, args=(name, camera), daemon=True)
                thread.start()
                self.workers.append(thread)
            self.fresh()
            return self
        except BaseException:
            self.close()
            raise

    def _read(self, name, camera):
        try:
            while not self.closed:
                frame = camera.read(timeout_ms=1000)
                with self.cv:
                    self.latest[name] = frame
                    self.cv.notify_all()
        except Exception as error:
            with self.cv:
                self.error = error
                self.cv.notify_all()

    def _pair(self, since):
        if self.closed or self.error:
            raise RuntimeError("RGB-D stream stopped. Check cameras.") from self.error
        if self.latest.keys() != self.ids.keys():
            return None
        stamps = [f.timestamp_s for f in self.latest.values()]
        if min(stamps) < since or max(stamps) - min(stamps) > .1 or time.monotonic() - min(stamps) > .5:
            return None
        return {k: self.latest[k] for k in self.ids}

    def fresh(self, *, previous_pair=None):
        started = time.monotonic()
        # Skip in-flight frames at startup. During continuous monitoring the
        # previous computation already consumed part of that interval. Require
        # both cameras to advance and both receptions to follow this request.
        since = started + .075 if previous_pair is None else max(started, previous_pair + .075)
        with self.cv:
            pair = self.cv.wait_for(lambda: self._pair(since), timeout=2)
        if not pair:
            raise RuntimeError("No fresh synchronized RGB-D frames")
        views = Views(pair, self.matrices)
        views.arm = self.arm
        views.wrist = self.wrist
        return views

    def preview(self, previous):
        with self.cv:
            frames = self._pair(0)
        if not frames:
            raise RuntimeError("RGB-D camera stalled or out of sync")
        key = max(f.timestamp_s for f in frames.values())
        return key, None if key == previous else Views(frames, self.matrices)

    def close(self):
        with self.cv:
            self.closed = True
            self.cv.notify_all()
        for thread in self.workers:
            thread.join()
        for camera in self.cameras.values():
            camera.close()
