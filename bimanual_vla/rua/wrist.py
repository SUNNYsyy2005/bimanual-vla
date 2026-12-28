"""Read-only Piper calibration math, with a fixed board for wrist or a moving board for overhead."""
import json
import os
import socket
import struct
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from . import mounts, rgbd, right_arm

TRAIN = 12
TOTAL = TRAIN + 3
EDGE = .050


def pose(rotation, translation):
    matrix = np.eye(4)
    matrix[:3, :3], matrix[:3, 3] = rotation, np.ravel(translation)
    return rgbd.rigid(matrix)


def error(a, b):
    return (float(np.linalg.norm(a[:3, 3] - b[:3, 3]) * 1000),
            float(np.degrees(Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude())))


def coverage(samples, overhead):
    """Singular values for the two independent rotations needed by hand-eye calibration."""
    arms = np.array([a[:3, :3] for a, _ in samples[:TRAIN]])
    if len(arms) < 3:
        return 0., 0.
    if overhead:
        arms = arms.transpose(0, 2, 1)
    axes = Rotation.from_matrix(arms[0].T @ arms).as_rotvec()
    return np.linalg.svd(axes - axes.mean(0), compute_uv=False)[:2]


def predict(arm, hand, reference, overhead):
    # A = base<-mount for overhead, base<-EEF for wrist. Result is camera<-board.
    return (np.linalg.inv(hand) @ arm @ reference if overhead
            else np.linalg.inv(arm @ hand) @ reference)


def fit(samples, overhead=False):
    if len(samples) < TOTAL:
        raise ValueError(f"Need {TOTAL} distinct poses")
    if coverage(samples, overhead)[1] < .35:
        raise ValueError("Insufficient rotation diversity. Include tilts about two different axes.")
    if overhead:
        # inv(T_base_mount) T_base_camera T_camera_board = T_mount_board
        samples = [(np.linalg.inv(a), b) for a, b in samples]
    train = samples[:TRAIN]
    arms, tags = zip(*train)
    r, t = cv2.calibrateHandEye([a[:3, :3] for a in arms], [a[:3, 3] for a in arms],
                               [b[:3, :3] for b in tags], [b[:3, 3] for b in tags],
                               method=cv2.CALIB_HAND_EYE_PARK)
    hand = pose(r, t)
    if np.linalg.norm(t) > (2. if overhead else .35):
        raise ValueError("Implausible camera offset")
    world = np.asarray([a @ hand @ b for a, b in samples])
    reference = pose(Rotation.from_matrix(world[:TRAIN, :3, :3]).mean().as_matrix(),
                     world[:TRAIN, :3, 3].mean(0))
    metrics = np.array([error(reference, w) for w in world])
    if (metrics[:, 0].max() > 8 or metrics[:, 1].max() > 3 or
            metrics[TRAIN:, 0].mean() > 5):
        worst = np.argsort((metrics / [8., 3.]).max(axis=1))[::-1][:3] + 1
        raise ValueError(f"Board consistency failed. Check for slip or the wrong link. "
                         f"Inspect samples {worst.tolist()}. Max mm / deg: {metrics.max(0).round(2)}")
    return hand, reference, metrics


def read_state(name):
    """Listen only. Compare controller Cartesian feedback against the same SDK FK used by IK."""
    frames = {}
    with socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW) as bus:
        bus.bind((name,))
        deadline = time.monotonic() + .08
        while len(frames) < 7:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ValueError("Missing CAN feedback")
            bus.settimeout(remaining)
            key, size, data = struct.unpack("=IB3x8s", bus.recv(16))
            if 0x2A2 <= key <= 0x2A8 and size == 8:
                frames[key] = data
    values = np.array(struct.unpack(">12i", b"".join(frames[k] for k in range(0x2A2, 0x2A8))))
    fk = right_arm.eef(np.deg2rad(values[6:] / 1000))
    reported = pose(Rotation.from_euler("xyz", values[3:6] / 1000, degrees=True).as_matrix(),
                    values[:3] / 1e6)
    mm, deg = error(fk, reported)
    if mm > 2 or deg > 1:
        raise ValueError("CAN pose and SDK FK disagree")
    opening = struct.unpack_from(">i", frames[0x2A8])[0] / right_arm.GRIPPER_FACTOR
    return np.r_[np.deg2rad(values[6:] / 1000), opening], fk


def read_pose(name):
    return read_state(name)[1]


def board_points(tag):
    if tag in (10, 11, 12):
        center = np.array([(tag - 11) * .040, 0., 0.])
        return center + np.array([[-1., 1., 0], [1., 1., 0], [1., -1., 0], [-1., -1., 0]]) * .016
    row, col = divmod(tag - 1, 3)
    center = np.array([col - 1, 1 - row, 0.]) * .052 if tag else np.zeros(3)
    size = .040 if tag else EDGE
    return center + np.array([[-1., 1., 0], [1., 1., 0], [1., -1., 0], [-1., -1., 0]]) * (size / 2)


def _grid_edge_ratio(obj, points, k, r, t):
    """Estimate one shared edge bias in board space, keeping inter-tag spacing fixed."""
    rotation = cv2.Rodrigues(r)[0]
    homography = k @ np.column_stack((rotation[:, :2], t))
    xy = cv2.perspectiveTransform(points[None], np.linalg.inv(homography))[0].reshape(-1, 4, 2)
    edges = np.linalg.norm(xy - np.roll(xy, 1, axis=1), axis=2)
    # Cancel any common depth scale error in the initial pose using the known centres.
    centres = xy.mean(axis=1)
    nominal = obj.reshape(-1, 4, 3).mean(axis=1)[:, :2]
    a, b = np.triu_indices(len(centres), 1)
    scale = np.median(np.linalg.norm(centres[a] - centres[b], axis=1) /
                      np.linalg.norm(nominal[a] - nominal[b], axis=1))
    if not np.isfinite(scale) or scale <= 0:
        return 1.
    ratios = edges.mean(axis=1) / (.040 * scale)
    ratio = np.median(ratios)
    # Do not adapt the geometry to an isolated damaged tag or a different board.
    if not .95 <= ratio <= 1.05 or np.mean(abs(ratios - ratio) < .015) < .75:
        return 1.
    return float(ratio)


def _refine(obj, points, k, r, t):
    r, t = cv2.solvePnPRefineLM(obj, points, k, None, r.copy(), t.copy())
    projected = cv2.projectPoints(obj, r, t, k, None)[0].reshape(-1, 2)
    return r, t, np.linalg.norm(projected - points, axis=1)


class ReprojectionError(ValueError):
    pass


def estimate(corners, ids, intrinsics, grid, *, diagnostics=None):
    strip = grid == "strip"
    expected = range(10, 13) if strip else range(1, 10) if grid else (0,)
    tags = [(int(i), np.asarray(c, float).reshape(4, 2))
            for i, c in zip(ids.ravel(), corners) if i in expected]
    if not tags and ids.size:
        raise ValueError(f"Wrong board? Detected IDs {ids.ravel().tolist()[:9]}. Reset session to change board.")
    if len(tags) < (2 if strip else 3 if grid else 1) or len({tag for tag, _ in tags}) != len(tags):
        if strip:
            raise ValueError("Show at least two strip tags (IDs 10–12)")
        raise ValueError("Show at least 3 different grid tags" if grid else "Show one ID 0 tag")
    if grid and not strip and np.linalg.matrix_rank([board_points(tag)[0] - board_points(tags[0][0])[0]
                                      for tag, _ in tags], tol=1e-6) < 2:
        raise ValueError("Include tags in more than one line")
    obj = np.concatenate([board_points(i) for i, _ in tags])
    points = np.concatenate([p for _, p in tags])
    k = np.array([[intrinsics.fx, 0., intrinsics.ppx], [0., intrinsics.fy, intrinsics.ppy], [0., 0., 1.]])
    if any(np.min(np.linalg.norm(p - np.roll(p, 1, axis=0), axis=1)) < 23 for _, p in tags):
        raise ValueError("Tags too small")
    if np.any(intrinsics.coeffs):
        import pyrealsense2 as rs
        rays = np.array([rs.rs2_deproject_pixel_to_point(intrinsics, p.tolist(), 1.) for p in points])
        points = (rays @ k.T)[:, :2].copy()
    flag = cv2.SOLVEPNP_IPPE if grid else cv2.SOLVEPNP_IPPE_SQUARE
    ok, r, t = cv2.solvePnP(obj, points, k, None, flags=flag)
    if not ok or not .055 < float(t[2, 0]) < 2:
        raise ValueError("Check board distance")
    r, t, errors = _refine(obj, points, k, r, t)
    raw_mean = errors.mean()
    if grid and not strip and len(tags) >= 4 and raw_mean > .35:
        ratio = _grid_edge_ratio(obj, points, k, r, t)
        if abs(ratio - 1.) > .005:
            centres = np.repeat(obj.reshape(-1, 4, 3).mean(axis=1), 4, axis=0)
            adjusted = centres + ratio * (obj - centres)
            rv, tv, ev = _refine(adjusted, points, k, r, t)
            if ev.mean() < .85 * raw_mean and ev.max() < errors.max():
                r, t, errors = rv, tv, ev
                if diagnostics is not None:
                    diagnostics.update(edge_mm=40 * ratio, raw_mean=raw_mean)
    if not np.isfinite(errors).all() or not .055 < float(t[2, 0]) < 2:
        raise ValueError("Invalid board pose")
    if errors.max() > 2 or errors.mean() > 1:
        worst = tags[int(errors.argmax()) // 4][0]
        raise ReprojectionError(f"{len(tags)} tags · reprojection mean {errors.mean():.2f} / max {errors.max():.2f} px "
                         f"(ID {worst}) · limits 1 / 2 px. Check glare, board flatness and angle.")
    return pose(cv2.Rodrigues(r)[0], t), len(tags), errors.mean()


def estimate_frame(gray, corners, ids, intrinsics, grid, contour_detector):
    """Retry borderline frames with line-based refinement. Never drop a tag to pass."""
    info = {}
    first = failure = None
    try:
        first = estimate(corners, ids, intrinsics, grid, diagnostics=info)
    except ReprojectionError as exc:
        failure = exc
    if first is None or first[2] > .75:
        other, found, _ = contour_detector.detectMarkers(gray)
        if found is not None and sorted(found.ravel()) == sorted(ids.ravel()):
            candidate = {}
            try:
                second = estimate(other, found, intrinsics, grid, diagnostics=candidate)
            except (ValueError, cv2.error):
                pass
            else:
                if first is None or second[2] < first[2]:
                    candidate["contour"] = True
                    return second, candidate
    if failure is not None:
        raise failure
    return first, info


def stable_sample(history):
    if len(history) < 8:
        raise ValueError(f"Collecting valid frames {len(history)}/8 · keep still")
    average = []
    for i, group in enumerate(zip(*history)):
        v = np.array(group)
        mean = pose(Rotation.from_matrix(v[:, :3, :3]).mean().as_matrix(), v[:, :3, 3].mean(0))
        mm, deg = np.max([error(mean, m) for m in group], axis=0)
        limit_mm, limit_deg = (1., .4) if i == 0 else (3., 2.)
        if mm > limit_mm or deg > limit_deg:
            source = "Arm moving" if i == 0 else "Board estimate jitter"
            action = "hold the arm still" if i == 0 else "check glare, tilt or board attachment"
            raise ValueError(f"{source}: {mm:.2f}/{limit_mm:g} mm, {deg:.2f}/{limit_deg:g}° · {action}")
        average.append(mean)
    return tuple(average)


def sample_issue(samples, sample, overhead, automatic=False):
    """Only motion of the board's carrier matters, not downstream joint motion."""
    if not samples:
        return ""
    changes = [error(a, sample[0]) for a, _ in samples]
    for index, (mm, deg) in enumerate(changes, 1):
        if mm < 15 and deg < 6:
            return f"Already captured near #{index} (Δ {mm:.1f} mm, {deg:.1f}°) · change the viewpoint"
    # A fixed camera-board offset preserves relative rotation magnitudes.
    discrepancies = [abs(deg - error(b, sample[1])[1])
                     for (_, deg), (_, b) in zip(changes, samples)]
    if np.median(discrepancies) > 5:
        return "Rotation mismatch · check mount, board attachment and detections"
    if automatic and len(samples) < TRAIN:
        if min(deg for _, deg in changes) < 7:
            return f"Only {min(deg for _, deg in changes):.1f}° from a saved orientation · need at least 7°"
        if len(samples) >= 4:
            old = coverage(samples, overhead)[1]
            new = coverage(samples + [sample], overhead)[1]
            if old < .35 and new < min(.35, old + .025):
                return "Need another rotation axis · change the tilt"
    if len(samples) == TRAIN - 1 and coverage(samples + [sample], overhead)[1] < .35:
        return "Not enough angular coverage · vary another axis or undo similar poses"
    return ""


class AutoSampler:
    """One attempt per stable stop, after an additional settling interval."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.anchor = None
        self.since = None
        self.last = None
        self.attempted = False
        self.reason = ""

    def ready(self, sample, stamp, residual):
        self.reason = ""
        if sample is not None:
            if not np.isfinite(residual) or residual > .75:
                self.reason = f"Corner error {residual:.3f} px exceeds 0.75 px · adjust lighting or view"
            elif self.last is not None and stamp - self.last > .2:
                self.reason = f"Frame gap {(stamp - self.last)*1000:.0f} ms exceeds 200 ms · restarting timer"
        if sample is None or self.reason:
            self.anchor = None
            self.attempted = False
            self.last = stamp
            return False
        self.last = stamp
        if self.anchor is not None:
            mm, deg = error(self.anchor, sample[0])
            if mm > 1 or deg > .4:
                self.reason = f"Arm drift during settling: {mm:.2f}/1 mm, {deg:.2f}/0.4°"
                self.anchor = None
        if self.anchor is None:
            self.anchor, self.since, self.attempted = sample[0], stamp, False
        if self.attempted or stamp - self.since < .30:
            return False
        self.attempted = True
        return True


def save(samples, serial, binding, output, overhead=False, grid=True, mount="eef"):
    if mount != "eef" and (not overhead or mount not in mounts.GUIDES):
        raise ValueError("Invalid board mounting frame")
    hand, reference, metrics = fit(samples, overhead)
    frames = {"eef": "right_arm_eef", "base": "right_arm_base",
              "camera": "overhead_realsense_color_optical" if overhead else "right_wrist_color_optical"}
    transforms = ({"T_base_camera": hand.tolist(), "T_eef_tag": reference.tolist()} if overhead else
                  {"T_eef_camera": hand.tolist(), "T_base_tag": reference.tolist()})
    if overhead:
        frames["mount"] = mount
        transforms["T_mount_tag"] = reference.tolist()
        if mount != "eef":
            del transforms["T_eef_tag"]
    record = dict(status="calibrated", camera={"serial": serial}, right_can=binding[0],
                  frames=frames, transforms=transforms,
                  tag_edge_m=.032 if grid == "strip" else .040 if grid else EDGE,
                  board="3x1" if grid == "strip" else "3x3" if grid else "ID0",
                  train_count=TRAIN, errors_mm_deg=metrics.tolist(),
                  samples=[[a.tolist(), b.tolist()] for a, b in samples])
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".tmp")
    temp.write_text(json.dumps(record, indent=2))
    os.replace(temp, output)
    return metrics[TRAIN:].mean(0)


def main():
    import tkinter as tk
    from .calibration_ui import CalibrationWindow
    config = right_arm.load_hardware_config()
    root = tk.Tk()
    root.withdraw()
    window = CalibrationWindow(root, {k: right_arm.role_selector(config, k)
                                      for k in ("overhead", "right_wrist", "right")})
    root.wait_window(window)
    root.destroy()


if __name__ == "__main__":
    main()
