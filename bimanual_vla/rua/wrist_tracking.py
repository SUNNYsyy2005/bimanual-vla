"""Offline dual-frame evidence for wrist attachments. No control or planner outputs."""
from dataclasses import dataclass
import math

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from . import mounts, planning, rgbd

RADIUS = .150
MATCH = .005
MIN_SHIFT = .015
MIN_POSES = 3
MAX_POSES = 12
UNKNOWN, FOLLOW, STATIC = 0, 1, 2


def distinct(a, b):
    """Count rigid poses, not elapsed frames or changes in gripper opening."""
    return (np.linalg.norm(a[:3, 3] - b[:3, 3]) >= .025 or
            Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude() >= math.radians(12))


def to_local(points, pose):
    return (points - pose[:3, 3]) @ pose[:3, :3]


@dataclass
class Sample:
    q: np.ndarray
    raw: np.ndarray
    color: np.ndarray
    camera: np.ndarray
    intrinsics: np.ndarray
    devices: tuple


@dataclass
class Evidence:
    uv: np.ndarray
    xyz: np.ndarray
    local: np.ndarray
    follow: np.ndarray
    fixed: np.ndarray
    label: np.ndarray
    votes: list


@dataclass
class View:
    sample: Sample
    pose: np.ndarray
    uv: np.ndarray
    xyz: np.ndarray
    tree: cKDTree


def prepare(sample):
    """Exclude nominal robot geometry but retain the disputed 12–13 mm shell."""
    import pinocchio as pin
    model, geometry = planning.robot()
    scene = geometry.createData()
    pin.updateGeometryPlacements(model, model.createData(), geometry, scene,
                                 planning.configuration(sample.q))
    pose = mounts.transforms(sample.q)["link5"]
    valid = rgbd.valid(sample.raw)
    xyz = rgbd.transform(sample.raw[valid], sample.camera)
    uv = np.argwhere(valid)[:, ::-1]
    # A static comparison may be far from the wrist in another frame.
    keep = np.ones(len(xyz), dtype=bool)
    for (hull, skin), placement, obj in zip(planning.surfaces(), scene.oMg, geometry.geometryObjects):
        corners = hull @ placement.rotation.T + placement.translation
        near = keep & np.all((xyz > corners.min(0) - planning.SKIN_M) &
                             (xyz < corners.max(0) + planning.SKIN_M), axis=1)
        if near.any():
            local = (xyz[near] - placement.translation) @ placement.rotation
            keep[near] = ~planning.on_surface(local, skin, obj.geometry)
    region = keep & (np.linalg.norm(xyz - pose[:3, 3], axis=1) <= RADIUS)
    return View(sample, pose, uv[region], xyz[region], cKDTree(xyz[keep]))


def visible_empty(sample, predicted):
    """Only a measured surface behind a prediction can disprove its occupancy."""
    camera = to_local(predicted, sample.camera)
    fx, fy, cx, cy = sample.intrinsics
    z = camera[:, 2]
    ids = np.flatnonzero((z > .05) & (z < rgbd.MAX_DEPTH_M))
    uv = camera[ids, :2] / z[ids, None] * [fx, fy] + [cx, cy]
    x, y = np.rint(uv).astype(int).T
    height, width = sample.raw.shape[:2]
    inside = (x >= 1) & (x < width - 1) & (y >= 1) & (y < height - 1)
    ids, x, y = ids[inside], x[inside], y[inside]
    free = np.zeros(len(z), bool)
    # A depth edge or hole at the predicted pixel is ambiguous.
    offsets = np.array([[0, 0], [0, 1], [0, -1], [1, 0], [-1, 0]])
    rays = sample.raw[y[:, None] + offsets[:, 1], x[:, None] + offsets[:, 0]]
    free[ids] = np.all(rgbd.valid(rays) & (rays[..., 2] > z[ids, None] + 2 * MATCH), axis=1)
    return free


def compare(reference, others):
    xyz = reference.xyz
    local = to_local(xyz, reference.pose)
    follow = np.zeros(len(xyz), dtype=np.int32)
    fixed = np.zeros_like(follow)
    seen, votes = [reference.pose], []
    for other in others:
        if any(not distinct(other.pose, pose) for pose in seen):
            votes.append(np.zeros(len(xyz), np.uint8))
            continue
        seen.append(other.pose)
        moved = rgbd.transform(local, other.pose)
        # Points near the rotation axis may barely move even when the wrist turns.
        shift = np.linalg.norm(moved - xyz, axis=1) >= MIN_SHIFT
        near_fixed = other.tree.query(xyz, distance_upper_bound=MATCH)[0] < MATCH
        near_moved = other.tree.query(moved, distance_upper_bound=MATCH)[0] < MATCH
        moving = shift & near_moved & ~near_fixed & visible_empty(other.sample, xyz)
        stationary = shift & near_fixed & ~near_moved & visible_empty(other.sample, moved)
        follow += moving
        fixed += stationary
        votes.append((moving * FOLLOW + stationary * STATIC).astype(np.uint8))
    required = max(2, math.ceil((len(seen) - 1) / 2))
    label = np.full(len(xyz), UNKNOWN, dtype=np.uint8)
    label[(follow >= required) & (fixed == 0)] = FOLLOW
    label[(fixed >= required) & (follow == 0)] = STATIC
    return Evidence(reference.uv, xyz, local, follow, fixed, label, votes)


def validate(sample, first=None):
    rgbd.rigid(sample.camera)
    if (sample.q.shape != (7,) or not np.isfinite(sample.q).all() or sample.raw.ndim != 3
            or sample.raw.shape[2] != 3 or sample.color.shape != sample.raw.shape
            or sample.color.dtype != np.uint8 or sample.intrinsics.shape != (4,)
            or not np.isfinite(sample.intrinsics).all() or min(sample.intrinsics[:2]) <= 0
            or not rgbd.valid(sample.raw).any()):
        raise ValueError("Invalid tracking sample")
    if first is not None and (sample.devices != first.devices or sample.raw.shape != first.raw.shape
                              or not np.allclose(sample.camera, first.camera, atol=1e-7)
                              or not np.allclose(sample.intrinsics, first.intrinsics, atol=1e-5)):
        raise ValueError("Camera, arm or calibration changed. Start a new session.")


def analyze(samples, report=lambda text: None):
    if not 1 <= len(samples) <= MAX_POSES:
        raise ValueError(f"Expected 1 to {MAX_POSES} samples")
    views = []
    for i, sample in enumerate(samples):
        validate(sample, samples[0])
        report(f"Matching robot geometry  {i+1}/{len(samples)}")
        views.append(prepare(sample))
    unique = []
    for view in views:
        if all(distinct(view.pose, other.pose) for other in unique):
            unique.append(view)
    report(f"Comparing {len(unique)} distinct link5 poses")
    return unique, [compare(ref, unique) for ref in unique]
