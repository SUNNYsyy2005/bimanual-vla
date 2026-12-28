"""Piper board supports and their frames. Guide locations never enter the calibration fit."""
from functools import lru_cache

import cv2
import numpy as np

from . import planning

MOUNTS = {"Link 3 · Forearm": "link3", "Link 2 · Upper arm": "link2",
          "Link 4 · Wrist": "link4", "Link 5 · Wrist": "link5",
          "Link 6 · Flange": "link6", "Pika · Fixed housing": "gripper_base"}
# Approximate centre of the suggested mounting zone, in local millimetres.
GUIDES = {
    "link2": ((143, -15, 0), "Middle of upper arm · keep both joint ends clear"),
    "link3": ((-15, -110, 0), "Middle of forearm · align strip along the long side"),
    "link4": ((0, 0, 0), "Use a rigid bracket on Link 4 only"),
    "link5": ((0, -38, 0), "Use a rigid bracket · avoid wrist rotation gaps"),
    "link6": ((0, 0, -2), "Flange bracket only · never bridge the wrist joint"),
    "gripper_base": ((46, 0, 40), "Fixed shell · avoid optics and sliding fingers"),
}


def transforms(q):
    """Return base-to-link placements from a single 6-joint sample in radians."""
    import pinocchio as pin
    model, geometry = planning.robot()
    data = model.createData()
    pin.framesForwardKinematics(model, data, planning.configuration(q))
    return {model.frames[o.parentFrame].name: data.oMf[o.parentFrame].homogeneous.copy()
            for o in geometry.geometryObjects}


@lru_cache(maxsize=1)
def meshes():
    """Reduce the binary STLs to a display mesh. Collision geometry remains full resolution."""
    model, geometry = planning.robot()
    result = {}
    for obj in geometry.geometryObjects:
        name = model.frames[obj.parentFrame].name
        records = np.fromfile(obj.meshPath, dtype=[('n', '<f4', 3), ('v', '<f4', (3, 3)), ('flags', '<u2')],
                              offset=84)
        points = records["v"].reshape(-1, 3).astype(float)
        # Group nearby vertices on a regular grid, then discard collapsed faces.
        cell = .003 if name == "link6" else .008
        cells = np.round(points / cell).astype(int)
        keys = np.ravel_multi_index((cells - cells.min(0)).T, np.ptp(cells, axis=0) + 1)
        _, ids, count = np.unique(keys, return_inverse=True, return_counts=True)
        pts = np.stack([np.bincount(ids, weights=axis) / count for axis in points.T], axis=1)
        faces = ids.reshape(-1, 3)
        keep = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
        result[name] = pts, faces[keep]
    return result


def render(placements, mount, size, yaw, elevation, zoom, fitted=None, board=False):
    """Orthographic CAD view with a draggable orbit and a mount callout."""
    width, height = size
    image = np.full((height, width, 3), (18, 34, 49), np.uint8)
    ca, sa = np.cos(yaw), np.sin(yaw)
    ce, se = np.cos(elevation), np.sin(elevation)
    camera = np.array([[-sa, ca, 0], [se*ca, se*sa, -ce], [ce*ca, ce*sa, se]])
    vertices, faces, colors = [], [], []
    start = 0
    for name, (v, f) in meshes().items():
        t = placements[name]
        vertices.append((v @ t[:3, :3].T + t[:3, 3]) @ camera.T)
        faces.append(f + start)
        start += len(v)
        base = (245, 172, 62) if name == mount else (184, 207, 222)
        colors.append(np.broadcast_to(base, (len(f), 3)))
    points = np.concatenate(vertices)
    xy = points[:, :2]
    scale = .76 * min(np.array([width, height]) / np.maximum(np.ptp(xy, axis=0), .01)) * zoom
    center = (xy.min(0) + xy.max(0)) / 2
    origin = np.array([width/2, height/2])
    triangles = points[np.concatenate(faces)]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    visible = normals[:, 2] < 0  # image Y points down
    normals = normals[visible]
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    shade = .53 + .47 * np.maximum(normals @ np.array([.32, .48, -.81]), 0)
    rgb = (np.concatenate(colors)[visible] * shade[:, None]).astype(np.uint8)
    tri = triangles[visible]
    pixels = np.rint((tri[:, :, :2] - center) * scale + origin).astype(np.int32)
    palette = rgb.tolist()
    for index in tri[:, :, 2].mean(axis=1).argsort():
        cv2.fillConvexPoly(image, pixels[index], palette[index])
    if mount:
        t = placements[mount]
        anchor = (t[:3, :3] @ (np.asarray(GUIDES[mount][0]) * .001) + t[:3, 3]) @ camera.T
        if fitted is not None:
            world = t @ fitted
            anchor = world[:3, 3] @ camera.T
            corners = outline_points(board) @ world[:3, :3].T + world[:3, 3]
            outline = np.rint(((corners @ camera.T)[:, :2] - center) * scale + origin).astype(np.int32)
            cv2.polylines(image, [outline], True, (87, 245, 198), 2, cv2.LINE_AA)
        x, y = np.rint((anchor[:2] - center) * scale + origin).astype(int)
        if fitted is None and mount in ("link2", "link3"):
            # This is a schematic label aligned to the long axis, not a physical surface pose.
            along = (camera @ t[:3, 0 if mount == "link2" else 1])[:2]
            length = np.linalg.norm(along)
            if length > .2:
                u = along / length
                v = np.array([-u[1], u[0]])
                half = min(53, int(.063 * scale * length))
                rect = np.rint([np.array([x, y]) + u*i + v*j for i, j in
                                [(-half,-9), (half,-9), (half,9), (-half,9)]]).astype(np.int32)
                cv2.fillConvexPoly(image, rect, (255, 242, 194))
                for i in (-.65, 0, .65):
                    p = np.array([x, y]) + i * half * u
                    box = np.rint([p + 6*(k*u+l*v) for k,l in [(-1,-1),(1,-1),(1,1),(-1,1)]]).astype(np.int32)
                    cv2.fillConvexPoly(image, box, (72, 53, 28))
        color = (255, 202, 95)
        tx = 14 if x > width / 2 else width - 139
        ty = max(30, min(height - 22, y - 44))
        cv2.line(image, (x, y), (tx + 58, ty), color, 2, cv2.LINE_AA)
        cv2.circle(image, (x, y), 9, (12, 28, 45), 4, cv2.LINE_AA)
        cv2.circle(image, (x, y), 9, color, 2, cv2.LINE_AA)
        cv2.rectangle(image, (tx-4, ty-17), (tx+126, ty+8), (12, 28, 45), -1)
        cv2.putText(image, "FITTED BOARD" if fitted is not None else "MOUNT ZONE", (tx+6, ty), cv2.FONT_HERSHEY_SIMPLEX, .48, color, 1, cv2.LINE_AA)
    for i, (letter, color) in enumerate(zip("XYZ", [(255, 111, 111), (74, 220, 172), (100, 180, 255)])):
        base = np.array([42, height - 42])
        axis = camera[:2, i]
        cv2.line(image, base, np.rint(base+axis*23).astype(int), color, 2, cv2.LINE_AA)
        cv2.putText(image, letter, np.rint(base+axis*32+[-4, 4]).astype(int),
                    cv2.FONT_HERSHEY_SIMPLEX, .4, color, 1, cv2.LINE_AA)
    return image


def outline_points(board):
    w, h = (.056, .016) if board == "strip" else (.072, .072) if board else (.025, .025)
    return np.array([(-w, h, 0), (w, h, 0), (w, -h, 0), (-w, -h, 0)])


def overlay(image, intrinsics, measured, predicted, board):
    """Observed board axes and outline independently predicted from fitted hand-eye transforms."""
    import pyrealsense2 as rs

    def pixels(matrix, points):
        xyz = np.asarray(points) @ matrix[:3, :3].T + matrix[:3, 3]
        if not np.isfinite(xyz).all() or np.any(xyz[:, 2] < .01):
            return None
        if any(intrinsics.coeffs):
            # The SDK cannot project inverse Brown-Conrady. Invert its ray model locally.
            uv = xyz[:, :2] / xyz[:, 2:]
            guess = uv * [intrinsics.fx, intrinsics.fy] + [intrinsics.ppx, intrinsics.ppy]
            for _ in range(4):
                rays = np.array([rs.rs2_deproject_pixel_to_point(intrinsics, p.tolist(), 1.) for p in guess])
                guess += (uv - rays[:, :2]) * [intrinsics.fx, intrinsics.fy]
        else:
            guess = xyz[:, :2] / xyz[:, 2:] * [intrinsics.fx, intrinsics.fy] + [intrinsics.ppx, intrinsics.ppy]
        if np.isfinite(guess).all() and np.abs(guess).max() < 1e5:
            return np.rint(guess).astype(np.int32)

    if measured is not None:
        axes = pixels(measured, np.vstack((np.zeros(3), np.eye(3)*.032)))
        if axes is not None:
            for axis, color in zip(axes[1:], [(255, 72, 72), (36, 235, 149), (72, 152, 255)]):
                cv2.arrowedLine(image, axes[0], axis, color, 3, cv2.LINE_AA)
    if predicted is not None:
        outline = pixels(predicted, outline_points(board))
        if outline is not None:
            cv2.polylines(image, [outline], True, (255, 190, 50), 3, cv2.LINE_AA)
