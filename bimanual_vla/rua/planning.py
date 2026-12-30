"""Sample the commanded single-step path against the Piper/Pika model and visible obstacles."""
from functools import lru_cache
from pathlib import Path
from scipy.spatial import ConvexHull, cKDTree

import numpy as np

ROOT = Path.home() / ".cache/bimanual-vla"
PIKA = ROOT / "pika-1ec7788"
URDF = PIKA / "pika_gripper_description/urdf/piper_pika_gripper_description.urdf"
PIPER = ROOT / "questVR_ws/src/Piper_ros/src"
SKIN_M = .012
# Four overhead returns by the cable on the recorded Piper/Pika link5_0
# mesh. This small region follows the wrist, not the free length of cable.
WRIST_CABLE_CENTER_M = (-.040, -.050, .005)
# External points in this patch can also be classified as robot surface.
WRIST_CABLE_RADIUS_M = .0065
WRIST_CABLE_SKIN_M = .0135
VOXEL_M = .003
EDGE_VOXEL_M = .0005
MARGIN_M = .006


@lru_cache(maxsize=1)
def robot():
    import pinocchio as pin
    if not URDF.is_file():
        raise ValueError("Missing Piper/Pika collision model. See docs/deployment/RUA.md")
    model = pin.buildModelFromUrdf(str(URDF))
    geometry = pin.buildGeomFromUrdf(model, str(URDF), pin.GeometryType.COLLISION,
                                     package_dirs=[str(PIKA), str(PIPER)])
    names = [o.name for o in geometry.geometryObjects]
    if model.nq != 8 or names != [n + "_0" for n in
            ("base_link", "link1", "link2", "link3", "link4", "link5", "link6", "gripper_base", "link7", "link8")]:
        raise ValueError("Unexpected Piper geometry")
    for i, a in enumerate(geometry.geometryObjects):
        for j in range(i):
            b = geometry.geometryObjects[j]
            if a.parentJoint != b.parentJoint and model.parents[a.parentJoint] != b.parentJoint:
                geometry.addCollisionPair(pin.CollisionPair(j, i))
    return model, geometry


def configuration(q):
    # URDF sliders retract towards the centre from maximum opening.
    offset = (float(q[6]) - .09404) / 2
    return np.r_[q[:6], offset, -offset]


class SurfaceIndex:
    """Cache vertex witnesses and a conservative cover of every mesh face."""
    max_edge = .006
    exact_band = .0005  # Retain triangle distance queries around both boundaries.

    def __init__(self, vertices, mesh):
        self.vertices = cKDTree(vertices)
        indices = [(tri[0], tri[1], tri[2])
                   for tri in map(mesh.tri_indices, range(mesh.num_tris))]
        triangles = vertices[indices]
        samples = [vertices]
        # Bisect only long edges. Midpoints stay on the original surface.
        while len(triangles):
            sides = triangles - triangles[:, [1, 2, 0]]
            length2 = np.einsum("ijk,ijk->ij", sides, sides)
            rows = np.flatnonzero(length2.max(axis=1) > self.max_edge ** 2)
            if not len(rows):
                break
            k = length2[rows].argmax(axis=1)
            a, b, c = (triangles[rows, (k+i) % 3] for i in range(3))
            mid = (a+b) / 2
            samples.append(mid)
            triangles = np.concatenate([np.stack((a, mid, c), axis=1),
                                        np.stack((b, mid, c), axis=1)])
        self.cover = cKDTree(np.concatenate(samples))

    def bounds(self, points):
        # For any point on a triangle, the barycentric average of squared
        # distances to its vertices is <= max_edge²/3. Thus the nearest
        # sample has d² <= true_distance² + max_edge²/3 (cross terms cancel).
        error2 = self.max_edge ** 2 / 3
        limit = np.sqrt((SKIN_M + MARGIN_M + self.exact_band)**2 + error2)
        upper = self.cover.query(points, distance_upper_bound=limit)[0]
        return np.sqrt(np.maximum(0., upper**2 - error2)), upper


@lru_cache(maxsize=1)
def surfaces():
    result = []
    for obj in robot()[1].geometryObjects:
        vertices = obj.geometry.vertices().copy()
        hull = vertices[ConvexHull(vertices).vertices]
        result.append((hull, SurfaceIndex(vertices, obj.geometry)))
    return result


def classify_surface(local, skin, mesh, *, geometry_name=None):
    """A nearby vertex proves proximity, but a distant vertex says nothing about a broad face."""
    import hppfcl as fcl
    tree = skin.vertices if isinstance(skin, SurfaceIndex) else skin
    inside = tree.query(local, distance_upper_bound=SKIN_M)[0] < SKIN_M
    edge = np.zeros(len(local), dtype=bool)
    pending = np.flatnonzero(~inside)
    if isinstance(skin, SurfaceIndex) and len(pending):
        low, high = skin.bounds(local[pending])
        # Never remove a point based on the cover. Preserve the original
        # mesh query for all potential self points and both threshold bands.
        band = skin.exact_band
        outer = SKIN_M + MARGIN_M
        inner = WRIST_CABLE_SKIN_M if geometry_name == "link5_0" else SKIN_M
        boundary = (low > inner + band) & (high < outer - band)
        edge[pending[boundary]] = True
        pending = pending[~boundary & (low <= outer + band)]
    request = fcl.DistanceRequest()
    identity = fcl.Transform3f()
    radius = 1e-6
    probe = fcl.Sphere(radius)
    transform = fcl.Transform3f()
    for j in pending:
        transform.setTranslation(local[j])
        gap = fcl.distance(mesh, identity, probe, transform,
                           request, fcl.DistanceResult())
        if not np.isfinite(gap):
            raise ValueError("Invalid distance to robot surface")
        distance = abs(gap + radius)
        inside[j] = distance < SKIN_M
        if (geometry_name == "link5_0" and SKIN_M <= distance < WRIST_CABLE_SKIN_M
                and np.linalg.norm(local[j] - WRIST_CABLE_CENTER_M) <= WRIST_CABLE_RADIUS_M):
            inside[j] = True
        edge[j] = not inside[j] and distance < SKIN_M + MARGIN_M
    return inside, edge


def on_surface(local, skin, mesh):
    return classify_surface(local, skin, mesh)[0]


def offline_thin_candidates(points, *, diameter_m=.008, radius_m=.020,
                            min_variance_ratio=6.0):
    """Flag locally slender shapes for offline comparisons only.

    Input is a single view's residual XYZ cloud in metres. The width estimate
    covers 90% of neighbours about their principal axis. A rigid rod can have
    the same signature as a cable, so these flags never establish free space.
    """
    xyz = np.asarray(points, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("Expected finite XYZ samples")
    if (not np.isfinite([diameter_m, radius_m, min_variance_ratio]).all()
            or not 0 < diameter_m < 2 * radius_m or min_variance_ratio <= 1):
        raise ValueError("Invalid shape thresholds")
    tree = cKDTree(xyz)
    flags = np.zeros(len(xyz), dtype=bool)
    for i, point in enumerate(xyz):
        indices = tree.query_ball_point(point, radius_m)
        if len(indices) < 12:
            continue
        local = xyz[indices]
        center = local.mean(axis=0)
        local -= center
        variance, axes = np.linalg.eigh(local.T @ local)
        if variance[2] < min_variance_ratio * variance[1]:
            continue
        if np.ptp(local @ axes[:, 2]) < radius_m:
            continue
        if np.linalg.norm((point - center) @ axes[:, :2]) > diameter_m / 2:
            continue
        radial = np.linalg.norm(local @ axes[:, :2], axis=1)
        flags[i] = 2 * np.quantile(radial, .9) <= diameter_m
    return flags


def _in_box(xyz, lo, hi):
    x, y, z = xyz
    return ((x > lo[0]) & (x < hi[0]) & (y > lo[1]) & (y < hi[1])
            & (z > lo[2]) & (z < hi[2]))


def _swept_boxes(samples, model, geometry, check):
    """Enclose every tested placement, including intermediate rotations."""
    import pinocchio as pin
    data, scene = model.createData(), geometry.createData()
    lower = np.array([h.min(0) for h, _ in surfaces()])
    upper = np.array([h.max(0) for h, _ in surfaces()])
    center, extent = (upper + lower)/2, (upper - lower)/2
    lo, hi = np.full_like(center, np.inf), np.full_like(center, -np.inf)
    for i, q in enumerate(samples):
        if check and i % 20 == 0:
            check()
        pin.updateGeometryPlacements(model, data, geometry, scene, q)
        rotations = np.array([pose.rotation for pose in scene.oMg])
        world = np.einsum('ijk,ik->ij', rotations, center) + [pose.translation for pose in scene.oMg]
        radius = np.einsum('ijk,ik->ij', np.abs(rotations), extent)
        lo = np.minimum(lo, world - radius)
        hi = np.maximum(hi, world + radius)
    # Include a full voxel diagonal beyond the security margin. Skip only
    # the fixed base, which check_world also excludes.
    pad = MARGIN_M + np.sqrt(3) * max(VOXEL_M, EDGE_VOXEL_M)
    return list(zip(lo[1:] - pad, hi[1:] + pad))


def environment(cloud, scene, boxes=None):
    """Remove confirmed skin and retain uncertain edges at finer resolution."""
    import hppfcl as fcl
    points = np.asarray(cloud, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 1000 or not np.isfinite(points).all():
        raise ValueError("Insufficient valid workspace depth")
    points = points[(np.linalg.norm(points, axis=1) < 1.1) & (points[:, 2] > 0)]
    xyz = np.ascontiguousarray(points.T)
    edge = np.zeros(len(points), dtype=bool)
    keep = np.ones(len(points), dtype=bool)
    objects = robot()[1].geometryObjects
    pad = SKIN_M + MARGIN_M
    for (hull, skin), pose, obj in zip(surfaces(), scene.oMg, objects):
        corners = hull @ pose.rotation.T + pose.translation
        near = keep & _in_box(xyz, corners.min(0) - pad, corners.max(0) + pad)
        if near.any():
            local = (points[near] - pose.translation) @ pose.rotation
            inside, boundary = classify_surface(local, skin, obj.geometry, geometry_name=obj.name)
            edge[near] |= boundary
            keep[near] = ~inside
    if np.count_nonzero(keep) < 1000:
        raise ValueError("Insufficient workspace depth after robot and table filtering")
    if boxes is not None:
        relevant = np.zeros(len(points), dtype=bool)
        for lo, hi in boxes:
            relevant |= _in_box(xyz, lo, hi)
        keep &= relevant
    points, edge = points[keep], edge[keep]
    return tuple(fcl.makeOctree(points[mask], resolution)
                 for mask, resolution in ((~edge, VOXEL_M), (edge, EDGE_VOXEL_M))
                 if mask.any())


class CurrentPoseBlocked(ValueError):
    """Changing the requested destination cannot resolve a collision at the start."""


def check_world(scene, objects, obstacles):
    import hppfcl as fcl
    req = fcl.CollisionRequest()
    req.security_margin = MARGIN_M
    for i, (hull, _) in enumerate(surfaces()):
        if i == 0:
            continue
        pose = scene.oMg[i]
        if (hull @ pose.rotation[2]).min() + pose.translation[2] < .012:
            raise ValueError(f"Table clearance under 12 mm: {objects[i].name}")
        if obstacles is not None:
            transform = fcl.Transform3f(pose.rotation, pose.translation)
            for tree in obstacles:
                if fcl.collide(objects[i].geometry, transform, tree,
                               fcl.Transform3f(), req, fcl.CollisionResult()):
                    raise ValueError(f"Depth obstacle near {objects[i].name}")


def check_path(start, goal, cloud=None):
    return check_route([start, goal], cloud)


def check_route(joints, cloud, check=None, *, startup=False):
    """Build the scene once at the actual pose, then sample every joint-space segment."""
    import pinocchio as pin
    model, geometry = robot()
    data, scene = model.createData(), geometry.createData()
    from .piper_limits import DRIVER_LIMITS, inward
    path = [configuration(q) for q in joints]
    low, high = model.lowerPositionLimit.copy(), model.upperPositionLimit.copy()
    driver = DRIVER_LIMITS.get()
    if driver is not None:
        # Keep both jaw sliders and the cached geometry untouched.
        low[:6], high[:6] = driver.T
    for index, point in enumerate(path):
        invalid = ~np.isfinite(point) | (point < low) | (point > high)
        if (startup or index == 0) and index < len(path)-1:
            # Only the measured start and the inward quantized prefix qualify.
            previous = path[index-1] if index else point
            for i in np.flatnonzero(invalid[:6]):
                if (low[i] <= path[-1][i] <= high[i]
                        and inward(point[i], previous[i], low[i], high[i])):
                    invalid[i] = False
        invalid = np.flatnonzero(invalid)
        if len(invalid):
            # Pinocchio's vector of joint names only accepts Python int indices.
            j = int(invalid[0])
            source = "Piper driver" if driver is not None and j < 6 else "Piper/Pika URDF"
            raise ValueError(f"Outside {source} joint limits at waypoint {index}: "
                             f"{model.names[j+1]}={point[j]:.5f}, expected [{low[j]:.5f}, {high[j]:.5f}]")
    def samples():
        yield path[0]
        for first, last in zip(path, path[1:]):
            steps = max(5, int(np.ceil(np.max(abs(last - first)) / .001)))
            yield from np.linspace(first, last, steps + 1)[1:]

    obstacles = None
    # The two finger meshes are siblings on the same flange. At fixed opening
    # their relative transform is constant. Cache only that pair's first result
    # in this route's private scene, never a result involving world geometry.
    fixed_grip = all(np.array_equal(point[6:], path[0][6:]) for point in path)
    for i, point in enumerate(samples()):
        if check and i % 20 == 0:
            check()
        pin.updateGeometryPlacements(model, data, geometry, scene, point)
        if i == 0 and cloud is not None:
            boxes = _swept_boxes(samples(), model, geometry, check)
            obstacles = environment(cloud, scene, boxes)
        try:
            check_world(scene, geometry.geometryObjects, obstacles)
        except ValueError as exc:
            if i == 0:
                raise CurrentPoseBlocked(f"{exc} (current pose)") from exc
            raise ValueError(f"{exc} (path sample {i})") from exc
        if pin.computeCollisions(geometry, scene, True):
            pair = geometry.collisionPairs[scene.collisionPairIndex]
            raise ValueError(f"Self collision: {geometry.geometryObjects[pair.first].name} / "
                             f"{geometry.geometryObjects[pair.second].name}")
        if i == 0 and fixed_grip:
            for index, pair in enumerate(geometry.collisionPairs):
                if (pair.first, pair.second) == (8, 9):
                    scene.deactivateCollisionPair(index)
    return i
