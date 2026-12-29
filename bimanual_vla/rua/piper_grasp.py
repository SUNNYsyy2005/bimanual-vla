"""Local support and circular rim estimates. Never publish a command."""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import binary_erosion

from . import rgbd
from .piper_limits import GRIPPER_MAX_M


def sectors(xy):
    return len(np.unique(np.floor((np.arctan2(xy[:, 1], xy[:, 0]) + np.pi)*4/np.pi) % 8))


def support(cloud, center, radius):
    """Robust local z = ax + by + c, centered at the object."""
    xy = cloud[:, :2] - center
    distance = np.linalg.norm(xy, axis=1)
    use = (distance > radius+.015) & (distance < radius+.085) & (abs(cloud[:, 2]) < .08)
    xy, z = xy[use], cloud[use, 2]
    if len(z) < 100:
        return None
    plane = np.array([0., 0., np.median(z)])
    design = np.column_stack((xy, np.ones(len(z))))
    for band in (.015, .008, .005):
        good = abs(design @ plane-z) < band
        if good.sum() < max(80, .5*len(z)) or sectors(xy[good]) < 5:
            return None
        plane = np.linalg.lstsq(design[good], z[good], rcond=None)[0]
    if np.linalg.norm(plane[:2]) <= .15:
        return plane


@dataclass(frozen=True)
class Rim:
    center: np.ndarray
    radius: float
    top: float
    plane: np.ndarray
    angle: float
    alternatives: tuple = ()

    def hint(self):
        point = self.center + self.radius*np.array([np.cos(self.angle), np.sin(self.angle)])
        width = 2*self.radius
        fit = "Too wide for a center grasp." if width > GRIPPER_MAX_M else ""
        return (f" Rim diameter ~{width*1000:.0f} mm. {fit} Local support z={self.plane[2]:.4f} m, "
                f"rim z~{self.top:.4f} m. Inspect near rim XY={point.round(4).tolist()} m, "
                f"vertical closing yaw {np.degrees(self.angle)%180:.1f} deg. Surface landmark only, clearance unverified.")

    def check(self, tcp, opening, clouds):
        """Check that the fingers straddle a visible rim before a close."""
        delta = tcp[:2, 3]-self.center
        distance = np.linalg.norm(delta)
        jaw = tcp[:2, 1]
        projected_gap = abs(jaw @ delta)/max(distance, 1e-9)*opening
        if (abs(distance-self.radius) + .002 >= projected_gap/2
                or abs(distance-self.radius) > .012 or abs(jaw @ delta) < .8*distance):
            return "Finger gap not aligned across the measured rim"
        from .piper_planner import finger_vertices, TABLE_CLEARANCE_M
        tips = finger_vertices(opening) @ tcp[:3, :3].T + tcp[:3, 3]
        support_z = (tips[:, :2]-self.center) @ self.plane[:2] + self.plane[2]
        if np.min(tips[:, 2]-support_z) < TABLE_CLEARANCE_M:
            return "Insufficient fingertip clearance above local support"
        if tips[:, 2].min() > self.top-.002 or tcp[2, 3] < self.plane[2]:
            return "Finger pads outside estimated rim height"
        if not any(self.visible(tcp, points) for points in clouds):
            return "Insufficient current depth near the rim"

    def visible(self, tcp, points):
        local = points[np.linalg.norm(points[:, :2]-tcp[:2, 3], axis=1)<.025]
        return np.count_nonzero((abs(local[:, 2]-self.top)<.008) &
                                (abs(np.linalg.norm(local[:, :2]-self.center, axis=1)-self.radius)<.012)) >= 8


def estimate(views, label, mask):
    """Project the mask outline to the upper surface and reject partial/poor fits."""
    mask = np.asarray(mask) > 0
    if mask[[0, -1]].any() or mask[:, [0, -1]].any():
        return None
    frame = views.frames[label]
    raw = frame.points_xyz_m
    selected = mask & rgbd.valid(raw)
    if selected.sum() < max(120, .6*mask.sum()):
        return None
    matrix = views.matrices[label]
    points = rgbd.transform(raw[selected], matrix)
    top = np.percentile(points[:, 2], 95)
    y, x = np.nonzero(mask & ~binary_erosion(mask))
    fx, fy, cx, cy = frame.intrinsics
    rays = np.column_stack(((x-cx)/fx, (y-cy)/fy, np.ones(len(x)))) @ matrix[:3,:3].T
    if np.any(rays[:, 2] > -.2) or matrix[2, 3] <= top:
        return None
    outline = matrix[:2, 3]+rays[:, :2]*((top-matrix[2,3])/rays[:, 2:3])
    center, radius, residual = circle(outline)
    if not .02 <= radius <= .13 or residual > .15*radius:
        return None
    band = points[(abs(points[:, 2]-top)<.009) &
                  (abs(np.linalg.norm(points[:, :2]-center, axis=1)-radius)<.012)]
    if len(band) < 25 or sectors(band[:, :2]-center) < 4:
        return None
    plane = support(views.cloud(label), center, radius)
    if plane is None or not .015 < top-plane[2] < .18:
        return None
    # Pick an observed arc with radial support, never the center of the bowl.
    angles = np.arange(24)*np.pi/12
    sites = center + radius*np.column_stack((np.cos(angles), np.sin(angles)))
    scores = [np.count_nonzero(np.linalg.norm(band[:, :2]-s, axis=1)<.012) for s in sites]
    if max(scores) < 8:
        return None
    # Prefer visible arcs facing the fixed base. Keep separated alternatives
    # for IK failures rather than guessing an unobserved point on the circle.
    candidates = sorted((i for i, score in enumerate(scores) if score >= 8),
                        key=lambda i: (np.linalg.norm(sites[i]), -scores[i]))
    choices = []
    for i in candidates:
        if all(min(abs(i-j), 24-abs(i-j)) >= 3 for j in choices):
            choices.append(i)
    return Rim(center, radius, top, plane, angles[choices[0]],
               tuple(angles[i] for i in choices[1:]))


def circle(xy):
    system = np.column_stack((2*xy, np.ones(len(xy))))
    center = np.linalg.lstsq(system, np.sum(xy**2, axis=1), rcond=None)[0][:2]
    radii = np.linalg.norm(xy-center, axis=1)
    radius = np.median(radii)
    return center, radius, np.percentile(abs(radii-radius), 90)
