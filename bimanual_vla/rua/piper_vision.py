"""Fast-RUA read tools for one immutable pair of aligned RealSense frames."""
import base64

import numpy as np
from rua_harness.robot import results as rr
from rua_harness.vision import overlay
from rua_harness.vision.cameras import Camera
from rua_harness.vision.rgbd import DepthScene, DepthView, spot
from rua_harness.vision.sam3_client import Segment

from . import planning, rgbd, segmentation
from .piper_path import scalar, vector, tcp

CAMS = {"head": "Overhead", "right_wrist": "Right wrist"}


class LocalMasks:
    """Use the same loopback-only transport and score floor as the panel."""

    def health(self):
        return segmentation.request("health")

    def close(self):
        pass  # The panel owns the service.

    def segment(self, image, **prompt):
        if len(prompt.get("text") or "") > 100:
            raise ValueError("Use a short object description")
        data = segmentation.request("image", {"rgb_b64": base64.b64encode(image.tobytes()).decode(),
                                              "shape": list(image.shape[:2])})
        prompt["max_masks"] = min(8, prompt.get("max_masks", 8))
        prompt["min_score"] = max(.5, prompt.get("min_score", 0))
        matches = segmentation.request("segment", dict(prompt, image_id=data["image_id"]))
        results = []
        for match in matches["masks"]:
            raw, bounds = segmentation._mask(match, (image.shape[1], image.shape[0]))
            pixels = np.asarray(raw) > 0
            results.append(Segment(pixels, float(match.get("score", 0)), tuple(bounds), int(pixels.sum())))
        return results


def _camera_name(name):
    if name not in CAMS:
        raise ValueError("Choose head or right_wrist")
    return name


def _closing_yaw(direction):
    # In Piper's RUA frame a vertical grasp at yaw zero closes along base X.
    return round(float((np.degrees(np.arctan2(direction[1], direction[0])) + 90) % 180 - 90), 1)


class PiperScene(DepthScene):
    def __init__(self):
        super().__init__("", cams=list(CAMS), check_cam=_camera_name,
                         client=LocalMasks(), closing_yaw=_closing_yaw)

    def _instances(self, view, segments):
        instances = super()._instances(view, segments)
        if len(instances) > 1:
            raise ValueError(f"Ambiguous object in {view.cam}. Select one mask.")
        return instances

    def _by_words(self, text, allowed, *, near=None, keep_id=None):
        # Require unique instances and agreement even when upstream grouping
        # would otherwise silently prefer one of two incompatible clusters.
        views = self.views(allowed)
        jobs = {cam: self._pool.submit(self.segment, view, text=text)
                for cam, view in views.items()}
        candidates, masks = [], {}
        for cam, job in jobs.items():
            instances = self._instances(views[cam], job.result())
            if instances:
                c = instances[0]
                candidates.append(c)
                masks[cam] = self.register(c.view, c.pixels, text, c.score, {"text": text})
        if not candidates:
            return rr.Thing(0, text, False, why_missing="No unique depth-supported SAM3 match")
        return self._from_candidates(candidates, text, text=text, masks=masks, keep_id=keep_id)

    def _from_candidates(self, cands, label, *, text=None, masks, notes=None, keep_id=None):
        # Upstream concatenates clouds and saves the result before returning.
        # Drop unusable views before either fitting or recording the object.
        valid, centers, skipped = [], [], []
        for c in cands:
            cam = CAMS[c.view.cam]
            try:
                center = self.aligned.measure(cam, c.pixels & ~c.view.robot)
            except rgbd.TargetDepthError as exc:
                skipped.append(str(exc))
                continue
            if not len(c.points):
                c.points = c.view.points(c.pixels)
            if not len(c.points):
                skipped.append(f"{cam}: no usable cloud")
                continue
            valid.append(c)
            centers.append(center)
        if not valid:
            raise rgbd.TargetDepthError("; ".join(skipped) or "No usable target depth")
        if np.max(np.linalg.norm(np.asarray(centers)-centers[0], axis=1)) > .035:
            raise ValueError("Views disagree. Check object identities and occlusion.")
        used = {c.view.cam: masks[c.view.cam] for c in valid}
        notes = list(notes or [])
        if len(used) == 1 and skipped:
            notes.append("Excluded depth: " + " ".join(skipped))
        return super()._from_candidates(valid, label, text=text, masks=used, notes=notes, keep_id=keep_id)

    def _thing(self, pts, label, masks, cands, notes, keep_id):
        obj = super()._thing(pts, label, masks, cands, notes, keep_id)
        if obj.center_xyz[2] < 0:
            obj.warning = "Estimated center below Piper table plane. Check calibration and depth before use."
        obj.notes.append("Visible surface estimate. Confirm support and clearance before grasping.")
        return obj


def _robot_pixels(raw, matrix, q):
    """Exclude measured robot surfaces from object fitting only."""
    import pinocchio as pin
    model, geometry = planning.robot()
    scene = geometry.createData()
    pin.updateGeometryPlacements(model, model.createData(), geometry, scene, planning.configuration(q))
    valid = rgbd.valid(raw)
    points = rgbd.transform(raw[valid], matrix)
    robot = np.zeros(len(points), bool)
    for (hull, skin), pose, obj in zip(planning.surfaces(), scene.oMg, geometry.geometryObjects):
        corners = hull @ pose.rotation.T + pose.translation
        near = (~robot & np.all((points >= corners.min(0)-planning.SKIN_M) &
                               (points <= corners.max(0)+planning.SKIN_M), axis=1))
        if near.any():
            local = (points[near]-pose.translation) @ pose.rotation
            robot[near] = planning.on_surface(local, skin, obj.geometry)
    mask = np.zeros(valid.shape, bool)
    mask[valid] = robot
    return mask


class Vision:
    def __init__(self, views, seq, attach, q=None):
        self.attach = attach
        self.scene = None
        self.update(views, seq, q)

    def update(self, views, seq, q=None):
        self.q = q
        self.views, self.seq = views, seq
        self.frames = {}
        if self.scene is not None:
            self.scene.masks.clear()
            self.scene.aligned = views

    def depth_views(self, cams):
        for name in cams:
            if name in self.frames:
                continue
            key = CAMS[_camera_name(name)]
            frame = self.views.frames[key]
            fx, fy, cx, cy = frame.intrinsics
            k = np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])
            raw = frame.points_xyz_m
            h, w = raw.shape[:2]
            camera = Camera.from_cv(name, k, self.views.matrices[key], w, h)
            depth = np.where(rgbd.valid(raw), raw[..., 2], np.nan)
            robot = (np.zeros((h, w), bool) if self.q is None else
                     _robot_pixels(raw, self.views.matrices[key], self.q))
            self.frames[name] = DepthView(name, frame.color_rgb, depth, camera, robot,
                                          self.seq, f"{self.seq}/{name}")
        return {name: self.frames[name] for name in cams}

    def perception(self):
        if self.scene is None:
            self.scene = PiperScene()
            self.scene.aligned = self.views
            self.scene.bind(self.depth_views, hands={"right": lambda: tcp(self.q)} if self.q is not None else {})
        return self.scene

    def close(self):
        if self.scene is not None:
            self.scene.close()
            self.scene = None

    def depth(self, cam):
        return self.depth_views([_camera_name(cam)])[cam].depth.copy()

    def instances(self, text, cam):
        scene = self.perception()
        view = self.depth_views([_camera_name(cam)])[cam]
        candidates = DepthScene._instances(scene, view, scene.segment(view, text=text))
        results = []
        for c in candidates:
            mask = scene.register(view, c.pixels, text, c.score, {"text": text})
            results.append(scene._from_candidates([c], text, text=text, masks={cam: mask}))
        return results

    def things(self):
        return rr.ThingList(self.scene.things() if self.scene else [])

    @property
    def calls(self):
        return {"image": self.image, "look": self.look, "camera": self.camera,
                "to_world": self.world, "to_pixel": self.pixel, "find": self.find,
                "measure": self.measure, "things": self.things}

    def image(self, cam):
        return self.views.frames[CAMS[cam]].color_rgb

    def camera(self, cam):
        f = self.views.frames[CAMS[cam]]
        h, w = f.color_rgb.shape[:2]
        fx, fy, cx, cy = f.intrinsics
        t = self.views.matrices[CAMS[cam]]
        return rr.CameraInfo(cam, w, h, fx, (cx, cy), tuple(t[:3, 3]), t[:3, :3].tolist(), fy)

    def pixel(self, xyz, cam):
        c = self.camera(cam)
        x, y, z = (vector(xyz)-c.position) @ np.asarray(c.rotation)
        if z > 0:
            u, v = x*c.focal_px/z+c.center_px[0], y*c.fy_px/z+c.center_px[1]
            if 0 <= u < c.width and 0 <= v < c.height:
                return float(u), float(v)

    def world(self, cam, xy, *, z=None, pair=None):
        if pair is not None:
            if z is not None:
                raise ValueError("Use z or pair, not both")
            return spot(self.depth_views(CAMS), cam, xy, pair=pair, check_cam=_camera_name)
        c = self.camera(cam)
        x, y = map(scalar, xy)
        if not (0 <= x < c.width and 0 <= y < c.height):
            raise ValueError("Pixel outside frame")
        if z is None:
            mask = np.zeros((c.height, c.width), bool)
            mask[max(0, int(y)-4):int(y)+5, max(0, int(x)-4):int(x)+5] = True
            point = self.views.measure(CAMS[cam], mask)
        else:
            ray = np.asarray(c.rotation) @ [(x-c.center_px[0])/c.focal_px, (y-c.center_px[1])/c.fy_px, 1.]
            if abs(ray[2]) < 1e-6 or (scalar(z)-c.position[2])/ray[2] <= 0:
                raise ValueError("Plane outside view")
            point = np.asarray(c.position) + ray*((scalar(z)-c.position[2])/ray[2])
        return rr.Spot(tuple(point), cam, (x, y), "depth" if z is None else "plane")

    def find(self, cam, text=None, **prompt):
        return self.perception().find(cam, text, **prompt)

    def current(self, mask):
        if not isinstance(mask, rr.Mask) or mask.seq != self.seq or self.scene is None:
            raise ValueError("Use a mask from the current observation")
        return self.scene.known(mask)[0]

    def measure(self, target, *, cams="auto"):
        return self.perception().measure(target, cams=cams)

    def look(self, cams, *, grid=False, marks=None, masks=None, crop=None, zoom=None, tile=False, note=None):
        names = list(CAMS) if cams == "all" else [cams] if isinstance(cams, str) else list(cams)
        if not 1 <= len(names) <= 2 or (zoom is not None and not .1 <= scalar(zoom) <= 3):
            raise ValueError("Choose one or two cameras and zoom <= 3")
        if crop is not None:
            h, w = self.image(names[0]).shape[:2]
            x0, y0, x1, y1 = map(scalar, crop)
            if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
                raise ValueError("Crop outside frame")
        images, notes = [], []
        for name in names:
            outlines = []
            for item in rr.mask_items(masks):
                if isinstance(item, rr.Thing):
                    if name not in item.masks:
                        continue
                    item = item.masks[name]
                m = self.current(item)
                if m.cam == name:
                    outlines.append((m.pixels, m.label))
            image, info = overlay.render(self.image(name), cam=name, grid=grid, marks=marks, outlines=outlines,
                                         crop=crop, zoom=zoom, project=lambda xyz: self.pixel(xyz, name))
            images.append(image)
            notes.extend(info)
            if not tile:
                self.attach(name, image, str(note or name)[:200])
        if tile:
            self.attach("pair", overlay.side_by_side(images), str(note or names)[:200])
        return rr.Picture(names, "aligned color", notes)
