"""Local Fast-RUA SAM3 service. Never send credentials or images off loopback."""
import base64
from dataclasses import dataclass, field
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import ProxyHandler, Request, build_opener

import numpy as np
from PIL import Image, ImageDraw

from .client import NoRedirect
from .rgbd import TargetDepthError, Views

HARNESS = Path.home() / ".cache/bimanual-vla/Fast-RUA-e1833be/harness"


def request(path, body=None, timeout=30):
    data = json.dumps(body).encode() if body is not None else None
    req = Request("http://127.0.0.1:18300/" + path, data, {"Content-Type": "application/json"})
    with build_opener(ProxyHandler({}), NoRedirect()).open(req, timeout=timeout) as response:
        return json.loads(response.read(4 * 1024**2))


def _download_checkpoint(python, checkpoint, env):
    # Run the Hub client in rua_sam3, without passing credentials on the command line.
    script = """
import sys
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import HfHubHTTPError
try:
    hf_hub_download('facebook/sam3', 'sam3.pt', local_dir=sys.argv[1],
                    endpoint='https://huggingface.co')
except HfHubHTTPError as exc:
    if exc.response is not None and exc.response.status_code in (401, 403):
        sys.exit(3)
    raise
"""
    download_env = dict(env, HF_ENDPOINT="https://huggingface.co")
    result = subprocess.run([str(python), "-c", script, str(checkpoint.parent)],
                            env=download_env, stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if result.returncode == 3:
        raise RuntimeError("SAM3 access denied. Request access at https://huggingface.co/facebook/sam3 "
                           "and run hf auth login in rua_sam3. Choose Off to skip SAM3.")
    if result.returncode or not checkpoint.is_file():
        raise RuntimeError("SAM3 download failed. Check network, disk space and huggingface_hub in rua_sam3 "
                           "or set SAM3_CHECKPOINT_PATH.")


class LocalSAM:
    def __init__(self):
        self.process = None

    def ready(self):
        try:
            health = request("health", timeout=2)
        except OSError:
            return False
        if not health.get("ok") or "checkpoint" not in health:
            raise RuntimeError("Check the local SAM3 service on port 18300.")
        return True

    def start(self):
        if self.ready():
            return
        if self.process is not None:
            self.close()
        root = Path(os.environ.get("FAST_RUA_HARNESS", HARNESS)).expanduser()
        checkpoint = Path(os.environ.get("SAM3_CHECKPOINT_PATH", root / "checkpoints/sam3.pt")).expanduser()
        if not checkpoint.is_file() and "SAM3_CHECKPOINT_PATH" in os.environ:
            raise RuntimeError("SAM3 weights missing. Set SAM3_CHECKPOINT_PATH or choose Off.")
        python = Path(os.environ.get("SAM3_PYTHON", Path(sys.prefix).parent / "rua_sam3/bin/python")).expanduser()
        service = root / "services/sam3_server.py"
        if not python.is_file() or not service.is_file():
            raise RuntimeError("Check SAM3_PYTHON and FAST_RUA_HARNESS.")
        env = {k: v for k, v in os.environ.items() if k not in
               {"HF_AUTH_TOKEN", "HF_TOKEN", "PYTHONPATH", "LD_LIBRARY_PATH"}}
        if not checkpoint.is_file():
            _download_checkpoint(python, checkpoint, env)
        env["HF_HUB_OFFLINE"] = "1"
        self.process = subprocess.Popen([str(python), str(service), "--checkpoint", str(checkpoint),
                                         "--port", "18300", "--cache-images", "4"],
                                        env=env, stdin=subprocess.DEVNULL,
                                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            deadline = time.monotonic() + 100
            while self.process.poll() is None and time.monotonic() < deadline:
                if self.ready():
                    return
                time.sleep(.4)
            raise RuntimeError("SAM3 failed to start. Check GPU memory and checkpoint.")
        except BaseException:
            self.close()
            raise

    def close(self):
        process, self.process = self.process, None
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


@dataclass
class Detection:
    overlay: Image.Image
    hint: str
    legend: list
    issues: list
    bounds: tuple = ()
    retryable: bool = False
    rims: tuple = ()
    rim_notes: dict = field(default_factory=dict)


COLORS = ("#31d49a", "#50aaff", "#ffce4d", "#ee87d1", "#fd9059", "#b49cff")


def _mask(match, size):
    with Image.open(io.BytesIO(base64.b64decode(match["png_b64"], validate=True)), formats=["PNG"]) as raw:
        if raw.size != size:
            raise ValueError("SAM3 image size mismatch.")
        mask = raw.convert("L")
    bounds = mask.getbbox()
    if bounds is None:
        raise ValueError("Empty SAM3 mask.")
    x, y, right, bottom = bounds
    return mask, [x, y, right-1, bottom-1]


def locate(images, targets, wrist_measure=None):
    label = next(iter(images))
    image = images[label].convert("RGB")
    data = request("image", {"rgb_b64": base64.b64encode(image.tobytes()).decode(),
                             "shape": [image.height, image.width]})
    overlay = image.copy()
    lines = [f"SAM3 estimates in {label} ({image.width}x{image.height}), "
             "pixel boxes [left, top, right, bottom]. IDs apply only to this frame."]
    legend, issues, boxes = [], [], []
    rims = []
    rim_notes = {}
    seen = {}
    wrist_seen = {}
    missing = []

    def rim_hint(target, camera, mask, *, center=None, key=None):
        if (not isinstance(images, Views) or camera not in images.matrices or target.role == "place"
                or not ("bowl" in target.text.lower() or "碗" in target.text)):
            return ""
        from .piper_grasp import estimate
        notes = []

        def fit(view, pixels):
            reasons = []
            rim = estimate(images, view, pixels, diagnostics=reasons)
            notes.append(f"{view} " + ("rim confirmed" if rim is not None else ", ".join(reasons)))
            return rim

        rim = fit(camera, mask)
        if (rim is None and center is not None and camera == "Overhead"
                and wrist_measure is not None and "Right wrist" in images.matrices):
            try:
                obj = wrist_measure(target.text, cams="right_wrist")
                if not obj.found:
                    notes.append(f"Right wrist {obj.why_missing}")
                else:
                    pixels = obj.masks["right_wrist"].pixels
                    other = images.measure("Right wrist", pixels)
                    delta = np.linalg.norm(other - center)
                    if not delta <= .035:
                        notes.append(f"Right wrist target differs by {delta*1000:.1f} mm (limit 35)")
                    elif register_wrist(pixels, key):
                        rim = fit("Right wrist", pixels)
                    else:
                        notes.append("Right wrist mask shared with another target")
            except ValueError as exc:
                notes.append(f"Right wrist {exc}")
        detail = ". ".join(notes)
        rim_notes[target.text] = detail
        if rim is None:
            return f" Rim uncertain. {detail}. Reobserve before grasping."
        rims.append((target, rim))
        return f" {detail}." + rim.hint()

    def register_wrist(pixels, key):
        identity = pixels.tobytes()
        if identity in wrist_seen:
            issues.append(f"{key} and {wrist_seen[identity]} have the same wrist mask")
            return False
        wrist_seen[identity] = key
        return True

    def fallback(target, key, reason):
        if wrist_measure is None:
            issues.append(f"{key}: {reason}")
            return ""
        try:
            obj = wrist_measure(target.text, cams="right_wrist")
        except TargetDepthError as exc:
            missing.append(f"{key}: {reason}, {exc}")
            return ""
        if not obj.found:
            missing.append(f"{key}: {reason}, Right wrist: {obj.why_missing}")
            return ""
        if not register_wrist(obj.masks["right_wrist"].pixels, key):
            return ""
        return (f" · {reason}. Right wrist only, center (m) {obj.center_xyz}"
                + rim_hint(target, "Right wrist", obj.masks["right_wrist"].pixels))

    for index, target in enumerate(targets):
        result = request("segment", {"image_id": data["image_id"], "text": target.text,
                                     "max_masks": 8, "min_score": .5})
        matches = result["masks"]
        name = f"{target.role.title()} · {target.text}"
        if len(matches) > 1:
            issues.append(f"{target.text}: multiple matches")
        if not matches:
            detail = fallback(target, target.text, f"{label}: not found" if wrist_measure else "not found")
            legend.append((COLORS[index], name + " · wrist only") if detail else ("#b64432", name + " · missing"))
            lines.append(name + (detail or ": no match"))
        for instance, match in enumerate(matches, 1):
            mask, box = _mask(match, image.size)
            key = f"{chr(65 + index)}{instance}"
            pixels = mask.convert("1").tobytes()
            if pixels in seen:
                issues.append(f"{key} and {seen[pixels]} have the same mask")
            seen[pixels] = key
            color = COLORS[index]
            tint = Image.blend(image, Image.new("RGB", image.size, color), .42)
            overlay.paste(tint, mask=mask)
            boxes.append((key, box, color))
            detail = ""
            if isinstance(images, Views) and label in images.matrices:
                try:
                    xyz = images.measure(label, mask)
                    detail = f" · visible surface median in right base (mm) {list((xyz * 1000).round(1))}"
                    if len(matches) == 1:
                        detail += rim_hint(target, label, mask, center=xyz, key=key)
                except TargetDepthError as exc:
                    detail = fallback(target, key, str(exc))
                except ValueError as exc:
                    issues.append(f"{key}: {exc}")
            lines.append(f"{key} {name}: {box}{detail}")
        if matches:
            legend.append((COLORS[index], f"{chr(65 + index)} · {name} ×{len(matches)}"))
    draw = ImageDraw.Draw(overlay)
    for key, box, color in boxes:
        draw.rectangle(box, outline=color, width=2)
        x, y = box[:2]
        x, y = max(0, min(x, image.width - 22)), max(0, min(y, image.height - 16))
        draw.rectangle((x, y, x + 21, y + 15), fill=color)
        draw.text((x + 3, y + 1), key, fill="#102333")
    return Detection(overlay, "\n".join(lines), legend, issues + missing,
                     tuple(tuple(box) for _, box, _ in boxes), retryable=bool(missing) and not issues, rims=tuple(rims),
                     rim_notes=rim_notes)
