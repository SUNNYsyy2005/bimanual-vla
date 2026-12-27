"""Local Fast-RUA SAM3 service. Never send credentials or images off loopback."""
import base64
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import ProxyHandler, Request, build_opener

from PIL import Image, ImageDraw

from .client import NoRedirect

HARNESS = Path.home() / ".cache/bimanual-vla/Fast-RUA-e1833be/harness"


def request(path, body=None, timeout=30):
    data = json.dumps(body).encode() if body is not None else None
    req = Request("http://127.0.0.1:18300/" + path, data, {"Content-Type": "application/json"})
    with build_opener(ProxyHandler({}), NoRedirect()).open(req, timeout=timeout) as response:
        return json.loads(response.read(4 * 1024**2))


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
        if not checkpoint.is_file():
            raise RuntimeError("SAM3 weights missing. Set SAM3_CHECKPOINT_PATH or clear the SAM3 target.")
        python = Path(os.environ.get("SAM3_PYTHON", Path(sys.prefix).parent / "rua_sam3/bin/python")).expanduser()
        service = root / "services/sam3_server.py"
        if not python.is_file() or not service.is_file():
            raise RuntimeError("Check SAM3_PYTHON and FAST_RUA_HARNESS.")
        env = {k: v for k, v in os.environ.items() if k not in
               {"HF_AUTH_TOKEN", "HF_TOKEN", "PYTHONPATH", "LD_LIBRARY_PATH"}}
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


def locate(images, target):
    label = next(iter(images))
    image = images[label].convert("RGB")
    data = request("image", {"rgb_b64": base64.b64encode(image.tobytes()).decode(),
                             "shape": [image.height, image.width]})
    result = request("segment", {"image_id": data["image_id"], "text": target,
                                 "max_masks": 1, "min_score": .5})
    if not result.get("masks"):
        raise ValueError("SAM3 found no matching object. Check the target and camera.")
    match = result["masks"][0]
    with Image.open(io.BytesIO(base64.b64decode(match["png_b64"], validate=True)), formats=["PNG"]) as raw:
        if raw.size != image.size:
            raise ValueError("SAM3 image size mismatch.")
        mask = raw.convert("L")
    bounds = mask.getbbox()
    if bounds is None:
        raise ValueError("Empty SAM3 mask.")
    x, y, right, bottom = bounds
    box = [x, y, right-1, bottom-1]
    tint = Image.blend(image, Image.new("RGB", image.size, "#12ddae"), .45)
    overlay = Image.composite(tint, image, mask)
    ImageDraw.Draw(overlay).rectangle(box, outline="#ffce4d", width=2)
    hint = (f"SAM3 estimate for {target!r} in {label} ({image.width}x{image.height}), "
            f"pixel box [left, top, right, bottom] = {box}.")
    return overlay, hint
