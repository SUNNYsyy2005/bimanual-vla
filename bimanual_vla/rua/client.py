"""One-shot Fast-RUA requests. Model responses never trigger hardware here."""
from __future__ import annotations

import base64
from copy import deepcopy
import io
import json
import math
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from PIL import Image, ImageOps

DEFAULT_URL = "http://192.168.250.2:8092"
VIEWS = ("Overhead", "Left wrist", "Right wrist")
PIXELS = 524288


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def dashboard_url(value):
    url = value.strip().rstrip("/")
    parts = urlsplit(url)
    if (parts.scheme not in ("http", "https") or not parts.hostname or parts.username is not None
            or parts.path or parts.query or parts.fragment or parts.port == 0):
        raise ValueError("Enter a Dashboard origin such as http://192.168.250.2:8092")
    return url


def strict_json(data):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("Duplicate JSON key.")
        return obj

    return json.loads(data, object_pairs_hook=unique)


def request(url, route, token="", body=None):
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = "Bearer " + token
    data = None
    if body is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
        if len(data) > 12 * 1024**2:
            raise ValueError("Request exceeds 12 MiB. Choose smaller images.")
    req = Request(dashboard_url(url) + "/api/" + route, data=data, headers=headers)
    opener = build_opener(ProxyHandler({}), NoRedirect())
    try:
        with opener.open(req, timeout=125 if route.endswith("completions") else 10) as response:
            result = strict_json(response.read(2**20))
    except HTTPError as exc:
        exc.close()
        reason = {
            401: "Check the RUA Dashboard credentials.",
            403: "Access denied by the RUA Dashboard.",
            404: "Check the Dashboard URL. This endpoint requires Fast-RUA support.",
            409: "Start Fast-RUA in Dashboard → Policy and wait for Ready.",
        }.get(exc.code, "Check the Dashboard and model logs.")
        raise RuntimeError(f"HTTP {exc.code}. {reason}") from None
    except (OSError, URLError, ValueError) as exc:
        raise RuntimeError("No valid Dashboard response. Check the address and connection.") from exc
    if not isinstance(result, dict):
        raise ValueError("Unexpected Dashboard response.")
    return result


def connect(url, username, secret):
    if not secret.strip():
        raise ValueError("Enter a password or API token.")
    token = secret.strip()
    if username.strip():
        token = request(url, "auth/token", body={"username": username.strip(), "password": secret}).get("token")
    if not isinstance(token, str) or not token.isascii() or not token.isprintable() or not token:
        raise ValueError("Invalid API token.")
    status = request(url, "rua/status", token)
    if status.get("state") not in {"ready", "starting", "stopped"}:
        raise ValueError("Unexpected Fast-RUA status.")
    return token, status


def rgb_image(image):
    image = ImageOps.exif_transpose(image)
    w, h = image.size
    scale = min(1, math.sqrt(PIXELS / (w*h)), 2048 / max(w, h))
    if scale < 1:
        image = image.resize((max(1, int(w*scale)), max(1, int(h*scale))), Image.Resampling.LANCZOS)
    return image.convert("RGB")


def load_images(paths):
    if not 1 <= len(paths) <= 3:
        raise ValueError("Select one to three images.")
    images = {}
    for i, path in enumerate(paths, 1):
        with Image.open(path, formats=["JPEG", "PNG"]) as image:
            images[f"Image {i}"] = rgb_image(image)
    return images


def snapshot(selectors, fps):
    """Read only configured RGB cameras. Do not create a robot session."""
    from bimanual_vla.collection.camera import CameraCapture

    selected = {key: value for key, value in selectors.items() if value and value.lower() != "auto"}
    if not selected:
        raise ValueError("Configure cameras in Data collection → Devices first.")
    camera = CameraCapture(cam_ids=selected, fps=fps, capture_hw=(240, 424),
                           parallel_reads=True, strict_selectors=True)
    try:
        camera.set_preview_enabled(True)
        camera.open()
        camera.read()
        frames = camera.latest_preview_images
        return {label: rgb_image(Image.fromarray(frames[key]))
                for key, label in zip(("cam_high", "cam_left_wrist", "cam_right_wrist"), VIEWS)
                if key in selected}
    finally:
        camera.close()


_ARM = {"type": "string", "enum": ["left", "right"]}
TOOLS = [
    {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": {"arm": _ARM, argument: schema},
                       "required": ["arm", argument], "additionalProperties": False},
    }}
    for name, description, argument, schema in (
        ("goto", "Preview relative XYZ displacement in metres.", "by",
         {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}),
        ("gripper", "Preview gripper opening fraction, 0 closed to 1 open.", "opening",
         {"type": "number", "minimum": 0, "maximum": 1}),
    )
]


def preview(url, token, model, instruction, images, tools=False, *, right_opening=None, visual_hint=""):
    if not instruction.strip() or not 1 <= len(images) <= 3:
        raise ValueError("Add an instruction and one to three images.")
    content = []
    for label, image in images.items():
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=90)
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        content.extend([{"type": "text", "text": label},
                        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + encoded}}])
    if visual_hint:
        content.append({"type": "text", "text": visual_hint})
    content.append({"type": "text", "text": instruction.strip()})
    payload = {"messages": [{"role": "user", "content": content}], "temperature": 0,
               "max_tokens": 512, "stream": False, "model": model}
    if right_opening is not None:
        definitions = deepcopy(TOOLS)
        for tool in definitions:
            tool["function"]["parameters"]["properties"]["arm"]["enum"] = ["right"]
        definitions[0]["function"]["description"] = "Relative XYZ metres in right arm base, norm 0.0005 to 0.005."
        definitions[1]["function"]["description"] = "Absolute opening fraction 0 to 1, change at most 0.054."
        payload["messages"].insert(0, {"role": "system", "content": (
            "Propose at most one right arm tool for operator review. Use numeric JSON, never numeric strings. "
            "If ambiguous or outside limits explain instead. No code. Current opening fraction "
            f"{right_opening:.6f}, full opening 91.9 mm.")})
        payload.update(tools=definitions, tool_choice="auto")
    elif tools:
        payload.update(tools=TOOLS, tool_choice="auto")
    response = request(url, "rua/v1/chat/completions", token, payload)
    try:
        choices = response["choices"]
        if right_opening is not None and (len(choices) != 1 or choices[0].get("finish_reason")
                                          not in (None, "stop", "tool_calls")):
            raise ValueError("Expected one complete right arm response.")
        message = choices[0]["message"]
        if not isinstance(message, dict):
            raise TypeError
    except (KeyError, IndexError, TypeError):
        raise ValueError("Invalid Fast-RUA response. Check the Dashboard logs.") from None
    parts = [str(message.get("content") or "").strip()]
    if message.get("tool_calls"):
        parts.append("Proposed tools (not executed)\n" + json.dumps(
            message["tool_calls"], ensure_ascii=False, indent=2))
    text = "\n\n".join(parts).strip() or "Empty response. Try a more specific instruction."
    return text if right_opening is None else (text, message.get("tool_calls"))
