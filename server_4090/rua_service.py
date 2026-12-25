"""Local Fast-RUA inference on the standalone real robot dashboard only."""
import json
import socket
import shutil
import subprocess
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

from flask import Blueprint, Response, jsonify, request

from server_4090.rua_models import MODELS, ROOT, directory, ready

ENV = Path.home() / "miniconda3/envs/rua_serve/bin"
UNIT = "bimanual-rua-vllm.service"
PORT = 18301
BASE = f"http://127.0.0.1:{PORT}/v1"
LIMITS = {"4B": (19456, "0.75"), "9B": (23552, "0.92")}
api = Blueprint("rua", __name__, url_prefix="/api/rua")
local = build_opener(ProxyHandler({}))


def command(*args):
    return subprocess.run(args, text=True, capture_output=True, check=True, timeout=10).stdout.strip()


def gpus():
    rows = command("nvidia-smi", "--query-gpu=index,uuid,memory.free,memory.total",
                   "--format=csv,noheader,nounits")
    result = []
    for row in rows.splitlines():
        index, uuid, free, total = map(str.strip, row.split(","))
        result.append(dict(index=int(index), uuid=uuid, free=int(free), total=int(total)))
    return result


def active(unit):
    return command("systemctl", "--user", "show", unit, "-p", "ActiveState", "--value") in (
        "active", "activating", "deactivating")


def current_model():
    if active(UNIT):
        try:
            with local.open(BASE + "/models", timeout=1) as response:
                return json.load(response)["data"][0]["id"]
        except (OSError, ValueError, KeyError, IndexError):
            pass
    return None


def download_unit(model):
    return f"rua-download-{model.lower()}.service"


def launch(unit, *args):
    command("systemd-run", "--user", "--collect", "--unit=" + unit,
            "--property=TimeoutStopSec=30", "--property=KillMode=control-group",
            "--working-directory=" + str(ROOT), *args)


@api.errorhandler(subprocess.SubprocessError)
@api.errorhandler(OSError)
def failure(exc):
    return jsonify(error="无法操作本机 RUA 服务，请检查 systemd、驱动和环境。"), 503


def model_status(model):
    total = MODELS[model][1]
    path = directory(model)
    verified = ready(model)
    downloaded = total if verified else 0
    if not verified:
        for item in (path / "model.safetensors.part", *path.glob(".chunk-*")):
            try:
                downloaded += item.stat().st_size
            except FileNotFoundError:
                continue
    return dict(ready=verified, downloading=active(download_unit(model)),
                min_free_mib=LIMITS[model][0], percent=min(100, downloaded * 100 // total))


@api.get("/status")
def status():
    running = active(UNIT)
    model = current_model() if running else None
    return jsonify(environment=(ENV / "vllm").is_file(), gpus=gpus(), model=model,
                   state="ready" if model else ("starting" if running else "stopped"),
                   models={k: model_status(k) for k in MODELS})


@api.post("/download")
def download():
    model = selected()
    if not model:
        return jsonify(error="请选择 4B 或 9B"), 400
    if not (ENV / "python").is_file():
        return jsonify(error="请先安装 rua_serve 环境"), 409
    if ready(model) or active(download_unit(model)):
        return jsonify(error="权重已就绪或下载中"), 409
    ROOT.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(ROOT).free < MODELS[model][1] + 2 * 1024**3:
        return jsonify(error="磁盘剩余空间不足"), 409
    launch(download_unit(model), str(ENV / "python"),
           str(Path(__file__).with_name("rua_models.py")), model)
    return jsonify(state="downloading"), 202


def selected():
    body = request.get_json(silent=True)
    model = body.get("model") if isinstance(body, dict) else None
    return model if isinstance(model, str) and model in MODELS else None


@api.post("/start")
def start():
    model = selected()
    if not model:
        return jsonify(error="请选择 4B 或 9B"), 400
    index = request.get_json().get("gpu")
    if type(index) is not int or index < 0:
        return jsonify(error="GPU 编号无效"), 400
    if active(UNIT):
        return jsonify(error="已有 RUA 实例，请先停止"), 409
    if not ready(model) or not (ENV / "vllm").is_file():
        return jsonify(error="环境或已校验权重尚未就绪"), 409
    gpu = next((g for g in gpus() if g["index"] == index), None)
    minimum, fraction = LIMITS[model]
    if not gpu or gpu["free"] < max(minimum, gpu["total"] * float(fraction) + 512):
        return jsonify(error=f"GPU 不可用或空闲显存不足，至少需要 {minimum} MiB"), 409
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", PORT))
    launch(UNIT, "--setenv=CUDA_DEVICE_ORDER=PCI_BUS_ID", f"--setenv=CUDA_VISIBLE_DEVICES={index}",
           "--setenv=HF_HUB_OFFLINE=1",
           "--setenv=VLLM_NO_USAGE_STATS=1", str(ENV / "vllm"), "serve", str(directory(model)),
           "--served-model-name", f"Fast-RUA-{model}-SFT", "--host", "127.0.0.1",
           "--port", str(PORT), "--gpu-memory-utilization", fraction, "--max-model-len", "8192",
           "--max-num-seqs", "1", "--enforce-eager", "--dtype", "bfloat16",
           "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_xml",
           "--max-num-batched-tokens", "2048", "--mm-processor-kwargs", json.dumps({"max_pixels": 524288}),
           "--limit-mm-per-prompt", '{"image":3,"video":0}')
    return jsonify(state="starting"), 202


@api.post("/stop")
def stop():
    if not request.is_json:
        return jsonify(error="需要 JSON 请求"), 400
    if active(UNIT):
        command("systemctl", "--user", "stop", "--no-block", UNIT)
    return jsonify(state="stopping"), 202


@api.get("/logs")
def logs():
    return jsonify(log=command("journalctl", "--user", "-u", UNIT, "-u", download_unit("4B"),
                               "-u", download_unit("9B"), "--no-pager", "-n", "60", "-o", "cat")[-12000:])


def valid_messages(messages):
    if not isinstance(messages, list) or not messages:
        return False
    for msg in messages:
        if not isinstance(msg, dict):
            return False
        content = msg.get("content")
        if isinstance(content, str) or (content is None and msg.get("tool_calls")):
            continue
        if not isinstance(content, list):
            return False
        for part in content:
            if not isinstance(part, dict):
                return False
            if part.get("type") == "text" and isinstance(part.get("text"), str):
                continue
            image = part.get("image_url")
            if (part.get("type") != "image_url" or not isinstance(image, dict)
                    or not str(image.get("url")).startswith(("data:image/jpeg;base64,", "data:image/png;base64,"))):
                return False
    return True


@api.post("/v1/chat/completions")
def chat():
    if request.content_length is None or request.content_length > 12 * 1024**2:
        return jsonify(error="请求需提供长度且不超过 12 MiB"), 413
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not valid_messages(data.get("messages")) or type(data.get("stream", False)) is not bool:
        return jsonify(error="请使用文本或内嵌 PNG/JPEG，并提供布尔类型的 stream"), 400
    model = current_model()
    if not model or data.get("model", model) != model:
        return jsonify(error="请求的 RUA 模型尚未就绪"), 409
    payload = {k: data[k] for k in ("messages", "tools", "tool_choice", "temperature",
                                     "top_p", "max_tokens", "stop") if k in data}
    payload.update(model=model, chat_template_kwargs={"enable_thinking": False})
    if data.get("stream"):
        payload.update(stream=True, stream_options={"include_usage": True})
    req = Request(BASE + "/chat/completions", data=json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json"})
    try:
        upstream = local.open(req, timeout=120)
        if data.get("stream"):
            response = Response(iter(upstream.readline, b""), mimetype="text/event-stream",
                                headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"})
            response.call_on_close(upstream.close)
            return response
        with upstream:
            return jsonify(json.load(upstream))
    except HTTPError as exc:
        return jsonify(error=f"vLLM 返回 HTTP {exc.code}，请检查输入和上下文长度"), exc.code
