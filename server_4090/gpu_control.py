"""Opt-in controls for local NVIDIA compute processes owned by the service uid."""
import ctypes
import os
from pathlib import Path
import platform
import select
import signal
import threading
import time

from flask import jsonify, request


def _open_pid(pid):
    if hasattr(os, "pidfd_open"):
        return os.pidfd_open(pid)
    # Some Conda builds omit os.pidfd_open even with a recent Linux kernel.
    if platform.system() == "Linux" and platform.machine() == "x86_64":
        fd = ctypes.CDLL(None).syscall(434, pid, 0)  # __NR_pidfd_open
        if fd >= 0:
            return fd
    raise OSError("pidfd unavailable")


def _identity(pid):
    if type(pid) is not int or not 1 < pid <= 4194304 or pid in (os.getpid(), os.getppid()):
        return None
    proc = Path("/proc") / str(pid)
    uid = os.geteuid()
    try:
        if not uid or proc.stat().st_uid != uid:
            return None
        # stat field 22 (starttime) follows the command, which may contain ')'.
        start = (proc / "stat").read_bytes().rsplit(b") ", 1)[1].split()[19]
        return start.decode("ascii") if start.isdigit() else None
    except (OSError, IndexError):
        return None


def register(app, inventory):
    if not hasattr(signal, "pidfd_send_signal"):
        raise RuntimeError("GPU control requires signal.pidfd_send_signal")
    pending = {}
    lock = threading.Lock()

    def decorate(gpus):
        with lock:
            for key, expiry in list(pending.items()):
                if expiry <= time.monotonic():
                    del pending[key]
            for gpu in gpus:
                for item in gpu.get("processes", []):
                    start = _identity(item["pid"])
                    if start and gpu.get("uuid"):
                        item["start_ticks"] = start
                        item["can_force"] = (gpu["uuid"], item["pid"], start) in pending

    @app.post("/api/gpus/processes/stop")
    def stop_gpu_process():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify(error="需要 JSON 请求"), 400
        pid, start = data.get("pid"), data.get("start_ticks")
        uuid, force = data.get("gpu_uuid"), data.get("force", False)
        if (type(pid) is not int or not isinstance(start, str) or not start.isdigit()
                or not isinstance(uuid, str) or not uuid or type(force) is not bool):
            return jsonify(error="进程参数无效"), 400
        if _identity(pid) != start:
            return jsonify(error="进程已变化或不属于当前账号，请刷新"), 409
        try:
            fd = _open_pid(pid)
        except OSError:
            return jsonify(error="无法锁定该进程，请刷新"), 409
        try:
            key = uuid, pid, start
            current = inventory(strict=True)
            if not any(g.get("uuid") == uuid and p.get("pid") == pid
                       for g in current for p in g.get("processes", [])):
                return jsonify(error="该进程已不在此 GPU 的计算进程列表中"), 409
            with lock:
                if _identity(pid) != start:
                    return jsonify(error="进程身份已变化，请刷新"), 409
                if force and pending.get(key, 0) <= time.monotonic():
                    return jsonify(error="请先尝试正常结束"), 409
                signal.pidfd_send_signal(fd, signal.SIGKILL if force else signal.SIGTERM)
                pending.pop(key, None)
            app.logger.info("GPU process stop gpu=%s pid=%d force=%s", uuid, pid, force)
            poll = select.poll()
            poll.register(fd, select.POLLIN)
            exited = bool(poll.poll(3000))
            if not exited and not force:
                with lock:
                    pending[key] = time.monotonic() + 60
            return jsonify(pid=pid, exited=exited, force=force)
        except OSError:
            return jsonify(error="进程已退出或无法发送信号，请刷新"), 409
        finally:
            os.close(fd)

    return decorate
