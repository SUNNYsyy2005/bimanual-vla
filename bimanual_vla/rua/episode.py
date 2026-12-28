"""Bounded in-memory task history. Proposals and verified hardware outcomes are distinct."""
from collections import deque
import os
from pathlib import Path
import sys
import time

from .client import strict_json


class Episode:
    def __init__(self):
        self.reset()

    def reset(self):
        self.history = deque(maxlen=8)
        self.started = None
        self.turns = 0
        self.ended = False

    def begin(self, *, max_turns=24, max_seconds=600):
        if self.ended:
            self.reset()
        if self.started is None:
            self.started = time.monotonic()
        if self.turns >= max_turns or time.monotonic() - self.started > max_seconds:
            self.ended = True
            raise ValueError("Session limit reached. Review the scene and send again to begin a new task.")
        self.turns += 1
        if not self.history:
            return ""
        return ("Recent task events, oldest first. Only verified execution changed the robot. "
                "Use the current image for positions.\n" + "\n".join(self.history))

    def record(self, kind, text):
        self.history.append(f"{self.turns} {kind}: {text[:800]}")


def finish(calls):
    if not isinstance(calls, list) or len(calls) != 1 or not isinstance(calls[0], dict):
        return None
    call = calls[0]
    fn = call.get("function")
    if not isinstance(fn, dict) or fn.get("name") != "finish":
        return None
    args = fn.get("arguments")
    if isinstance(args, str):
        args = strict_json(args)
    if (call.get("type") != "function" or not isinstance(args, dict) or set(args) != {"evidence"}
            or not isinstance(args["evidence"], str) or not args["evidence"].strip()):
        raise ValueError("Task completion requires visible evidence")
    return args["evidence"].strip()[:500]


def load_harness():
    from .segmentation import HARNESS
    root = Path(os.getenv("FAST_RUA_HARNESS", HARNESS)).expanduser() / "src"
    if (root / "rua_harness").is_dir() and str(root) not in sys.path:
        sys.path.append(str(root))


def perception_session(instruction, images, observations):
    load_harness()
    try:
        from .harness_session import PiperSession
    except ModuleNotFoundError as exc:
        if exc.name != "rua_harness":
            raise
        return None
    return PiperSession(instruction, images, observations)
