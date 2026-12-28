"""Piper's read-only Fast-RUA session adapter. Motion remains outside model dispatch."""
import json
import numpy as np
from rua_harness.runtime.conversation import Conversation
from rua_harness.runtime.session import Session

from .rgbd import Views


class PiperSession(Session):
    bench = "piper"

    def __init__(self, instruction, images, observations):
        super().__init__({"task_name": instruction})
        self.images = images
        self.observations = observations
        self.perception = isinstance(images, Views)
        self.calls = 0
        self.evidence = None

    @property
    def over(self):
        return self.evidence is not None or self.calls >= 3

    @property
    def verdict(self):
        return None if not self.evidence else {"reported": self.evidence, "verified": False}

    @property
    def step(self):
        return self.calls

    @property
    def step_limit(self):
        return 3

    def frames(self):
        return {label: np.asarray(im) for label, im in self.images.items()}

    def dispatch(self, name, args, kwargs):
        if self.over or args:
            raise ValueError("Invalid read-only request or exceeded tool budget")
        self.calls += 1
        if name == "find" and not kwargs:
            return self.observations or "No SAM3 results available."
        if name == "measure" and self.perception and set(kwargs) == {"view", "x", "y"}:
            view, x, y = kwargs["view"], kwargs["x"], kwargs["y"]
            if view not in self.images.matrices or type(x) is not int or type(y) is not int:
                raise ValueError("No transform for this view or invalid pixel")
            w, h = self.images[view].size
            if not (4 <= x < w - 4 and 4 <= y < h - 4):
                raise ValueError("Pixel outside measurable area")
            mask = np.zeros((h, w), bool)
            mask[y-4:y+5, x-4:x+5] = True
            point = self.images.measure(view, mask)
            return json.dumps({"frame": "right_arm_base", "surface_m": point.round(5).tolist()})
        raise ValueError("Unsupported perception tool")

    def respond(self, payload, message, call, arguments):
        """Return text as an OpenAI tool result, retaining the same observation."""
        name = call["function"]["name"]
        try:
            result = self.dispatch(name, (), arguments)
        except ValueError as exc:
            self.errors.append(str(exc))
            result = f"Unavailable: {exc}. Do not guess coordinates."
        conversation = Conversation(payload["messages"][0]["content"])
        conversation.messages.extend(payload["messages"][1:])
        call_id = call.get("id") or f"read_{self.calls}"
        normalized = {"id": call_id, "type": "function",
                      "function": {"name": name, "arguments": json.dumps(arguments)}}
        conversation.assistant(message.get("content") or "", [normalized])
        conversation.tool(call_id, result)
        payload["messages"] = conversation.wire()
