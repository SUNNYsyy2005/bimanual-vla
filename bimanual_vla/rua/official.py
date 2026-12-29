"""Pinned Fast-RUA Episode, with a local task card and Dashboard transport."""
from pathlib import Path
import re
import tempfile
import time

from rua_harness.kernel.host import Kernel
from rua_harness.runtime.conversation import Conversation
from rua_harness.runtime.episode import Episode, Settings
from rua_harness.runtime.llm import Reply

from . import autonomy, client, inference_watch, piper_tools
from .piper_session import MASK_USAGE, PiperSession, SYSTEM


def model_window(messages):
    """Keep the task and whole recent tool exchanges within the 8K Dashboard context."""
    turns = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
    if len(turns) <= 2:
        return messages
    # Never split a tool call from its result. The kernel retains its variables.
    tail = messages[turns[-2]:]
    trimmed = messages[:2].copy()
    for m in tail:
        if m["role"] == "tool" and len(m["content"]) > 2000:
            m = dict(m, content=m["content"][:1200] + "\n…\n" + m["content"][-700:])
        trimmed.append(m)
    return trimmed


class Dashboard:
    def __init__(self, session, refreshed_prompt):
        self.session = session
        self.refreshed_prompt = refreshed_prompt
        self.proposal = None

    def settings(self):
        return {"transport": "dashboard", "stream": False}

    def close(self):
        pass

    def ask(self, messages, tools, *, deadline, stop, refreshed=False):
        s = self.session
        s.stop.check()
        url, token, model, _ = s.args
        window = model_window(messages)
        monitor = "Live depth monitoring enabled." if s.collision_check else "Live depth monitoring OFF."
        if len(window) < len(messages):
            window.insert(2, {"role": "user", "content":
                f"Older turns omitted. {monitor} {s.count} verified moves. Current {s.status_text()}\n{s.det.hint}"})
        if self.proposal and self.proposal[0] != s.seq:
            self.proposal = None
        if s.rejected_preview and len(tools) > 1:
            self.proposal = None
            # A repeated failed cell is a poor example for a small policy. Retain
            # the task and current pictures, not the executable failed attempts.
            feedback = (f"{s.rejected_turns} rejected planning turns. {s.count} verified moves.\n"
                        f"{monitor} {s.status_text()}\n{s.det.hint}\n{s.rejected_preview}\n")
            if s.checked_option is not None and s.full_option:
                choice = ("Original orientation rejected. Complete alternative at the requested XYZ. "
                          "Review the changed orientation for this task. If suitable, explicitly select "
                          "it in a new cell. Execution will replan and recheck the scene. "
                          "Do not assume this is a verified grasp.\n"
                          f"print(robot.goto('right', {s.checked_option}, dry_run=False))")
                self.proposal = (s.seq, choice)
                feedback += choice
            elif s.checked_option is not None:
                choice = ("The final goal was rejected. Do not retry it. Review this intermediate pose only. "
                          "Geometry checked, environment clearance unverified. If appropriate, select this "
                          "single intermediate step in a new Python cell, then observe again. "
                          "If unsafe or unsure finish stuck.\n"
                          f"print(robot.goto('right', {s.checked_option}, dry_run=False))")
                self.proposal = (s.seq, choice)
                feedback += choice
            else:
                feedback += ("No checked approach. Do not repeat the rejected goal or lift blindly. "
                             "Preview a different feasible pose or finish with status stuck. "
                             "Never bypass a failed collision check.")
            window = [messages[0], {"role": "user", "content":
                      client._image_content(s.obs.scene) + [{"type": "text", "text": s.instruction + "\n" + feedback}]}]
        elif self.proposal and len(tools) > 1:
            # A read-only cell on the same exposure can otherwise bring the
            # failed code back into context without the alternative waypoint.
            window = [*window, {"role": "user", "content": self.proposal[1]}]
        payload = dict(messages=window, tools=tools, tool_choice="auto", model=model,
                       max_tokens=1024, stream=False, temperature=0)
        for attempt in range(2):
            s.stop.check()
            if stop() or time.monotonic() >= deadline:
                raise RuntimeError("Late reply discarded")
            msg, trace = inference_watch.request(
                s.obs, s.stop, deadline, stop, url, token, payload, s.notify)
            s.moved = False
            if s.refresh_after_inference(trace):
                self.proposal = None
                if refreshed or len(tools) == 1:
                    raise RuntimeError("Stale inference discarded. Cannot confirm current task state.")
                return self.ask(self.refreshed_prompt(), tools, deadline=deadline, stop=stop, refreshed=True)
            s.stop.check()
            if stop() or time.monotonic() >= deadline:
                raise RuntimeError("Late reply discarded")
            try:
                calls = self._validate_calls(msg)
                break
            except ValueError:
                if attempt or len(tools) == 1:
                    raise
                # The malformed reply never enters the worker or the history.
                payload = dict(payload, messages=[*window, {"role": "user", "content":
                    "Invalid tool format. Nothing executed. Return one valid python or finish tool call."}])
        return Reply(str(msg.get("content") or ""), calls, "tool_calls" if calls else "stop", {})

    @staticmethod
    def _validate_calls(msg):
        calls = msg.get("tool_calls")
        if calls is None:
            calls = []
        if not isinstance(calls, list) or len(calls) > 1:
            raise ValueError("Expected one python or finish tool")
        for call in calls:
            if not isinstance(call, dict) or call.get("type") != "function":
                raise ValueError("Invalid tool envelope")
            fn = call.get("function")
            if not isinstance(fn, dict) or fn.get("name") not in ("python", "finish"):
                raise ValueError("Unsupported tool. Official Fast-RUA requires python or finish.")
            args = fn.get("arguments")
            if isinstance(args, str):
                args = client.strict_json(args)
            if not isinstance(args, dict):
                raise ValueError("Expected named tool arguments")
            if fn["name"] == "python":
                if set(args) != {"code"} or not isinstance(args["code"], str) or not args["code"].strip():
                    raise ValueError("Expected a Python cell")
            elif (set(args) != {"status", "summary"} or not isinstance(args["summary"], str)
                  or not args["summary"].strip() or args["status"] not in
                  ("completed", "stuck", "keep_partial", "no_budget")):
                raise ValueError("Expected finish status and supporting summary")
        return calls


class PiperKernel(Kernel):
    last_error = None

    def run(self, code):
        result = super().run(code)
        self.last_error = result.error if not result.stopped else None
        return result


class PiperEpisode(Episode):
    def _setup(self):
        session, cfg = self.session, self.s
        session.open(cfg, self.rec, self._attach)
        self.gateway = Dashboard(session, self._refreshed_prompt)
        self.tools = session.tools()
        self.conv = Conversation(SYSTEM, images_max=cfg.images_max, images_low=cfg.images_low,
                                 bytes_max=cfg.images_bytes_max, quality=cfg.jpeg_quality)
        self.kernel = PiperKernel(self.rec.workspace, session.dispatch, cpu_s=cfg.cell_cpu_s,
                             idle_s=cfg.cell_idle_s, total_s=cfg.cell_total_s, proxy=session.proxy,
                             timing=session.timing, log=self.rec.event)
        self.kernel.start()
        note = self.kernel.sandbox_note
        if not re.search(r"landlock ABI [1-9]\d*: files limited", note) or not re.search(
                r"seccomp: [1-9]\d* instructions", note):
            raise RuntimeError("Worker isolation unavailable. No model code was run.")
        setup = self.kernel.run(piper_tools.BOOTSTRAP)
        if setup.error or setup.stopped or setup.calls or setup.restarted:
            raise RuntimeError(f"Piper tool initialization failed: {setup.error}")
        text, self.used = session.card(cfg)
        # Let a fresh camera pair replace the opening images while keeping the task text.
        self.conv.user(text, [self._keep(self.conv.picture(img, name, kind=name))
                              for name, img in session.start_pictures()])
        self.deadline = session.stop.deadline
        self.t_agent = time.monotonic()

    def _refreshed_prompt(self):
        # Keep picture numbering and records, discard stale model instructions.
        session = self.session
        self.conv.messages[1:] = []
        text, self.used = session.card(self.s)
        self.conv.user(text + "\n" + session.refresh_reason +
                       " Replan from this frame. Do not reuse stale masks, coordinates or deltas.",
                       [self._keep(self.conv.picture(img, name, kind=name))
                        for name, img in session.start_pictures()])
        self.conv.trim()
        return self.conv.wire()

    def _cell(self, code):
        session = self.session
        session.stop.check()
        if self.kernel.starts != 1 or self.kernel.proc.poll() is not None:
            raise RuntimeError("Worker ended. No restart during a live task.")
        session.notify((f"Fast-RUA turn {self.turns} · sandbox\n{code[:1000]}", None))
        session.stop.last_error = ""
        session.refresh_reason = ""
        session.rejected_preview = ""
        session.checked_option = None
        session.full_option = False
        session.preview_key = None
        answer = super()._cell(code)
        # The generic proxy treats unknown holding as an obstructed close.
        # Piper has no holding sensor. Report the measured opening separately.
        answer = answer.replace("closed, but the fingers stayed about fully open (blocked?)",
                                "near closed, holding unknown")
        answer = re.sub(r"the fingers did not close \(still ~[0-9.]+ cm apart\)",
                        "measured opening reported below, holding unknown", answer)
        blocked = (session.rejected_preview and self.kernel.last_error and
                   self.kernel.last_error.endswith("NotExecuted: Review the rejected preflight before requesting motion."))
        if blocked:
            answer = answer.replace(self.kernel.last_error, "Motion skipped after failed preflight.")
        if self.kernel.last_error and not session.refresh_reason and not blocked:
            session.stop.last_error = (f"Model Python · turn {self.turns}\n"
                                       + self.kernel.last_error[-1200:])
            if "Robot.gripper() got an unexpected keyword argument 'fraction'" in self.kernel.last_error:
                answer = ("Use robot.gripper('right', opening=...) with the intended fraction from 0 to 1. "
                          "Check the current state before issuing a new command.\n" + answer)
            if "robot.look" in code and "masks" in code:
                error = self.kernel.last_error
                if "SyntaxError: positional argument follows keyword argument" in error:
                    answer = ("Correct the syntax in a new observation-only cell. "
                              "Recreate the variables from the failed cell.\n" + MASK_USAGE + "\n" + answer)
                elif "AttributeError:" in error and "has no attribute 'find'" in error:
                    answer = MASK_USAGE + "\n" + answer
        session.stop.check()
        if self.kernel.starts != 1 or self.kernel.proc is None or self.kernel.proc.poll() is not None:
            raise RuntimeError("Worker interrupted")
        if session.rejected_preview and not session.over:
            session.count_rejection()
            answer = (f"Preflight rejected · no motion from this preview. {session.rejected_preview}\n"
                      f"{session.status_text()}\nReplan from the current pose.\n{answer[:850]}")
        elif session.refresh_reason and not session.over:
            session.vision.look("all")
            guidance = (f"{session.status_text()} Do not repeat the old relative move or operate the gripper."
                        if session.moved else "No movement. Plan from these fresh views.")
            answer = (f"New observation · {session.refresh_reason}\n{guidance}\n"
                      f"{session.det.hint}\n{answer}")
        elif session.moved and not session.over:
            answer += f"\n{session.status_text()}\n{session.det.hint}"
        session.notify((f"Fast-RUA turn {self.turns} · {session.count} verified\n{answer[:1400]}", None))
        return answer

    def _loop(self):
        super()._loop()
        s = self.session
        if self.finish and self.finish["status"] == "completed":
            s.stop.check()
            if s.pickup.stages or s.pickup.result == "check_release" or s.det.issues:
                raise RuntimeError("Cannot confirm completion with pending pickup or release checks.")
            if s.unverified_motion:
                raise RuntimeError("Cannot confirm completion with an unverified goto endpoint.")
            s.observe()
            self.conv.user("Verify completion independently on fresh views. Return only finish.",
                           [self._keep(self.conv.picture(img, name, kind=name)) for name, img in s.start_pictures()])
            self.conv.trim()
            reply = self.gateway.ask(self.conv.wire(), self.tools[1:], deadline=self.deadline, stop=lambda: s.over)
            if not reply.calls or reply.calls[0]["function"]["name"] != "finish":
                raise RuntimeError("Completion not confirmed. Further actions discarded.")
            args = reply.calls[0]["function"]["arguments"]
            if isinstance(args, str):
                args = client.strict_json(args)
            if args["status"] != "completed":
                raise RuntimeError("Completion disputed: " + args["summary"])
            self.finish["summary"] = args["summary"]


def run(args, live, identity, sam, stop, report, *, collision_check=True):
    session = PiperSession(args, live, identity, sam, stop, report, collision_check=collision_check)
    cfg = Settings(model=args[2], budget_s=autonomy.MAX_SECONDS, max_turns=autonomy.MAX_STEPS,
                   images_max=3, images_low=2, images_bytes_max=5000000, cell_cpu_s=8,
                   cell_idle_s=12, cell_total_s=180, stream=False, nudges=1)
    with tempfile.TemporaryDirectory(prefix="piper-episode-") as tmp:
        from .piper_servo import EpisodeWriter
        episode = PiperEpisode(session, cfg, Path(tmp))
        stop.writer = EpisodeWriter(identity)
        try:
            episode.run()
        finally:
            try:
                stop.writer.close()
            finally:
                del stop.writer
                if hasattr(session, "vision"):
                    session.vision.close()
        # A stop can coincide with a driver exception. The panel displays the
        # stop reason separately, so preserve the actual execution fault too.
        if session.fault:
            raise RuntimeError(session.fault)
        stop.check()
        if episode.errors or not episode.finish:
            raise RuntimeError(" · ".join(episode.errors) or episode.end)
        return (f"Fast-RUA reports {episode.finish['status']} · {session.count} verified moves\n"
                + episode.finish["summary"])
