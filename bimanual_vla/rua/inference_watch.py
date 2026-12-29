"""Only the HTTP worker runs concurrently. It never receives a robot or session."""
from concurrent.futures import Future
import threading
import time

import numpy as np

from . import client, motion_log, right_arm as arm

PERIOD = .020


class WaitTrace:
    """Keep extrema across the entire wait, including excursions that return to zero."""

    def __init__(self, obs):
        self.obs = obs
        self.last = np.array(obs.q)
        self.peak = np.zeros(7)
        self.step = np.zeros(7)
        self.j4 = self.idle_zero = None
        self.reversed = False
        self.samples = 0
        self.started = time.monotonic()
        self.last_t = self.started
        self.max_gap = 0.

    def add(self, q):
        now = time.monotonic()
        if np.shape(q) != (7,) or not np.isfinite(q).all():
            raise RuntimeError("Invalid inference feedback")
        offset = np.abs(np.subtract(q, self.obs.q))
        self.peak = np.maximum(self.peak, offset)
        if np.any((self.peak[:6] > .003) & (self.peak[:6] - offset[:6] > .001)):
            self.reversed = True
        self.step = np.maximum(self.step, np.abs(q-self.last))
        self.last = np.array(q)
        self.max_gap = max(self.max_gap, now-self.last_t)
        self.last_t = now
        self.samples += 1
        motion_log.record("inference_feedback", actual=self.last, snapshot_time=self.obs.taken)

    @property
    def shifted(self):
        return (self.idle_recovered or self.peak[:6].max() > .003 or self.step[:6].max() > .003 or
                self.peak[6] > .0006 or self.max_gap > .1)

    @property
    def j4_recovered(self):
        return self.j4 is not None and self.j4.settled

    @property
    def idle_recovered(self):
        return self.j4_recovered or (self.idle_zero is not None and self.idle_zero.settled)

    def check_history(self):
        if self.max_gap > .1:
            raise RuntimeError("Feedback sampling gap during inference")
        if self.peak[6] > .0001:
            raise RuntimeError("Gripper changed during inference")
        if self.idle_zero is not None and self.idle_zero.axis is not None:
            axis = self.idle_zero.axis
            if (not self.idle_zero.settled or self.j4_recovered
                    or np.delete(self.peak[:6], axis).max() > .0003
                    or self.peak[axis] > abs(self.obs.q[axis]) + .0003):
                raise RuntimeError(f"Inconsistent idle J{axis+1} zero history")
            arm.check_pose(self.last, self.obs.q, phase="Idle zero recovery",
                           joint_limit=.0003, grip_limit=.0001)
            return
        if self.peak[:6].max() > .006:
            axis = int(self.peak[:6].argmax())
            raise RuntimeError(f"Large joint displacement during inference J{axis+1}: "
                               f"{self.peak[axis]:.5f} rad (limit 0.006 rad)")
        if self.j4_recovered:
            if np.delete(self.peak[:6], 3).max() > .0003:
                raise RuntimeError("Other joint changed during idle J4 recovery")
            arm.check_pose(self.last, self.obs.q, phase="Idle J4 recovery",
                           joint_limit=.0003, grip_limit=.0001)
            return
        if self.step[:6].max() > .003:
            raise RuntimeError("Abrupt joint change during inference")
        if self.reversed:
            raise RuntimeError("Joint excursion reversed during inference")

    def log(self):
        if self.idle_zero is not None and self.idle_zero.axis is not None:
            zero = self.idle_zero
            motion_log.record("idle_zero_review", joint=zero.axis+1, settled=zero.settled,
                              zero_frames=zero.zero_frames,
                              started=zero.started, returned=zero.returned, reason=zero.invalid)
        if self.j4 is not None and self.j4.zeros:
            motion_log.record("idle_j4", peak_speed_raw=self.j4.peak_speed,
                              first_motor_pending=self.j4.first_motor_pending,
                              motor=self.j4.motor, invalid=self.j4.invalid,
                              fast_samples=self.j4.fast_samples)
        motion_log.record("inference_wait", samples=self.samples, elapsed_s=time.monotonic()-self.started,
                          peak=self.peak, largest_step=self.step, max_gap_s=self.max_gap,
                          j4_zero_frames=self.j4.zeros if self.j4 is not None else 0,
                          j4_recovered=self.j4_recovered,
                          reversed=self.reversed, snapshot_time=self.obs.taken)


def _http(result, url, token, payload):
    try:
        result.set_result(client._reply(url, token, payload, True))
    except Exception as exc:
        result.set_exception(exc)


def request(obs, guard, deadline, stop, url, token, payload, report):
    """Poll the receiver until the response arrives. Discard late HTTP results on stop."""
    def check():
        guard.check()
        if stop() or time.monotonic() >= deadline:
            raise RuntimeError("Late reply discarded")

    check()
    result = Future()
    with arm.idle_feedback(obs) as read:
        trace = WaitTrace(obs)
        trace.j4 = getattr(read, "j4", None)
        trace.idle_zero = getattr(read, "idle_zero", None)
        try:
            trace.add(read())
            check()
            # A blocked HTTP socket must not delay stop or keep a CAN reader alive.
            thread = threading.Thread(target=_http, args=(result, url, token, payload),
                                      name="rua-inference", daemon=True)
            next_report = trace.started + 2.
            thread.start()
            while True:
                if guard.wait(PERIOD):
                    guard.check()
                check()
                done = result.done()
                trace.add(read())
                waiting = trace.j4 is not None and trace.j4.started is not None
                zero = trace.idle_zero
                if zero is not None and zero.axis is not None and not zero.settled:
                    waiting = True
                if done and not waiting:
                    break
                if trace.last_t >= next_report:
                    joint = int(np.argmax(trace.peak[:6]))
                    elapsed = trace.last_t - trace.started
                    label = "Checking idle joint feedback" if waiting else "Model inference"
                    report((f"{label} · {elapsed:.1f} s · read-only CAN · {trace.samples} samples"
                            f"\nPeak drift J{joint+1}: {np.degrees(trace.peak[joint]):.3f} deg"
                            f" · gripper {trace.last[6]*1000:.2f} mm", None))
                    next_report = trace.last_t + 2.
        except RuntimeError as exc:
            if trace.idle_zero is not None and trace.idle_zero.axis is not None:
                motion_log.record("idle_zero_stop", reason=str(exc))
            if trace.j4 is not None and trace.j4.zeros and "J4" in str(exc):
                motion_log.record("idle_j4_stop", reason=str(exc))
            raise
        finally:
            trace.log()
    check()
    return result.result(), trace
