"""One synchronous, exclusively owned writer for a Piper episode."""
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from threading import Lock
import time

import numpy as np

from bimanual_vla.deployment.hardware_safety import query_limits
from bimanual_vla.deployment.piper_execution import MoveJCommand, dwell, jaw_units, low_speed, publish_move_j
from . import motion_log


def publish_right(driver, joints, opening, speed_pct, guard, reader=None):
    """RUA keeps its 200 effort setting and optional segment-local echo checks."""
    def expect(side, key, payload):
        reader.expect(key, payload)

    return publish_move_j({"right": driver}, {"right": MoveJCommand(joints, opening)},
                          speed_pct=speed_pct, effort=200, guard=guard,
                          expect=expect if reader is not None else None)


def motors_quiet(speeds):
    return speeds is not None and len(speeds) == 6 and all(abs(v) < .01 for v in speeds)


class EndpointDwell:
    """Read-only MOVE_J counterpart of the VLA native hold check."""

    def __init__(self):
        self.previous = None
        self.since = self.still_since = None
        self.still = False
        self.pose_since = self.anchor = None
        self.pose_stable = False
        self.quiet_ms = 0.

    def update(self, stamp, actual, tcp, status, speeds=None):
        stable = False
        if self.previous is not None:
            at, joints, pose = self.previous
            dt = stamp - at
            stable = 0 < dt <= .05 and low_speed(
                dt, actual[:6] - joints, tcp[:3, 3] - pose[:3, 3],
                tcp[:3, :3] @ pose[:3, :3].T)
        # A steady encoder pose allows more observation time only. Motor
        # pulses must still reset the separate low-speed confirmation window.
        fresh = speeds is not None and len(speeds) == 6 and np.isfinite(speeds).all()
        if (not stable or not fresh or self.anchor is None
                or np.max(abs(actual[:6] - self.anchor[:6])) > .0003
                or abs(actual[6] - self.anchor[6]) > .0001):
            self.anchor = actual.copy()
            self.pose_since = None
        self.pose_since, self.pose_stable = dwell(self.pose_since, stamp, stable and fresh, .2)
        self.previous = stamp, actual[:6].copy(), tcp.copy()
        self.still_since, self.still = dwell(self.still_since, stamp, stable and motors_quiet(speeds), .2)
        self.quiet_ms = 0. if self.still_since is None else 1000 * (stamp - self.still_since)
        self.since, ready = dwell(self.since, stamp, stable and status == 0, .2)
        return ready


class EpisodeWriter:
    """Keep SDK ownership across goals. No queued goals or idle heartbeat on CAN."""
    def __init__(self, identity):
        self.identity = identity
        self.busy = Lock()
        self.driver = None
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rua-servo")
        self.preview = None
        self.jaw = None

    def checked(self, obs, route):
        self.preview = (obs, route.copy())

    def consume(self, obs, route):
        proof, self.preview = self.preview, None
        return (proof is not None and np.array_equal(proof[0].q, obs.q)
                and proof[0].binding == obs.binding and proof[0].tx == obs.tx
                and np.array_equal(proof[1], route))

    def run(self, obs, route, live, stop, gentle, collision_check):
        from . import right_arm as arm

        def send():
            stop.check()
            if obs.binding != self.identity or arm.binding() != self.identity:
                raise RuntimeError("Writer binding changed")
            if self.driver is None:
                self.driver = arm.connect_piper(self.identity[0])
            else:
                query_limits(self.driver)
            stop.check()
            result = arm._follow_route(obs, route, self.driver, live, stop, gentle,
                                       collision_check=collision_check)
            if route[0, 6] != route[-1, 6]:
                self.jaw = jaw_units(route[-1, 6])
            return result

        if not self.busy.acquire(blocking=False):
            raise RuntimeError("Another motion is already active")
        try:
            return self.pool.submit(copy_context().run, send).result()
        finally:
            self.busy.release()

    def close(self):
        try:
            if self.driver is not None:
                self.pool.submit(self.driver.DisconnectPort).result()
        finally:
            self.pool.shutdown(wait=True)
            self.driver = None


class ServoClock:
    """Use monotonic deadlines without burst catch-up or skipped references."""
    def __init__(self, period, monotonic=time.monotonic):
        self.now = monotonic
        self.period = period
        self.due = self.now() + period

    def wait(self, stop):
        if stop.wait(max(0., self.due - self.now())):
            raise RuntimeError("Stopped sending trajectory")
        now = self.now()
        if now - self.due >= self.period:
            motion_log.record("late", seconds=now-self.due)
        self.due = max(self.due + self.period, now + self.period)


def tracking_speed(requested, config, lead, lag, *, gentle):
    if not gentle:
        return min(requested, config.max_velocity)
    # Reserve a full sampling interval for the next command. Retime the
    # entire Ruckig curve, including its acceleration and braking ramps.
    return min(requested, lead / (lag + 1/config.hz))
