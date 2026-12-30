"""One synchronous, exclusively owned writer for a Piper episode."""
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from threading import Lock
import time

import numpy as np

from bimanual_vla.deployment.hardware_safety import query_limits
from bimanual_vla.deployment.piper_execution import MoveJCommand, dwell, jaw_units, low_speed, publish_move_j
from . import motion_log
from .piper_limits import DRIVER_LIMITS, validated_limits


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
        self.continuous = self.steady_sample = self.pose_stable = False
        self.quiet_ms = 0.

    def update(self, stamp, actual, tcp, status, speeds=None):
        stable = False
        dt = 0.
        if self.previous is not None:
            at, joints, pose = self.previous
            dt = stamp - at
            stable = 0 < dt <= .05 and low_speed(
                dt, actual[:6] - joints, tcp[:3, 3] - pose[:3, 3],
                tcp[:3, :3] @ pose[:3, :3].T)
        # A steady encoder pose allows more observation time only. Motor
        # pulses must still reset the separate low-speed confirmation window.
        fresh = speeds is not None and len(speeds) == 6 and np.isfinite(speeds).all()
        self.continuous = bool(fresh and 0 < dt <= .05)
        self.steady_sample = stable and self.continuous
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


class MotorWindow:
    """Second opinion for an unchanged encoder pose during read-only arrival review.

    Bounded by the sender's 200 samples. Never used for tracking or to
    classify an out-of-tolerance endpoint as reached.
    """

    def __init__(self):
        self.times = []
        self.velocities = []
        self.anchor = None

    def update(self, stamp, actual, status, speeds, dwell):
        if (status != 0 or not dwell.steady_sample or not np.isfinite(stamp)
                or (self.times and not 0 < stamp - self.times[-1] <= .025)
                or (self.anchor is not None and (
                    not np.array_equal(actual[:6], self.anchor[:6])
                    or abs(actual[6] - self.anchor[6]) > .0001))):
            self.times.clear()
            self.velocities.clear()
            self.anchor = None
            return
        if self.anchor is None:
            self.anchor = actual.copy()
        self.times.append(stamp)
        self.velocities.append(tuple(speeds))

    def review(self, quiet_ms):
        if len(self.times) < 60 or self.times[-1] - self.times[0] < 1.:
            return "insufficient unchanged feedback"
        if quiet_ms < 50:
            return "awaiting continuous low speed for 50 ms"
        t = np.asarray(self.times)
        dt = np.diff(t)
        v = np.asarray(self.velocities)
        recent = t[1:] > t[-1] - .2
        for index, x in enumerate(v.T, 1):
            # Apply limits independently. Motion on another axis cannot
            # cancel this one, and opposite speeds cannot hide high energy.
            peak = np.max(abs(x))
            rms = np.sqrt(np.average(x[1:]**2, weights=dt))
            if peak >= .30 or rms >= .10:
                return f"J{index} high speed amplitude"
            tail = x[1:][recent]
            weights = dt[recent]
            if (abs(np.average(x[1:], weights=dt)) >= .01
                    or abs(np.average(tail, weights=weights)) >= .01
                    or np.average(abs(tail) < .01, weights=weights) <= .5):
                return f"J{index} sustained speed"
            active = x[abs(x) >= .01]
            if len(active) < 3:
                continue
            if not (active.min() < 0 < active.max()):
                return f"J{index} repeated one-way pulses"
            # A sustained run followed by reversal can have zero net speed.
            direction = np.where(abs(x) >= .01, np.sign(x), 0)
            start = 0
            for k in range(1, len(x)):
                if direction[k] != direction[k-1]:
                    start = k
                elif direction[k] and t[k] - t[start] >= .1:
                    return f"J{index} sustained directional run"
            # Check both frame cadence and elapsed time under CAN jitter.
            uniform = np.interp(np.linspace(t[0], t[-1], len(t)), t, x)
            for series in (x, uniform):
                power = series @ series
                if power == 0:
                    continue
                n = len(series)
                corr = np.correlate(series, series, "full")[n:n+n//3]
                if np.max(abs(corr)) >= .65 * power:
                    return f"J{index} periodic speed"
        return ""


class ArrivalReview:
    """Bound passive endpoint corrections against the original review pose."""

    def __init__(self, actual):
        self.start = self.anchor = actual.copy()
        self.rebuilding = False

    def update(self, actual, target, dwell, speeds):
        if not dwell.continuous or abs(actual[6] - self.start[6]) > .0001:
            raise RuntimeError("Arrival review lost feedback continuity or gripper stability")
        delta = actual[:6] - self.anchor[:6]
        moved = abs(delta) > .0003
        if not moved.any():
            if not dwell.pose_stable and not (self.rebuilding and dwell.steady_sample):
                raise RuntimeError("Lost stationary evidence during arrival review")
            self.rebuilding = not dwell.pose_stable
            return False

        remaining = target[:6] - self.anchor[:6]
        if (not motors_quiet(speeds)
                or np.max(abs(actual[:6] - self.start[:6])) > .003
                or np.any(delta[moved] * remaining[moved] <= 0)
                or np.any(abs(delta[moved]) > abs(remaining[moved]))
                or np.any(abs(actual[:6] - target[:6]) > abs(self.start[:6] - target[:6]) + .0003)):
            raise RuntimeError("Arrival drift outside bounded correction toward target")
        self.anchor = actual.copy()
        self.rebuilding = True
        return True


class AdaptiveSpeed:
    """Episode-local feedback. Only change speed between checked profiles."""

    def __init__(self):
        self.cap = self.hz = self.previous = None
        self._reset()

    def _reset(self):
        self.ages = []
        self.peak_lead = self.peak_rate = 0.

    def observe(self, age, lead, step):
        # Record once per fresh motion tick, never during dwell or catch-up.
        self.peak_lead = max(self.peak_lead, lead)
        rate = step * self.hz
        self.peak_rate = max(self.peak_rate, rate)
        # Near rest identical references make the matched age ambiguous.
        if rate >= .2:
            self.ages.append(age)

    def select(self, requested, config, lead, lag, *, gentle):
        limit = tracking_speed(requested, config, lead, lag, gentle=gentle)
        period = 1 / config.hz
        budget = .9 * lead
        initial = budget / (lag + period)
        if self.cap is None or self.hz != config.hz:
            self.cap = initial
            self._reset()
        self.hz = config.hz
        age = None
        # Leave 10% of the lead budget for jitter and residual tracking error.
        # A slow sample set can reduce speed but cannot authorize a speedup.
        if len(self.ages) >= 8:
            age = float(np.percentile(self.ages, 90))
            predicted = budget / (age + period)
            if self.peak_lead:
                predicted = min(predicted, self.peak_rate * budget / self.peak_lead)
            self.cap = min(self.cap * 1.15, predicted)
        if self.peak_lead > budget:
            self.cap = min(self.cap, self.previous * budget / self.peak_lead)
        self.cap = min(self.cap, config.max_velocity)
        speed = min(limit, self.cap)
        motion_log.record("adaptive_speed", samples=len(self.ages), age_s=age,
                          peak_lead_rad=self.peak_lead, peak_rate=self.peak_rate,
                          requested=requested, selected=speed, gentle=gentle)
        self.previous = speed
        self._reset()
        return speed


class EpisodeWriter:
    """Keep SDK ownership across goals. No queued goals or idle heartbeat on CAN."""
    def __init__(self, identity):
        self.identity = identity
        self.adaptive = AdaptiveSpeed()
        self.limit_token = None
        self.busy = Lock()
        self.driver = None
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rua-servo")
        self.preview = None
        self.jaw = None

    def _read_limits(self, stop):
        from . import right_arm as arm
        stop.check()
        if arm.competing_controller_processes() or arm.binding() != self.identity:
            raise RuntimeError("Right arm binding changed or another controller is active.")
        if self.driver is None:
            # connect_piper performs the first validated six-motor query.
            self.driver = arm.connect_piper(self.identity[0])
        else:
            query_limits(self.driver)
        stop.check()
        if self.driver.GetCanName() != self.identity[1] or arm.binding() != self.identity:
            raise RuntimeError("Writer binding changed during limit query")
        return getattr(self.driver, "_vla_joint_limits", None)

    def prepare_limits(self, stop):
        """Pin an immutable copy before the first observation and CAN TX count."""
        if self.limit_token is not None or DRIVER_LIMITS.get() is not None:
            raise RuntimeError("Driver limits already active")
        with self.busy:
            limits = self.pool.submit(self._read_limits, stop).result()
        limits = validated_limits(limits)
        self.limit_token = DRIVER_LIMITS.set(limits)
        motion_log.record("driver_config", limits=limits,
                          protocol=str(getattr(self.driver, "_vla_protocol", "unknown")),
                          firmware=str(getattr(self.driver, "_vla_firmware_version", "") or "unknown"),
                          speed_unit_verified=bool(getattr(self.driver, "_vla_speed_unit_verified", False)))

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
            pinned = DRIVER_LIMITS.get()
            if pinned is None or self.limit_token is None:
                raise RuntimeError("Driver limits missing before motion")
            if not np.array_equal(validated_limits(self._read_limits(stop)), pinned):
                raise RuntimeError("Driver joint limits changed since planning. No motion sent.")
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
            if self.limit_token is not None:
                DRIVER_LIMITS.reset(self.limit_token)
                self.limit_token = None
            self.pool.shutdown(wait=True)
            self.driver = None


class ServoClock:
    """Use monotonic deadlines without burst catch-up or skipped references."""
    def __init__(self, period, monotonic=time.monotonic):
        self.now = monotonic
        self.period = period
        self.due = self.now() + period

    def after_feedback_wait(self):
        # Do not compress the next tick to make up for a late CAN frame.
        self.due = max(self.due, self.now() + self.period)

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
