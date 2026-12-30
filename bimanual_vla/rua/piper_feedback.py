"""Segment-local SocketCAN receiver. Only the existing SDK writer transmits."""
from collections import deque
from contextvars import ContextVar
import socket
import struct
import time

from bimanual_vla.deployment.piper_execution import firmware_fault, RAD_FACTOR

from . import motion_log

PAUSE_REVIEW = ContextVar("piper_pause_review", default=False)


class _PendingFeedback(RuntimeError):
    """All frames valid, but a fast ID has not advanced since the last read."""


CARRIED_WIDTH = ContextVar("piper_carried_width", default=None)


def check_carry_width(actual):
    width = CARRIED_WIDTH.get()
    if width is not None and not abs(actual[6]-width) <= .0006:
        raise RuntimeError("Possible slip. Gripper opening changed while carrying.")


FAST = frozenset((0x2A1, 0x2A5, 0x2A6, 0x2A7, 0x2A8))
DRIVERS = frozenset(range(0x261, 0x267))
MOTORS = frozenset(range(0x251, 0x257))
CONTROL = frozenset(range(0x150, 0x160))
# Linux x86-64 SocketCAN. Kernel timestamps prevent a stalled reader from
# assigning a fresh arrival time to packets that have been waiting in the queue.
TIMESTAMP = getattr(socket, "SO_TIMESTAMPNS", 35)
OVERFLOW = getattr(socket, "SO_RXQ_OVFL", 40)


def check_status(key, data):
    if key == 0x2A1:
        fault = firmware_fault(data[1], int.from_bytes(data[6:], "big"))
        if fault:
            raise RuntimeError(f"Right arm {fault}")
        if data[0] != 1 or data[2:4] != bytes([1, 0]):
            raise RuntimeError("Right arm requires healthy CAN MOVE_J mode.")
    if (key in DRIVERS and data[5] != 0x40) or (key == 0x2A8 and data[6] & 0x7f != 0x40):
        raise RuntimeError(f"Right driver or gripper fault at 0x{key:03X}")


class IdleJ4:
    """Evidence for one observed Piper signature, never a replacement angle."""

    def __init__(self):
        self.pending = self.motor = self.stable = self.started = None
        self.invalid = ""
        self.first_stamp = None
        self.first_motor_pending = False
        self.fast_samples = self.peak_speed = 0
        self.previous_pair = None
        self.zeros = 0
        self.settled = False

    def accept(self, key, data, stamp):
        if self.first_stamp is None:
            self.first_stamp = stamp
        if key == 0x254:
            speed, _, position = struct.unpack(">hhi", data)
            self.peak_speed = max(self.peak_speed, abs(speed))
            self.fast_samples = self.fast_samples + 1 if abs(speed) > 50 else 0
            if self.zeros:
                if self.motor is None:
                    if stamp - self.first_stamp > .015:
                        raise RuntimeError("Missing initial J4 motor feedback")
                elif not 0 < stamp - self.motor[0] <= .015:
                    raise RuntimeError("J4 motor feedback gap")
                if position not in (4, 5):
                    raise RuntimeError(f"J4 motor position changed to {position}")
                # A short pulse invalidates the dwell, never authorizes a move.
                if abs(speed) > 151:  # Largest isolated pulse in the passive capture.
                    raise RuntimeError(f"J4 speed outside observed idle range, raw {speed}")
                if self.fast_samples >= 4:
                    raise RuntimeError(f"Sustained J4 motor speed, raw {speed}")
                if position != 5 or abs(speed) >= 10:
                    if self.started is None:
                        self.started = stamp
                    self.settled = False
                    self.stable = None
            self.motor = stamp, position, abs(speed)
        elif key == 0x2A6:
            raw = struct.unpack_from(">i", data, 4)[0]
            if self.pending is not None:
                self.invalid = "missing paired status"
            if raw not in (0, 304):
                self.invalid = f"unexpected angle raw {raw}"
            if self.previous_pair is not None and not 0 < stamp - self.previous_pair <= .0075:
                self.invalid = "joint feedback gap"
            self.previous_pair = stamp
            self.pending = stamp, raw
            if raw == 0:
                self.zeros += 1
                self.settled = False
                self.stable = None
                if self.started is None:
                    self.started = stamp
                    if self.motor is None:
                        self.first_motor_pending = True
                        if stamp - self.first_stamp > .015:
                            raise RuntimeError("Missing initial J4 motor feedback")
                    elif not 0 <= stamp - self.motor[0] <= .015:
                        self.invalid = "stale motor feedback"
                    elif self.motor[1] not in (4, 5) or self.motor[2] > 151 or self.fast_samples >= 4:
                        self.invalid = f"motor position {self.motor[1]}, speed {self.motor[2]}"
        elif key == 0x2A1 and self.pending is not None:
            # The status preceding 2A6 describes the previous cycle.
            when, raw = self.pending
            self.pending = None
            if not 0 < stamp - when <= .006 or data[4] != int(raw == 0):
                self.invalid = f"angle {raw}, status {data[4]}, delay {(stamp-when)*1000:.2f} ms"
            if self.zeros:
                if self.invalid:
                    raise RuntimeError(f"Inconsistent idle J4 status: {self.invalid}")
                if self.motor is None:
                    if stamp - self.first_stamp <= .015:
                        return
                    raise RuntimeError("Missing initial J4 motor feedback")
                if not 0 <= stamp - self.motor[0] <= .015:
                    raise RuntimeError("Missing recent J4 motor feedback")
            if self.started is None:
                return
            _, pos, speed = self.motor
            if raw == 0 or pos != 5 or speed >= 10:
                self.stable = None
            elif self.stable is None:
                self.stable = stamp
            if stamp - self.started > 3.:
                raise RuntimeError("J4 did not settle within 3 s")
            if self.stable is not None and stamp - self.stable >= .2:
                self.settled = True
                self.started = None
        if self.zeros and self.invalid:
            raise RuntimeError(f"Inconsistent idle J4 feedback: {self.invalid}")


# Shared eligibility and evidence thresholds. The inference listener also
# requires a full pre-event dwell because it owns a continuous CAN history.
ZERO_POSE_RAD = .0003
ZERO_JAW_M = .0001
ZERO_MAX_RAD = .007
ZERO_RETURN_S = .025
ZERO_GAP_S = .015
ZERO_STILL_S = .2
ZERO_SPEED_MRAD_S = 10


def near_zero(value):
    return ZERO_POSE_RAD < abs(value) <= ZERO_MAX_RAD


def zero_axis(reference, sample):
    """Only a single exact zero with an otherwise unchanged pose is reviewable."""
    if abs(reference[6] - sample[6]) > ZERO_JAW_M:
        return None
    changed = [i for i in range(6) if abs(reference[i] - sample[i]) > ZERO_POSE_RAD]
    if len(changed) == 1:
        i = changed[0]
        if sample[i] == 0 and near_zero(reference[i]):
            return i
    return None


class IdleZero:
    """Read-only evidence for one brief run of zero packets near the encoder origin.

    Raw motor positions are compared to themselves, never converted to joint
    angles. This evidence can discard a reply, never validate a command.
    """

    def __init__(self, q, rad_factor, grip_factor, *, legacy_j4=False):
        self.q = q
        self.rad_factor = rad_factor
        self.grip_factor = grip_factor
        self.legacy_j4 = legacy_j4
        self.stamps = {}
        self.positions = {}
        self.moving = set()
        self.quiet_since = None
        self.axis = self.started = self.returned = None
        self.zero_frames = 0
        self.invalid = ""
        self.settled = False

    def accept(self, key, data, stamp):
        if key not in FAST and key not in MOTORS:
            return
        if self.started is not None and self.returned is None and stamp > self.started + ZERO_RETURN_S:
            raise RuntimeError(f"Idle J{self.axis+1} did not return within 25 ms")
        previous = self.stamps.get(key)
        self.stamps[key] = stamp
        if previous is not None and not 0 < stamp - previous <= ZERO_GAP_S:
            self.quiet_since = None
        if key in MOTORS:
            speed, _, position = struct.unpack(">hhi", data)
            if abs(speed) >= ZERO_SPEED_MRAD_S:
                self.moving.add(key)
            else:
                self.moving.discard(key)
            if self.positions.get(key) != position:
                self.quiet_since = None
            self.positions[key] = position
        elif key == 0x2A1:
            if data[4] != 0:
                self.moving.add(key)
            else:
                self.moving.discard(key)
        elif key == 0x2A8:
            if abs(struct.unpack_from(">i", data)[0] / self.grip_factor - self.q[6]) > ZERO_JAW_M:
                self.invalid = "gripper changed"
        else:
            for i, raw in enumerate(struct.unpack(">ii", data), 2 * (key - 0x2A5)):
                error = abs(raw / self.rad_factor - self.q[i])
                if error <= ZERO_POSE_RAD:
                    if self.axis == i and self.returned is None:
                        self.returned = stamp
                    continue
                if (raw != 0 or not near_zero(error)
                        or (i == 3 and self.legacy_j4)):
                    self.invalid = f"J{i+1} changed outside isolated zero"
                    continue
                self.zero_frames += 1
                if self.axis == i and self.returned is None:
                    continue
                if self.axis is not None:
                    raise RuntimeError(f"Repeated or multi-axis idle zero at J{i+1}")
                self.axis, self.started = i, stamp
                motion_log.record("idle_zero", joint=i+1, expected_rad=self.q[i], stamp=stamp)
                if self.quiet_since is None or stamp - self.quiet_since < ZERO_STILL_S:
                    self.invalid = "missing 200 ms of stationary motor and firmware feedback"

        # Require all eleven streams to stay current, even while the HTTP
        # response is pending. A later fault invalidates a completed dwell.
        complete = len(self.stamps) == len(FAST) + len(MOTORS)
        fresh = complete and stamp - min(self.stamps.values()) <= ZERO_GAP_S
        if not fresh or self.moving:
            self.quiet_since = None
        if self.axis is not None:
            if self.invalid or self.quiet_since is None:
                reason = self.invalid or "motor, firmware or feedback continuity changed"
                raise RuntimeError(f"Idle J{self.axis+1} zero unverified: {reason}")
            if self.returned is not None and min(self.stamps.values()) - self.returned >= ZERO_STILL_S:
                self.settled = True
        elif fresh and not self.moving and self.quiet_since is None:
            self.quiet_since = stamp


class ZeroReview:
    """Requalify a stationary pose after a suspect sample, inspecting every packet."""

    def __init__(self, reference, axis, stamp, rad_factor, grip_factor):
        self.reference = tuple(reference)
        self.axis = axis
        self.start = stamp
        self.rad_factor, self.grip_factor = rad_factor, grip_factor
        self.stamps, self.positions = {}, {}
        self.restored = self.since = None
        self.ready = False

    def accept(self, key, data, stamp):
        if key not in FAST and key not in MOTORS:
            return
        if (stamp < self.start or (key in self.stamps and not 0 < stamp-self.stamps[key] <= ZERO_GAP_S)
                or (self.restored is None and stamp > self.start + ZERO_RETURN_S)):
            raise RuntimeError("Missing fresh feedback or persistent zero during joint review")
        self.stamps[key] = stamp
        if key in MOTORS:
            speed, _, pos = struct.unpack(">hhi", data)
            if abs(speed) >= ZERO_SPEED_MRAD_S or self.positions.setdefault(key, pos) != pos:
                raise RuntimeError("Motor moved during joint zero review")
        elif key == 0x2A1:
            if data[4] != 0:
                raise RuntimeError("Firmware unsettled during joint zero review")
        elif key == 0x2A8:
            if abs(struct.unpack_from(">i", data)[0]/self.grip_factor-self.reference[6]) > ZERO_JAW_M:
                raise RuntimeError("Jaw changed during joint zero review")
        else:
            for i, raw in enumerate(struct.unpack(">ii", data), 2*(key-0x2A5)):
                if i == self.axis and raw == 0:
                    if self.restored is not None:
                        raise RuntimeError("Repeated joint zero during review")
                    continue
                if abs(raw/self.rad_factor-self.reference[i]) > ZERO_POSE_RAD:
                    raise RuntimeError(f"J{i+1} drift during joint zero review")
                if i == self.axis and self.restored is None:
                    self.restored = stamp
        if self.restored is not None and len(self.stamps) == len(FAST)+len(MOTORS):
            oldest = min(self.stamps.values())
            if stamp-oldest > ZERO_GAP_S:
                raise RuntimeError("Stale joint zero review evidence")
            if self.since is None:
                self.since = stamp
            self.ready = oldest-self.since >= ZERO_STILL_S


class MotionFeedback:
    def __init__(self, name):
        self.name = name
        self.j4 = None
        self.idle_zero = None
        self.zero_review = None
        self.review_limits = None
        self.monitor_motors = False
        self.motors = {}
        self.review_start = False
        self.motor_samples = {}
        self.frames = {}
        self.stamps = {}
        self.echoes = deque()
        self.previous = 0.
        self.command_time = None
        self.jaw_time = None

    @property
    def joint_time(self):
        """Use the oldest joint pair so a command cannot predate only part of the pose."""
        return min(self.stamps[k] for k in (0x2A5, 0x2A6, 0x2A7))

    def __enter__(self):
        self.bus = socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
        try:
            ids = FAST | DRIVERS | CONTROL
            if self.j4 is not None:
                ids = ids | {0x254}
            if self.monitor_motors or self.idle_zero is not None:
                ids = ids | MOTORS
            filters = b"".join(struct.pack("=II", k, 0xC00007FF) for k in ids)
            self.bus.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER, filters)
            self.bus.setsockopt(socket.SOL_SOCKET, TIMESTAMP, 1)
            self.bus.setsockopt(socket.SOL_SOCKET, OVERFLOW, 1)
            self.bus.bind((self.name,))
            self.bus.setblocking(False)
            return self
        except BaseException:
            self.bus.close()
            raise

    def __exit__(self, *args):
        self.bus.close()

    def expect(self, key, payload):
        # Only one matching local loopback per submitted frame. A second
        # identical command or an external frame still stops the sender.
        self.echoes.append((key, payload, time.time()))

    def accept(self, key, data, flags, stamp):
        if key in CONTROL:
            local = flags & socket.MSG_DONTROUTE
            if local and self.echoes:
                expected, payload, sent = self.echoes[0]
                if key == expected and data == payload and 0 <= stamp - sent <= .010:
                    self.echoes.popleft()
                    # The final pair completes the six-joint command. Its echo
                    # uses the same kernel clock as the three feedback frames.
                    if key == 0x157:
                        self.command_time = stamp
                    elif key == 0x159:
                        self.jaw_time = stamp
                    return
            source = "local host" if local else "bus RX"
            raise RuntimeError(f"Unexpected control frame 0x{key:03X} on {self.name} ({source})")
        if self.zero_review is not None:
            self.zero_review.accept(key, data, stamp)
        if self.review_limits is not None and 0x2A5 <= key <= 0x2A7:
            # A later good packet in the same socket drain must not hide a
            # second excursion. Reject duplicate timestamps as evidence too.
            if stamp <= self.stamps[key]:
                raise RuntimeError("Repeated joint packet during limit review")
            for i, raw in enumerate(struct.unpack(">ii", data), 2*(key-0x2A5)):
                low, high = self.review_limits[i]
                if not low <= raw / RAD_FACTOR <= high:
                    raise RuntimeError(f"J{i+1} outside driver limits during limit review")
        if self.idle_zero is not None:
            self.idle_zero.accept(key, data, stamp)
            if key in MOTORS and not (self.j4 is not None and key == 0x254):
                return
        if self.monitor_motors and key in MOTORS:
            self.motors[key] = stamp, struct.unpack_from(">h", data)[0] * .001
            if self.review_start:
                previous = self.motor_samples.get(key)
                if previous and not 0 < stamp - previous[0] <= .015:
                    raise RuntimeError(f"Motor feedback discontinuity on 0x{key:03X}")
                # Same signed current decoding as the SDK high-speed parser.
                self.motor_samples[key] = (stamp, *struct.unpack(">hhi", data))
            return
        check_status(key, data)
        if key in self.stamps and (stamp - self.stamps[key] > (.060 if key in DRIVERS else .015)
                                   or stamp < self.stamps[key]):
            raise RuntimeError(f"Feedback gap on 0x{key:03X}")
        if self.j4 is not None:
            self.j4.accept(key, data, stamp)
            if key == 0x254:
                return
        self.frames[key] = data
        self.stamps[key] = stamp

    def motor_speeds(self):
        """0x251..256 in rad/s. Missing data never counts as zero velocity."""
        now = time.time()
        if any(k not in self.motors or not 0 <= now - self.motors[k][0] <= .015 for k in MOTORS):
            return None
        return tuple(self.motors[k][1] for k in sorted(MOTORS))

    def startup_sample(self):
        """One complete, fresh six-motor snapshot. Never substitute zeros."""
        now = time.time()
        if any(k not in self.motor_samples or not 0 <= now - self.motor_samples[k][0] <= .015
               for k in MOTORS):
            return None
        return tuple(self.motor_samples[k] for k in sorted(MOTORS))

    def _drain(self):
        for _ in range(512):
            try:
                packet, ancillary, flags, _ = self.bus.recvmsg(16, 96)
            except BlockingIOError:
                return
            stamp = None
            for level, kind, value in ancillary:
                if level == socket.SOL_SOCKET and kind == TIMESTAMP:
                    sec, ns = struct.unpack("@ll", value)
                    stamp = sec + ns * 1e-9
                if level == socket.SOL_SOCKET and kind == OVERFLOW:
                    raise RuntimeError("CAN feedback queue overflow")
            key, size, data = struct.unpack("=IB3x8s", packet)
            if stamp is None or size != 8 or flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC):
                raise RuntimeError("Invalid timestamped CAN feedback")
            self.accept(key, data, flags, stamp)
        raise RuntimeError("CAN feedback backlog")

    def snapshot(self, now):
        for key in FAST | DRIVERS:
            if key not in self.stamps or not 0 <= now - self.stamps[key] <= (.060 if key in DRIVERS else .015):
                raise RuntimeError(f"Stale CAN feedback 0x{key:03X}")
        if self.echoes:
            raise RuntimeError(f"Missing CAN loopback 0x{self.echoes[0][0]:03X}")
        pending = [f"0x{k:03X}" for k in sorted(FAST) if self.stamps[k] <= self.previous]
        if pending:
            raise _PendingFeedback("Missing fresh joint or gripper feedback: " + ", ".join(pending))
        self.previous = max(self.stamps[k] for k in FAST)
        return self.frames

    def read(self):
        import select
        self.waited = False
        if not self.previous:
            deadline = time.monotonic() + .060
            while self.frames.keys() != FAST | DRIVERS:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not select.select([self.bus], [], [], remaining)[0]:
                    raise RuntimeError("Incomplete initial CAN feedback")
                self._drain()
        began = None
        reason = None
        try:
            while True:
                self._drain()
                now = time.time()
                if began is not None and time.monotonic() >= deadline:
                    raise RuntimeError(f"{reason} (wait expired)")
                try:
                    frames = self.snapshot(now)
                except _PendingFeedback as exc:
                    reason = str(exc)
                    if began is None:
                        began = time.monotonic()
                        deadline = began + .006
                        motion_log.record("can_wait", reason=reason, ages_ms=self._ages(now))
                    remaining = min(deadline - time.monotonic(),
                                    min(self.stamps[k] + (.060 if k in DRIVERS else .015)
                                        for k in FAST | DRIVERS) - time.time())
                    if remaining <= 0 or not select.select([self.bus], [], [], remaining)[0]:
                        raise RuntimeError(f"{reason} (wait expired)") from exc
                    continue
                self.waited = began is not None
                return frames
        except RuntimeError as exc:
            motion_log.record("can_error", reason=str(exc), ages_ms=self._ages(time.time()))
            raise
        finally:
            if began is not None:
                motion_log.record("can_wait_end", recovered=self.waited,
                                  elapsed_ms=1000 * (time.monotonic() - began),
                                  ages_ms=self._ages(time.time()))

    def _ages(self, now):
        return {f"0x{k:03X}": round(1000 * (now - self.stamps[k]), 3)
                if k in self.stamps else None for k in sorted(FAST | DRIVERS)}


def nearest_pose(samples, stamp, *, max_skew=.100):
    """Match host-monotonic camera reception to a bounded history of actual joints."""
    import math
    if not samples or not math.isfinite(stamp):
        raise RuntimeError("Missing synchronized wrist feedback")
    at, q = min(samples, key=lambda item: abs(item[0] - stamp))
    if not math.isfinite(at) or abs(at - stamp) > max_skew:
        raise RuntimeError(f"Wrist/state skew {abs(at-stamp)*1000:.1f} ms exceeds {max_skew*1000:.0f} ms")
    return q
