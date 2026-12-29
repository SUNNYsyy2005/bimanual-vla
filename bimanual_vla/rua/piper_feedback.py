"""Segment-local SocketCAN receiver. Only the existing SDK writer transmits."""
from collections import deque
from contextvars import ContextVar
import socket
import struct
import time

CARRIED_WIDTH = ContextVar("piper_carried_width", default=None)


def check_carry_width(actual):
    width = CARRIED_WIDTH.get()
    if width is not None and not abs(actual[6]-width) <= .0006:
        raise RuntimeError("Possible slip. Gripper opening changed while carrying.")


FAST = frozenset((0x2A1, 0x2A5, 0x2A6, 0x2A7, 0x2A8))
DRIVERS = frozenset(range(0x261, 0x267))
CONTROL = frozenset(range(0x150, 0x160))
# Linux x86-64 SocketCAN. Kernel timestamps prevent a stalled reader from
# assigning a fresh arrival time to packets that have been waiting in the queue.
TIMESTAMP = getattr(socket, "SO_TIMESTAMPNS", 35)
OVERFLOW = getattr(socket, "SO_RXQ_OVFL", 40)


def check_status(key, data):
    if key == 0x2A1 and (data[:4] != bytes([1, 0, 1, 0]) or data[6:] != bytes(2)):
        raise RuntimeError("Right arm requires healthy CAN MOVE_J mode.")
    if (key in DRIVERS and data[5] != 0x40) or (key == 0x2A8 and data[6] & 0x7f != 0x40):
        raise RuntimeError(f"Right driver or gripper fault at 0x{key:03X}")


class MotionFeedback:
    def __init__(self, name):
        self.name = name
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
            filters = b"".join(struct.pack("=II", k, 0xC00007FF) for k in FAST | DRIVERS | CONTROL)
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
        check_status(key, data)
        if key in self.stamps and (stamp - self.stamps[key] > (.060 if key in DRIVERS else .015)
                                   or stamp < self.stamps[key]):
            raise RuntimeError(f"Feedback gap on 0x{key:03X}")
        self.frames[key] = data
        self.stamps[key] = stamp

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
        if any(self.stamps[k] <= self.previous for k in FAST):
            raise RuntimeError("Missing fresh joint or gripper feedback")
        self.previous = max(self.stamps[k] for k in FAST)
        return self.frames

    def read(self):
        import select
        if not self.previous:
            deadline = time.monotonic() + .060
            while self.frames.keys() != FAST | DRIVERS:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not select.select([self.bus], [], [], remaining)[0]:
                    raise RuntimeError("Incomplete initial CAN feedback")
                self._drain()
        self._drain()
        return self.snapshot(time.time())


def nearest_pose(samples, stamp, *, max_skew=.100):
    """Match host-monotonic camera reception to a bounded history of actual joints."""
    import math
    if not samples or not math.isfinite(stamp):
        raise RuntimeError("Missing synchronized wrist feedback")
    at, q = min(samples, key=lambda item: abs(item[0] - stamp))
    if not math.isfinite(at) or abs(at - stamp) > max_skew:
        raise RuntimeError(f"Wrist/state skew {abs(at-stamp)*1000:.1f} ms exceeds {max_skew*1000:.0f} ms")
    return q
