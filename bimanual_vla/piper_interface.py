"""Select the SDK protocol before opening an arm. No enable or motion commands."""
import logging
import re
import socket
import struct
import time

_FRAME = struct.Struct("=IB3x8s")
_VERSION = re.compile(rb"S-V[0-9]\.[0-9]-[0-9]")
_MIN_V3 = (1, 8, 8)


class _IncompleteReply(RuntimeError):
    def __init__(self, candidate):
        super().__init__("Incomplete Piper firmware reply")
        self.candidate = candidate


def parse_firmware_frames(frames):
    """Accept complete sequential or paired replies, never vote away a conflict."""
    raw = b"".join(frames)
    direct = _VERSION.findall(raw)
    markers = raw.count(b"S-V")
    candidates = set(direct)
    complete = len(direct) == markers
    if markers >= 2:
        # Two replies can alternate or arrive back-to-back. A sequential
        # reply may already account for every marker regardless of parity.
        streams = [_VERSION.findall(b"".join(frames[i::2])) for i in (0, 1)]
        candidates.update(*streams)
        if all(streams) and sum(map(len, streams)) == markers:
            complete = True
        # Each physical reply can independently advance by one or two
        # frames. A duplicated prefix must not reuse a single suffix.
        starts = [i for i, part in enumerate(frames) if re.search(rb"S-V[0-9]$", part)]
        if len(starts) == markers:
            used = set()
            for i in starts:
                for j in (i + 1, i + 2):
                    if j >= len(frames) or j in used:
                        continue
                    value = frames[i][-4:] + frames[j][:4]
                    if _VERSION.fullmatch(value):
                        candidates.add(value)
                        used.add(j)
                        break
            complete = len(used) == markers
    if len(candidates) > 1:
        raise RuntimeError("Conflicting Piper firmware versions")
    version = next(iter(candidates)).decode("ascii") if candidates else None
    if markers >= 2 and not complete:
        raise _IncompleteReply(version)
    return version


def probe_firmware(can_name):
    """Retry a partial reply once on a fresh socket, never merge frame batches."""
    try:
        return _query_firmware(can_name)
    except _IncompleteReply as exc:
        candidate = exc.candidate
    logging.warning("Incomplete Piper firmware reply on %s, retrying once", can_name)
    version = _query_firmware(can_name)
    if not version:
        raise RuntimeError("Incomplete Piper firmware reply after retry")
    if candidate and version != candidate:
        raise RuntimeError("Conflicting Piper firmware versions across queries")
    return version


def _query_firmware(can_name):
    with socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW) as bus:
        # CAN_ERR_FLAG in a Linux filter mask selects error frames.
        mask = socket.CAN_EFF_FLAG | socket.CAN_RTR_FLAG | socket.CAN_SFF_MASK
        bus.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER,
                       struct.pack("=II", 0x4AF, mask))
        bus.bind((can_name,))
        bus.settimeout(.5)
        bus.sendall(_FRAME.pack(0x4AF, 8, b"\x01"))
        deadline = time.monotonic() + .5
        frames = []
        while (remaining := deadline - time.monotonic()) > 0:
            bus.settimeout(remaining)
            try:
                packet, _, flags, _ = bus.recvmsg(_FRAME.size)
            except socket.timeout:
                break
            if flags & socket.MSG_DONTROUTE:
                raise RuntimeError("Concurrent Piper firmware query")
            _, length, payload = _FRAME.unpack(packet)
            if length != 8 or len(frames) >= 64:
                raise RuntimeError("Unexpected Piper firmware response")
            frames.append(payload)
        version = parse_firmware_frames(frames)
        if frames and version is None:
            raise _IncompleteReply(None)
        return version


def create_interface(can_name, *, passive=False):
    from piper_sdk import PiperSDKVersion

    if PiperSDKVersion.PIPER_SDK_CURRENT_VERSION.value != "0.7.0a1":
        raise RuntimeError("Install piper_sdk==0.7.0a1 for this checkout")
    from .piper_sdk_adapter import PiperV2, PiperV3

    firmware = None if passive else probe_firmware(can_name)
    version = tuple(map(int, re.findall(r"\d+", firmware))) if firmware else ()
    use_v3 = version >= _MIN_V3
    cls = PiperV3 if use_v3 else PiperV2
    arm = cls(can_name, judge_flag=False, can_auto_init=False)
    arm._vla_detected_firmware = firmware
    arm._vla_protocol = "V3" if use_v3 else "V2"
    logging.info("Piper %s %s firmware=%s passive=%s", can_name, arm._vla_protocol,
                 firmware or "unknown", passive)
    arm.CreateCanBus(can_name=can_name, bustype="socketcan",
                     expected_bitrate=1_000_000, judge_flag=False)
    return arm
