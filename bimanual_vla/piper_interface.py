"""Select the SDK protocol before opening an arm. No enable or motion commands."""
import logging
import re
import socket
import struct
import time

_FRAME = struct.Struct("=IB3x8s")
_VERSION = re.compile(rb"S-V[0-9]\.[0-9]-[0-9]")
_MIN_V3 = (1, 8, 8)


def parse_firmware_frames(frames):
    """Decode standard replies and two interleaved streams of 8-byte frames.

    The fixed-width version can be immediately followed by a date. Never
    concatenate across NUL padding or infer a version from one split stream.
    """
    def versions(parts):
        return set(_VERSION.findall(b"".join(parts)))

    direct = versions(frames)
    if len(direct) > 1:
        raise RuntimeError("Conflicting Piper firmware versions")
    if sum(part.count(b"S-V") for part in frames) >= 2:
        first, second = versions(frames[::2]), versions(frames[1::2])
        if first or second:
            if first != second or len(first | second | direct) != 1:
                raise RuntimeError("Inconsistent Piper firmware streams")
            return next(iter(first)).decode("ascii")
    return next(iter(direct)).decode("ascii") if direct else None


def probe_firmware(can_name):
    """One bounded 0x4AF query on a control connection only."""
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
        return parse_firmware_frames(frames)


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
