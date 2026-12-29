"""Shared synthetic CAN frames for offline right-arm tests."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from bimanual_vla.rua import right_arm as arm


def mock_motion_feedback(monkeypatch):
    import struct
    from contextlib import nullcontext

    def frames():
        reader.joint_time += .01
        q = arm.feedback("canFake")
        data = {0x2A1: bytes([1, 0, 1, 0, 0, 0, 0, 0])}
        for k in range(6):
            data[0x261+k] = bytes([0]*5 + [64, 0, 0])
        for k in range(3):
            data[0x2A5+k] = struct.pack(">ii", *np.rint(q[2*k:2*k+2]*arm.RAD_FACTOR).astype(int))
        data[0x2A8] = struct.pack(">iHBB", round(q[6]*arm.GRIPPER_FACTOR), 0, 64, 0)
        return data

    def expect(key, payload):
        if key == 0x157:
            reader.command_time = reader.joint_time + .001

    reader = SimpleNamespace(read=frames, expect=Mock(side_effect=expect),
                             joint_time=1., command_time=None, motor_speeds=lambda: (0.,)*6)
    monkeypatch.setattr(arm, "MotionFeedback", lambda name: nullcontext(reader))
    return reader


def idle_cycle(rx, cycle, raw, *, fault=""):
    import struct
    stamp = 1. + cycle * .005
    for i in range(6):
        if fault == "missing" and i == 0:
            continue
        speed = 10 if fault == "speed" and i == 2 else 0
        pos = 30 + i + int(fault == "position" and i == 3)
        rx.accept(0x251+i, struct.pack(">hhi", speed, 0, pos), 0, stamp)
    rx.accept(0x2A1, bytes([1, 0, 1, 0, int(fault == "busy"), 0, 0, 0]), 0, stamp)
    for i in range(3):
        rx.accept(0x2A5+i, struct.pack(">ii", *raw[2*i:2*i+2]), 0, stamp)
    jaw = 800 if fault == "jaw" else 600
    rx.accept(0x2A8, struct.pack(">iHBB", jaw, 0, 64, 0), 0, stamp)
