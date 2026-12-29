"""No CAN device required. Replay time-stamped status and local echoes."""
import socket
import struct

import pytest

from bimanual_vla.rua.piper_feedback import MotionFeedback, FAST, DRIVERS


def feed(rx, stamp, keys):
    for key in keys:
        data = bytearray(8)
        if key in DRIVERS:
            data[5] = 64
        if key == 0x2a8:
            data[6] = 64
        if key == 0x2a1:
            data[:4] = bytes([1, 0, 1, 0])
        rx.accept(key, bytes(data), 0, stamp)


def test_independent_clock_and_stale_status():
    rx = MotionFeedback("fake")
    for tick in range(201):
        stamp = 1 + tick * .005
        feed(rx, stamp, FAST)
        if tick % 10 == 0:
            feed(rx, stamp, DRIVERS)
        if tick % 2 == 0:
            assert len(rx.snapshot(stamp)) == 11
    for tick in range(1, 8):
        feed(rx, 2 + tick*.01, FAST)
    with pytest.raises(RuntimeError, match="Stale CAN feedback 0x26"):
        rx.snapshot(2.07)


def test_nonadvancing_feedback_and_transient_fault():
    rx = MotionFeedback("fake")
    feed(rx, 1., FAST | DRIVERS)
    rx.snapshot(1.)
    with pytest.raises(RuntimeError, match="Missing fresh"):
        rx.snapshot(1.01)
    with pytest.raises(RuntimeError, match="fault"):
        rx.accept(0x261, bytes(8), 0, 1.005)
    with pytest.raises(RuntimeError, match="gap"):
        feed(rx, 1.03, FAST)


@pytest.mark.parametrize("case", ["local", "external", "late", "missing", "wrong", "duplicate"])
def test_only_single_matching_loopback_allowed(monkeypatch, case):
    rx = MotionFeedback("fake")
    monkeypatch.setattr("bimanual_vla.rua.piper_feedback.time.time", lambda: 1.)
    feed(rx, 1., FAST | DRIVERS)
    payload = struct.pack(">ii", 1234, 5678)
    rx.expect(0x155, payload)
    if case == "missing":
        with pytest.raises(RuntimeError, match="Missing CAN loopback"):
            rx.snapshot(1.01)
    elif case == "local":
        rx.accept(0x155, payload, socket.MSG_DONTROUTE, 1.001)
        assert rx.snapshot(1.002)
    else:
        if case == "duplicate":
            rx.accept(0x155, payload, socket.MSG_DONTROUTE, 1.001)
        with pytest.raises(RuntimeError, match="Unexpected control"):
            rx.accept(0x155, bytes(8) if case == "wrong" else payload,
                      0 if case == "external" else socket.MSG_DONTROUTE,
                      1.02 if case == "late" else 1.002)


def test_joint_feedback_time_uses_oldest_pair_and_final_echo(monkeypatch):
    rx = MotionFeedback("fake")
    feed(rx, 1., FAST | DRIVERS)
    feed(rx, 1.005, [0x2a5, 0x2a6])
    assert rx.joint_time == 1.
    monkeypatch.setattr("bimanual_vla.rua.piper_feedback.time.time", lambda: 1.)
    for key in (0x155, 0x156, 0x157):
        rx.expect(key, bytes(8))
        rx.accept(key, bytes(8), socket.MSG_DONTROUTE, 1.001)
        assert rx.command_time == (1.001 if key == 0x157 else None)


def test_wrist_alignment_uses_nearest_actual_sample():
    from bimanual_vla.rua.piper_feedback import nearest_pose
    samples = [(1., 'old'), (1.05, 'matched'), (1.09, 'latest')]
    assert nearest_pose(samples, 1.048) == 'matched'
    with pytest.raises(RuntimeError, match='skew'):
        nearest_pose(samples, 1.2)
    with pytest.raises(RuntimeError):
        nearest_pose(samples, float('nan'))


def test_motor_telemetry_is_signed_separate_and_expires(monkeypatch):
    import struct
    import time
    rx = MotionFeedback("fake")
    rx.monitor_motors = True
    monkeypatch.setattr(time, "time", lambda: 1.0)
    for i in range(6):
        assert rx.motor_speeds() is None
        rx.accept(0x251+i, struct.pack(">hhi", i-3, 0, 0), 0, .99)
    assert rx.motor_speeds() == pytest.approx([-.003, -.002, -.001, 0., .001, .002])
    assert not rx.frames
    monkeypatch.setattr(time, "time", lambda: 1.006)
    assert rx.motor_speeds() is None


@pytest.mark.parametrize("case", [
    "balanced", "periodic", "reversal", "one_way", "biased", "peak", "rms",
    "drift", "jaw", "missing", "gap", "moving", "tail", "short",
])
def test_motor_window_requires_independent_stationary_evidence(case):
    import numpy as np
    from bimanual_vla.rua.piper_servo import EndpointDwell, MotorWindow

    dwell, window = EndpointDwell(), MotorWindow()
    rng = np.random.default_rng(42)
    v = np.zeros((141, 6))
    noise = rng.choice([-.06, .06], 110)
    v[1:111, 3] = noise
    v[1:111, 5] = -noise
    if case == "periodic":
        v[1:111, 5] = .05 * np.sin(np.arange(110) * np.pi / 4)
    if case == "reversal":
        v[1:111, 5] = np.repeat([.06, -.06], 55)
    if case == "one_way":
        v[::12, 1] = .04
    if case == "biased":
        v[1:111, 5] += .05
    if case == "peak":
        v[45, 2] = -.31
    if case == "rms":
        v[1:111, 3] *= 3
    if case == "tail":
        v[-15:, 3] = np.tile([.06, -.06, 0.], 5)
    if case == "short":
        v = v[:85]
    for i, speed in enumerate(v):
        t = .01 * i + (.05 if case == "gap" and i >= 80 else 0)
        q = np.zeros(7)
        if case == "drift":
            q[2] = i * .00001
        if case == "jaw" and i >= 70:
            q[6] = .0002
        if case == "missing" and i == 70:
            speed = None
        status = int(case == "moving" and i == 70)
        dwell.update(t, q, np.eye(4), status, speed)
        window.update(t, q, status, speed, dwell)
    reason = window.review(dwell.quiet_ms)
    if case == "balanced":
        assert not reason
    else:
        assert reason
