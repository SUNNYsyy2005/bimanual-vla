"""No CAN device required. Replay time-stamped status and local echoes."""
import socket
import struct

import pytest

from tests.rua_fakes import idle_cycle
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
        if case == "moving":
            speed = [.04]*6
        dwell.update(t, q, np.eye(4), speed)
        window.update(t, q, speed, dwell)
    reason = window.review(dwell.quiet_ms)
    if case == "balanced":
        assert not reason
    else:
        assert reason


@pytest.mark.parametrize("case", ["recover", "timeout", "late", "fault", "stale", "echo"])
def test_feedback_wait_only_for_valid_pending_frames(monkeypatch, case):
    import select
    from types import SimpleNamespace
    from bimanual_vla.rua import piper_feedback as fb
    rx = MotionFeedback("fake")
    rx.bus = object()
    feed(rx, 1., FAST | DRIVERS)
    rx.snapshot(1.)
    feed(rx, 1.007, FAST - {0x2A8})
    now = 1.016 if case == "stale" else 1.008
    if case == "echo":
        rx.echoes.append((0x157, b""))
    waits = []
    events = []
    monkeypatch.setattr(fb.motion_log, "record", lambda stage, **kw: events.append((stage, kw)))
    monkeypatch.setattr(fb, "time", SimpleNamespace(time=lambda: now, monotonic=lambda: now))
    monkeypatch.setattr(rx, "_drain", lambda: None)

    def wait(read, write, error, timeout):
        nonlocal now
        waits.append(timeout)
        assert 0 < timeout <= .006001 and len(waits) <= 2
        if case == "timeout":
            now += timeout
            return [], [], []
        now += .0065 if case == "late" else .002
        if case == "fault":
            rx.accept(0x261, bytes(8), 0, now)
        feed(rx, now, {0x2A1 if len(waits) == 1 else 0x2A8})
        return read, [], []

    monkeypatch.setattr(select, "select", wait)
    if case == "recover":
        assert rx.read() is rx.frames and rx.waited
        assert len(waits) == 2 and waits[1] < waits[0]
        assert events[0][1]["ages_ms"]["0x2A8"] == 8
        assert events[-1][1]["recovered"]
        feed(rx, now + .001, FAST)
        now += .001
        rx.read()
        assert not rx.waited
    else:
        with pytest.raises(RuntimeError, match={"fault": "fault", "echo": "loopback",
                                               "stale": "Stale"}.get(case, "0x2A8")):
            rx.read()
        assert rx.previous == 1. and not rx.waited
        assert bool(waits) == (case not in ("stale", "echo"))
        assert any(stage == "can_error" for stage, _ in events)


def test_late_feedback_does_not_compress_next_tick():
    from bimanual_vla.rua.piper_servo import ServoClock
    from unittest.mock import Mock
    now = 1.
    clock = ServoClock(.01, lambda: now)
    stop = Mock()
    stop.wait.return_value = False
    now += .01
    clock.wait(stop)
    now += .005
    clock.after_feedback_wait()
    clock.wait(stop)
    stop.wait.assert_called_with(pytest.approx(.01))


def idle_receiver():
    from bimanual_vla.rua import right_arm as arm
    raw = [355, 355, -355, 355, 355, 355]
    q = [v / arm.RAD_FACTOR for v in raw] + [.0006]
    rx = MotionFeedback("fake")
    rx.idle_zero = arm.IdleZero(q, arm.RAD_FACTOR, arm.GRIPPER_FACTOR)
    return rx, raw


@pytest.mark.parametrize("axis", range(6))
@pytest.mark.parametrize("count", [1, 4])
def test_idle_zero_needs_full_dwell_before_replan(axis, count):
    rx, raw = idle_receiver()
    for k in range(100):
        sample = raw.copy()
        if 45 <= k < 45 + count:
            sample[axis] = 0
        idle_cycle(rx, k, sample)
        if k < 45 + count + 40:
            assert not rx.idle_zero.settled
    assert rx.idle_zero.settled and rx.idle_zero.axis == axis
    assert rx.idle_zero.zero_frames == count
    assert rx.frames.keys() == FAST


@pytest.mark.parametrize("fault", ["speed", "missing", "position", "jaw",
                                    "repeated", "multiple", "persistent", "drift", "early"])
def test_idle_zero_requires_independent_evidence(fault):
    rx, raw = idle_receiver()
    with pytest.raises(RuntimeError, match="Idle J|multi-axis"):
        for k in range(110):
            sample = raw.copy()
            if k == 45 or (fault == "early" and k == 3) or (fault == "persistent" and k > 45):
                sample[5] = 0
            if fault == "repeated" and k == 95:
                sample[5] = 0
            if fault == "multiple" and k == 45:
                sample[0] = 0
            if fault == "drift" and k == 46:
                sample[5] = 100
            idle_cycle(rx, k, sample, fault=fault if 46 <= k < 52 else "")


def test_idle_zero_returns_on_25_ms_boundary():
    rx, raw = idle_receiver()
    for k in range(570, 680):
        sample = raw.copy()
        if 623 <= k < 628:
            sample[5] = 0
        idle_cycle(rx, k, sample)
    assert rx.idle_zero.zero_frames == 5 and rx.idle_zero.settled


def test_return_motor_samples_are_fresh_signed_and_complete(monkeypatch):
    from bimanual_vla.rua import piper_feedback as feedback
    rx = MotionFeedback("fake")
    rx.monitor_motors = rx.review_start = True
    monkeypatch.setattr(feedback.time, "time", lambda: 1.01)
    for i in range(6):
        assert rx.startup_sample() is None
        rx.accept(0x251+i, struct.pack(">hhi", 0, -10-i, 200+i), 0, 1.)
    assert rx.startup_sample()[5] == (1., 0, -15, 205)
    monkeypatch.setattr(feedback.time, "time", lambda: 1.02)
    assert rx.startup_sample() is None
    with pytest.raises(RuntimeError, match="discontinuity"):
        rx.accept(0x251, bytes(8), 0, 1.02)


@pytest.mark.parametrize("axis", range(6))
def test_zero_review_near_boundary(axis):
    from bimanual_vla.rua import right_arm as arm
    rx = MotionFeedback("fake")
    rx.monitor_motors = True
    raw = [63, 63, -63, 63, 63, 63]
    q = [v / arm.RAD_FACTOR for v in raw] + [.0006]
    sample = q.copy()
    sample[axis] = 0.
    assert arm.zero_axis(q, sample) == axis
    rx.zero_review = arm.ZeroReview(q, axis, 1., arm.RAD_FACTOR, arm.GRIPPER_FACTOR)
    for k in range(48):
        frame = raw.copy()
        if k < 3:
            frame[axis] = 0
        idle_cycle(rx, k, frame)
        if k < 43:
            assert not rx.zero_review.ready
    assert rx.zero_review.ready
    assert sample[axis] == 0. and rx.zero_review.restored == pytest.approx(1.015)


@pytest.mark.parametrize("fault", ["speed", "position", "jaw", "missing",
                                   "repeated", "multiple", "persistent", "drift"])
def test_zero_review_rejects_bad_evidence(fault):
    from bimanual_vla.rua import right_arm as arm
    rx, raw = idle_receiver()
    rx.zero_review = arm.ZeroReview(rx.idle_zero.q, 5, 1., arm.RAD_FACTOR, arm.GRIPPER_FACTOR)
    rx.idle_zero = None
    rx.monitor_motors = True
    with pytest.raises(RuntimeError, match="review|Repeated joint"):
        for k in range(60):
            frame = raw.copy()
            if k < 2 or fault == "persistent" or (fault == "repeated" and k == 12):
                frame[5] = 0
            if fault == "multiple" and k == 1:
                frame[0] = 0
            if fault == "drift" and k == 3:
                frame[5] = 110
            idle_cycle(rx, k, frame, fault=fault if 8 <= k <= 14 else "")


def test_zero_review_never_masks_out_of_range(monkeypatch):
    from bimanual_vla.rua import right_arm as arm
    import numpy as np
    q = np.array([0., 0., 63/arm.RAD_FACTOR, 0., 0., 0., .0005])
    with pytest.raises(ValueError, match="J3"):
        arm._review_zero("fake", q, q*[1, 1, 0, 1, 1, 1, 1], "Test", lambda: None)
    assert arm.zero_axis(q*[1, 1, 0, 1, 1, 1, 1], q) is None


def test_idle_small_zero_requires_new_observation():
    from bimanual_vla.rua import right_arm as arm
    rx, raw = idle_receiver()
    raw[2] = -63
    rx.idle_zero.q[2] = -63/arm.RAD_FACTOR
    for k in range(100):
        frame = raw.copy()
        if k == 45:
            frame[2] = 0
        idle_cycle(rx, k, frame)
    assert rx.idle_zero.settled and rx.idle_zero.axis == 2


def test_review_returns_new_raw_sample_and_checks_tx(monkeypatch):
    from bimanual_vla.rua import right_arm as arm
    import numpy as np
    rx = MotionFeedback("fake")
    rx.monitor_motors = True
    rx.stamps[0x2A6] = 1.
    raw = [63, 63, -63, 63, 63, 63]
    reference = np.r_[np.array(raw)/arm.RAD_FACTOR, .0006]
    sample = reference.copy()
    sample[2] = 0.
    raw[2] = -64
    cycles = iter(range(1, 60))

    def read():
        cycle = next(cycles)
        idle_cycle(rx, cycle, raw)
        if cycle % 5 == 1:
            feed(rx, 1. + cycle*.005, DRIVERS)
        return rx.snapshot(1. + cycle*.005)

    rx.read = read
    monkeypatch.setattr(arm.time, "sleep", lambda _: None)
    counts = iter([20, 20])
    monkeypatch.setattr(arm, "tx_count", lambda _: next(counts))
    result = arm._review_zero("fake", reference, sample, "test", lambda: None, reader=rx)
    assert result[2] == pytest.approx(-64/arm.RAD_FACTOR)
    assert rx.zero_review is None and sample[2] == 0 and rx.joint_time > 1.2


@pytest.mark.parametrize("axis", range(6))
@pytest.mark.parametrize("side", [-1, 1])
def test_feedback_boundary_one_count_only(axis, side):
    import numpy as np
    from bimanual_vla.rua import right_arm as arm
    limits = np.tile([-1., 1.], (6, 1))
    limits[axis, int(side > 0)] = 0.
    actual, last, upcoming, goal = np.zeros((4, 7))
    actual[axis] = side / arm.RAD_FACTOR
    last[axis] = -side * 34 / arm.RAD_FACTOR
    upcoming[axis] = -side * 38 / arm.RAD_FACTOR
    goal[axis] = -side * 64 / arm.RAD_FACTOR
    review = arm.piper_limits.inward_feedback_axis
    assert review(actual, last, upcoming, goal, limits) == axis
    assert review(actual, last, last/2, goal, limits) is None
    assert review(actual, last, upcoming, last/2, limits) is None
    assert review(actual*2, last, upcoming, goal, limits) is None
    assert review(actual*63, last, upcoming, goal, limits) is None
    actual[(axis+1) % 6] = 1.00001
    assert review(actual, last, upcoming, goal, limits) is None


def test_limit_review_checks_every_packet_in_a_batch():
    from bimanual_vla.rua import right_arm as arm
    rx = MotionFeedback("fake")
    feed(rx, 1., FAST | DRIVERS)
    rx.review_limits = arm.NOMINAL_JOINT_LIMITS_RAD
    with pytest.raises(RuntimeError, match="J3 outside"):
        rx.accept(0x2A6, struct.pack(">ii", 1, 0), 0, 1.005)
    with pytest.raises(RuntimeError, match="Repeated"):
        rx.accept(0x2A6, bytes(8), 0, 1.)


@pytest.mark.parametrize("case", ["clean", "persistent", "second", "larger", "stop",
                                  "clock", "tracking", "repeat", "outward", "missing"])
def test_sender_millidegree_review(monkeypatch, case):
    from types import SimpleNamespace
    import time
    import numpy as np
    from tests.rua_fakes import mock_motion_feedback
    from bimanual_vla.rua import right_arm as arm
    # J3 values from motion-1798598446262084077, followed by synthetic samples.
    reader = mock_motion_feedback(monkeypatch)
    limits = arm.NOMINAL_JOINT_LIMITS_RAD
    start = np.array([-1.525505, 0., 0., -.00991347, .31758, .0167, .0005])
    def pose(raw):
        q = start.copy()
        q[2] = raw / arm.RAD_FACTOR
        return q
    samples = [0, 0, 1, 0, -1, 1]
    if case == "persistent":
        samples[3] = 1
    if case == "second":
        samples[4] = 1
    if case == "larger":
        samples[2] = 63
    sent, reads = [], []
    def feedback(name):
        reads.append(len(sent))
        if len(reads) == 4 and case == "missing":
            raise RuntimeError("missing CAN")
        if len(reads) == 4 and case == "clock":
            reader.joint_time += .03
        q = pose(samples[len(reads)-1])
        if len(reads) == 4 and case == "tracking":
            q[4] += .05
        return q
    def publish(driver, joints, opening, speed, guard, rx):
        sent.append(joints[2])
        rx.command_time = rx.joint_time + .001
        if len(sent) == 2 and case == "clean":
            raise RuntimeError("finished test")
    stop = SimpleNamespace(wait=lambda _: False)
    def check():
        if case == "stop" and len(reads) == 4:
            raise RuntimeError("operator stop")
    stop.check = check
    monkeypatch.setattr(arm, "feedback", feedback)
    monkeypatch.setattr(arm.piper_servo, "publish_right", publish)
    monkeypatch.setattr(arm.socket, "if_nametoindex", lambda _: 3)
    obs = arm.Observation(("fake", "fake", 3), time.monotonic(), tuple(start), 1)
    driver = SimpleNamespace(_vla_joint_limits=limits)
    commands = [(0, pose(j)) for j in [-34, -30 if case == "outward" else -38, -42]]
    token = arm.piper_limits.DRIVER_LIMITS.set(limits)
    try:
        with pytest.raises((RuntimeError, ValueError)):
            arm._send_segment(obs, np.array([start, pose(-64)]), driver, None, stop,
                              start, commands, SimpleNamespace(hz=100), collision_check=False)
    finally:
        arm.piper_limits.DRIVER_LIMITS.reset(token)
    assert sent == ([-34, -38] if case in ("clean", "repeat") else [-34])
    if case in ("clean", "repeat"):
        assert reads[:5] == [0, 0, 1, 1, 1]


def test_arrival_flag_cannot_block_idle_or_zero_review():
    from bimanual_vla.rua import right_arm as arm
    rx, raw = idle_receiver()
    review = MotionFeedback("fake")
    review.monitor_motors = True
    review.zero_review = arm.ZeroReview(rx.idle_zero.q, 5, 1., arm.RAD_FACTOR, arm.GRIPPER_FACTOR)
    for k in range(100):
        q = raw.copy()
        if k == 45:
            q[5] = 0
        idle_cycle(rx, k, q, fault="busy")
        idle_cycle(review, k, raw, fault="busy")
    assert rx.idle_zero.settled and review.zero_review.ready
