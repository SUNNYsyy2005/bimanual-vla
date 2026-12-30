"""Offline saved home and controller interlock checks."""
import json
from unittest.mock import Mock

import numpy as np
import pytest

from bimanual_vla.rua import return_home as home

ID = ("serial:test", "can0", 3)
TARGET = np.array([-1., .1, -.1, 0., .31, 0., .001])


def test_saved_home_binding(tmp_path):
    file = tmp_path / "return_pose.json"
    saved = dict(safe_to_return=True, arm_mode="single", arm_side="right", can=ID[0], qpos=TARGET.tolist())
    file.write_text(json.dumps(saved))
    np.testing.assert_array_equal(home.saved_target(file, ID), TARGET)
    for changes in (dict(safe_to_return=False), dict(arm_side="left"), dict(can="serial:another"),
                    dict(qpos=[0.] * 6 + [.071]), dict(qpos=[float("nan")] * 7)):
        file.write_text(json.dumps({**saved, **changes}))
        with pytest.raises(ValueError):
            home.saved_target(file, ID)


@pytest.mark.parametrize("case", ["normal", "no depth", "stop", "miss", "busy", "wrong arm", "zero", "repeat zero"])
def test_return_sequence(case, monkeypatch, tmp_path):
    from contextlib import nullcontext
    monkeypatch.setattr(home, "monitor", lambda limits, guard: nullcontext(Mock()))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.setattr(home.EpisodeWriter, "_read_limits", lambda *args: home.arm.NOMINAL_JOINT_LIMITS_RAD.copy())
    monkeypatch.setattr(home.arm, "binding", lambda: ID)
    monkeypatch.setattr(home.arm, "competing_controller_processes", lambda: case == "busy")
    stream = Mock(spec=home.rgbd.Stream)
    stream.arm = "serial:wrong" if case == "wrong arm" else ID[0]
    stream.wrist = True
    depth = case != "no depth"
    stop = home.autonomy.RunGuard()
    actual = TARGET.copy()
    actual[0] += .17
    actual[6] = .031
    routes = []

    def observe(identity, live):
        assert identity == ID and live is (stream if depth else None)
        return home.arm.Observation(ID, len(routes), tuple(actual), 1)

    def execute(obs, route, live, guard, *, gentle, collision_check):
        assert guard is stop and gentle and collision_check == depth
        np.testing.assert_array_equal(route[0], obs.q)
        home.piper_path.check_segments(route)
        assert home.arm.MANUAL_HOME.get() == (None if route[0, 6] != route[-1, 6] else (ID, tuple(TARGET)))
        routes.append(route)
        if case == "repeat zero" or (case == "zero" and len(routes) == 1):
            raise home.arm.RestoredStart(actual, 1)
        if case == "stop":
            stop.set()
        if case != "miss":
            actual[:] = route[-1]
        return actual

    monkeypatch.setattr(home, "_observe", observe)
    monkeypatch.setattr(home.arm, "execute_route", execute)

    def run():
        return home.run(ID, TARGET, stream, ({}, 30), stop, Mock(), collision_check=depth)

    if case == "repeat zero":
        with pytest.raises(home.arm.RestoredStart):
            run()
        assert len(routes) == 2
    elif case in ("stop", "miss", "busy", "wrong arm"):
        with pytest.raises((RuntimeError, ValueError)):
            run()
        assert len(routes) == (0 if case in ("busy", "wrong arm") else 1)
    else:
        assert "verified" in run()
        if case == "zero":
            assert routes[0] is not routes[1]
            routes.pop(0)
        assert len(routes) == 2
        assert np.all(routes[0][:, 6] == .031)
        assert np.all(routes[1][:, :6] == TARGET[:6])
        np.testing.assert_allclose(actual, TARGET)
    assert home.arm.MANUAL_HOME.get() is None


# First snapshot in motion-1798594172832573521, in millidegrees.
START = np.r_[np.array([-86924, -124, 293, -4266, 20212, 5466])/home.arm.RAD_FACTOR, .0005]
SAVED = np.r_[np.array([-87664, 75, -64, 0, 17882, 428])/home.arm.RAD_FACTOR, .001]


@pytest.mark.parametrize("case", ["ok", "still_outside", "outward", "stop"])
def test_saved_home_recovers_zero_before_interpolating(case, monkeypatch, tmp_path):
    home.arm.planning.robot()  # Match the UI prewarm before starting the heartbeat.
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.setattr(home.EpisodeWriter, "_read_limits", lambda *args: home.arm.NOMINAL_JOINT_LIMITS_RAD.copy())
    monkeypatch.setattr(home.arm, "binding", lambda: ID)
    monkeypatch.setattr(home.arm, "competing_controller_processes", lambda: False)
    monkeypatch.setattr(home.arm, "confirm_arrival", Mock())
    stop = home.autonomy.RunGuard()
    q = START.copy()
    routes = []

    def observe(identity, live):
        return home.arm.Observation(ID, 0, tuple(q), 1)

    def execute(obs, route, live, guard, *, gentle, collision_check):
        routes.append(route)
        assert gentle and not collision_check
        home.piper_path.preview(route, guard.check)
        np.testing.assert_array_equal(route[0], obs.q)
        if len(routes) == 1:
            assert home.piper_path.ZERO_RECOVERY.get()
            assert np.array_equal(route[-1, 1:3], [0., 0.])
            np.testing.assert_allclose(route[-1, [0,3,4,5,6]], START[[0,3,4,5,6]])
            if case == "stop":
                guard.set()
            if case == "still_outside":
                return q.copy()
            if case == "outward":
                q[1] = -.0001
                return route[-1]
        else:
            assert not home.piper_path.ZERO_RECOVERY.get()
        q[:] = route[-1]
        return q.copy()

    monkeypatch.setattr(home, "_observe", observe)
    monkeypatch.setattr(home.arm, "execute_route", execute)
    args = (ID, SAVED, None, None, stop, Mock())
    if case == "ok":
        assert "verified" in home.run(*args, collision_check=False)
        assert len(routes) == 2
        assert (routes[1][:, 1] >= 0).all() and (routes[1][:, 2] <= 0).all()
        np.testing.assert_allclose(q[:6], SAVED[:6])
        assert q[6] == START[6]  # already within 500 micrometres
    else:
        with pytest.raises((RuntimeError, ValueError)):
            home.run(*args, collision_check=False)
        assert len(routes) == 1
    assert not home.piper_path.ZERO_RECOVERY.get()


@pytest.mark.parametrize("axis", range(6))
@pytest.mark.parametrize("side", [0, 1])
def test_recovery_both_limits_on_all_axes(monkeypatch, axis, side):
    from bimanual_vla.rua.piper_limits import check_inward, check_limits, check_reference
    limits = home.piper_path.joint_limits()
    sign = 2 * side - 1
    bound = limits[axis, side]
    q = np.r_[np.zeros(6), .001]
    q[1:3] = [.4, -.4]
    q[axis] = bound + sign * np.deg2rad(1.)
    check_limits(q, limits, measured=True)
    with pytest.raises(ValueError, match=f"J{axis+1}"):
        check_limits(q, limits)
    with pytest.raises(ValueError, match="above tracking limit"):
        home.piper_path.zero_route(q, lambda: None)
    q[axis] += sign * np.deg2rad(.001)
    with pytest.raises(ValueError, match=f"J{axis+1}"):
        home.piper_path.zero_route(q, lambda: None)
    q[axis] = bound + sign * np.deg2rad(.4)
    closer = q.copy()
    closer[axis] -= sign * .001
    check_inward(closer, q, "test", limits)
    with pytest.raises(ValueError, match=f"J{axis+1}"):
        check_inward(q, closer, "test", limits)
    with pytest.raises(ValueError):
        check_reference(q, limits, q, limits, "test")
    # Isolate rounding from table collisions at extreme synthetic poses.
    preview = Mock()
    monkeypatch.setattr(home.piper_path, "preview", preview)
    route = home.piper_path.zero_route(q, lambda: None)
    preview.assert_called_once()
    np.testing.assert_array_equal(route[0], q)
    check_limits(route[-1], limits)
    assert abs(route[-1, axis] - bound) < 1 / home.arm.RAD_FACTOR
    assert route[-1, 6] == q[6]
    with pytest.raises(ValueError, match=f"J{axis+1}"):
        check_inward(q, route[-1], "test", limits)


def test_recovery_uses_stricter_driver_boundary(monkeypatch):
    limits = home.piper_path.joint_limits()
    limits[4, 1] = .300005
    current = TARGET.copy()
    current[4] = .305
    monkeypatch.setattr(home.piper_path, "preview", Mock())
    target = home.piper_path.zero_route(current, lambda: None, driver=limits)[1]
    assert 0 <= limits[4, 1] - target[4] < 1 / home.arm.RAD_FACTOR


@pytest.mark.parametrize("case", ["wider", "narrower", "missing", "changed", "invalid"])
def test_driver_limits_pinned_before_planning_and_rechecked(monkeypatch, case):
    from bimanual_vla.rua import piper_limits, piper_servo
    arm = home.arm
    limits = arm.NOMINAL_JOINT_LIMITS_RAD.copy()
    limits[5] = np.deg2rad([-170, 170])
    if case == "narrower":
        limits[4, 1] = .30
    if case == "invalid":
        limits[1, 0] = np.nan
    driver = Mock()
    driver._vla_joint_limits = None if case == "missing" else limits
    driver.GetCanName.return_value = ID[1]
    driver._vla_firmware_version = "S-V1.9-1"
    monkeypatch.setattr(arm, "binding", lambda: ID)
    monkeypatch.setattr(arm, "competing_controller_processes", lambda: False)
    monkeypatch.setattr(arm, "connect_piper", lambda serial: driver)
    monkeypatch.setattr(piper_servo, "query_limits", Mock())
    monkeypatch.setattr(arm, "_follow_route", Mock(side_effect=AssertionError("unsafe send")))
    stop = Mock()
    writer = home.EpisodeWriter(ID)
    try:
        if case in ("invalid", "missing"):
            with pytest.raises(RuntimeError, match="invalid"):
                writer.prepare_limits(stop)
            return
        writer.prepare_limits(stop)
        np.testing.assert_array_equal(home.piper_path.joint_limits(), limits)
        if case == "changed":
            limits[5, 1] -= .1
            obs = arm.Observation(ID, 0., tuple(TARGET), 1)
            with pytest.raises(RuntimeError, match="changed since planning"):
                writer.run(obs, np.array([TARGET, TARGET]), None, stop, False, False)
        if case == "wider":
            q = np.array([-1.4, .6, -.9, .2, .5, np.deg2rad(140.), .001])
            assert not arm.outside_limits(q)
            arm.planning.check_route([q], None)
            q[5] = np.deg2rad(170.4)
            route = home.piper_path.zero_route(q, stop.check)
            assert 0 <= limits[5, 1]-route[-1, 5] < 1/arm.RAD_FACTOR
        if case == "narrower":
            assert arm.outside_limits(TARGET)
            with pytest.raises(ValueError, match="driver joint limits"):
                arm.planning.check_route([TARGET], None)
    finally:
        writer.close()
        assert piper_limits.DRIVER_LIMITS.get() is None
        driver.JointCtrl.assert_not_called()
        driver.GripperCtrl.assert_not_called()


@pytest.mark.parametrize("case", ["ready", "late", "pending", "missing", "owner", "fault", "moving", "saturated"])
def test_manual_recovery_start_review(monkeypatch, case):
    from types import SimpleNamespace
    from tests.rua_fakes import mock_motion_feedback
    arm = home.arm
    reader = mock_motion_feedback(monkeypatch)
    monkeypatch.setattr(arm, "binding", lambda: ID)
    monkeypatch.setattr(arm, "tx_count", lambda _: 1)
    monkeypatch.setattr(arm, "competing_controller_processes", lambda: case == "owner")
    monkeypatch.setattr(arm, "feedback", lambda _: START)
    monkeypatch.setattr(arm, "time", SimpleNamespace(monotonic=lambda: reader.joint_time))
    monkeypatch.setattr(arm, "execute_route", Mock(side_effect=AssertionError("sent motion")))
    original = reader.read

    def frames():
        data = original()
        if case == "pending" or (case == "late" and reader.joint_time < 2.2):
            data[0x2A1] = bytes([1, 0, 1, 0, 1, 0, 0, 0])
        if case == "fault":
            data[0x2A1] = bytes([1, 7, 1, 0, 0, 0, 0, 0])
        return data

    reader.read = frames
    def sample():
        if case == "missing":
            return None
        return tuple((reader.joint_time, 0, 32767 if case == "saturated" else -5-i, i)
                     for i in range(6))

    reader.startup_sample = sample
    if case == "moving":
        reader.motor_speeds = lambda: (.05,)*6
    obs = arm.Observation(ID, 1., START, 1)
    stop = SimpleNamespace(check=lambda: None, wait=lambda _: False)
    if case in ("ready", "late", "pending"):
        arm.confirm_arrival(obs, START, stop, recovery=True, manual=True)
        assert 1.30 <= reader.joint_time < 1.4
    else:
        error = {"missing": "missing or stale", "owner": "ownership",
                 "fault": "collision", "moving": "insufficient continuous", "saturated": "saturated"}
        with pytest.raises(RuntimeError, match=error[case]):
            arm.confirm_arrival(obs, START, stop, recovery=True, manual=True)
    arm.execute_route.assert_not_called()
    reader.expect.assert_not_called()


@pytest.mark.parametrize("stamp", [0., 98., 100., float("nan")])
def test_return_command_cache_only_vetoes(stamp):
    driver = Mock()
    driver.GetArmJointCtrl.return_value.time_stamp = stamp
    if stamp < 100:
        home._check_command_cache(driver, 100.)
    else:
        with pytest.raises(RuntimeError, match="control traffic|Invalid MOVE_J"):
            home._check_command_cache(driver, 100.)
    driver.JointCtrl.assert_not_called()


@pytest.mark.parametrize("case", ["ok", "load", "drift", "foreign", "stale", "changed"])
def test_manual_boundary_proof(monkeypatch, case):
    from tests.rua_fakes import mock_motion_feedback
    from types import SimpleNamespace
    arm = home.arm
    identity = ("serial:003C00365246570620323934" if case != "foreign" else "foreign", "can0", 3)
    reader = mock_motion_feedback(monkeypatch)
    monkeypatch.setattr(arm, "binding", lambda: identity)
    monkeypatch.setattr(arm, "tx_count", lambda _: 1)
    monkeypatch.setattr(arm, "competing_controller_processes", lambda: False)
    monkeypatch.setattr(arm, "feedback", lambda _: START)
    monkeypatch.setattr(arm, "time", SimpleNamespace(monotonic=lambda: reader.joint_time))
    original = reader.read

    def frames():
        data = original()
        data[0x2A1] = bytes([1, 0, 1, 0, 1, 0, 0, 0])
        return data

    reader.read = frames
    currents = [-184, 607, -1226, -112, -1490, -74]
    positions = [-1517, 1, -2, -75, 342, 94]
    def sample():
        if case == "drift" and reader.joint_time > 2.:
            positions[4] = 343
        if case == "load":
            currents[2] = -1800
        return tuple((reader.joint_time, 0, c, p) for c, p in zip(currents, positions))
    reader.startup_sample = sample
    stop = SimpleNamespace(check=lambda: None, wait=lambda _: False)
    obs = arm.Observation(identity, 1., START, 1)
    goal = home.piper_path.zero_route(START, stop.check)[1]
    if case in ("load", "drift", "foreign"):
        with pytest.raises(RuntimeError, match="load or posture"):
            arm.confirm_arrival(obs, START, stop, recovery=True, manual=True,
                                boundary=goal)
        return
    proof = arm.confirm_arrival(obs, START, stop, recovery=True, manual=True, boundary=goal)
    if case == "changed":
        currents[3] = 400
    if case == "stale":
        reader.joint_time += 3.
    if case == "ok":
        proof.consume(obs, START, reader, goal)
    with pytest.raises(RuntimeError, match="expired|consumed|changed"):
        proof.consume(obs, START, reader, goal)


@pytest.mark.parametrize("enabled", [0, 1])
def test_rua_sdk_loopback_required(monkeypatch, enabled):
    arm = home.arm
    driver = Mock()
    sender = driver.GetCanBus().send_bus.socket
    sender.getsockopt.return_value = enabled
    monkeypatch.setattr(arm, "_connect_piper", lambda _: driver)
    if enabled:
        assert arm.connect_piper(ID[0]) is driver
    else:
        with pytest.raises(RuntimeError, match="loopback"):
            arm.connect_piper(ID[0])
        driver.DisconnectPort.assert_called_once()
    sender.setsockopt.assert_called_once_with(arm.socket.SOL_CAN_RAW, arm.socket.CAN_RAW_LOOPBACK, 1)
    driver.JointCtrl.assert_not_called()


def test_monitored_return_bounds_each_segment_and_preserves_goal():
    q = START.copy()
    q[1:3] = 0
    route = home._joint_route(q, SAVED, monitored=True)
    assert np.max(abs(np.diff(route[:, :6], axis=0))) <= .010
    np.testing.assert_array_equal(route[-1, :6], SAVED[:6])
    np.testing.assert_array_equal(route[:, 6], q[6])


def test_return_depth_pair_gate_retains_startup_delay(monkeypatch):
    from types import SimpleNamespace
    from threading import Condition
    stream = object.__new__(home.rgbd.Stream)
    stream.cv = Condition()
    stream.arm = ID[0]
    stream.matrices = {"Overhead": np.eye(4)}
    stream.wrist = np.eye(4)
    monkeypatch.setattr(home.rgbd, "time", SimpleNamespace(monotonic=lambda: 10.))
    stream._pair = Mock(return_value={name: SimpleNamespace(color_rgb=np.zeros((2, 2, 3), np.uint8))
                                     for name in ("Overhead", "Right wrist")})
    stream.fresh()
    stream._pair.assert_called_with(10.075)
    stream.fresh(previous_pair=9.8)
    stream._pair.assert_called_with(10.)
    stream.fresh(previous_pair=9.98)
    stream._pair.assert_called_with(10.055)


def test_return_depth_worker_rechecks_frames_and_path():
    pytest.importorskip("pinocchio")
    from types import SimpleNamespace
    points = np.zeros((40, 40, 3), dtype=np.float32)
    points[..., 2] = .85
    views = SimpleNamespace(
        frames={k: SimpleNamespace(points_xyz_m=points) for k in home.rgbd.LABELS.values()},
        matrices={k: np.eye(4) for k in home.rgbd.LABELS.values()})
    with home.monitor(home.arm.NOMINAL_JOINT_LIMITS_RAD, Mock()) as check:
        check(views, TARGET, TARGET)
        points.fill(0)
        with pytest.raises(RuntimeError, match="insufficient depth"):
            check(views, TARGET, TARGET)
    points[..., 2] = .85
    with home.monitor(home.arm.NOMINAL_JOINT_LIMITS_RAD, Mock()) as check:
        with pytest.raises(RuntimeError, match="joint limits"):
            check(views, TARGET, TARGET + [5, 0, 0, 0, 0, 0, 0])


@pytest.mark.parametrize("status", [0, 1, 255])
@pytest.mark.parametrize("case", ["edge", "inside", "moving", "fault", "missing", "drift"])
def test_home_position_only_never_sends(monkeypatch, tmp_path, status, case):
    from types import SimpleNamespace
    from tests.rua_fakes import mock_motion_feedback
    arm = home.arm
    reader = mock_motion_feedback(monkeypatch)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.setattr(home.EpisodeWriter, "_read_limits", lambda *args: arm.NOMINAL_JOINT_LIMITS_RAD)
    monkeypatch.setattr(arm, "binding", lambda: ID)
    monkeypatch.setattr(arm, "competing_controller_processes", lambda: False)
    monkeypatch.setattr(arm, "tx_count", lambda _: 0)
    monkeypatch.setattr(arm, "time", SimpleNamespace(monotonic=lambda: reader.joint_time))
    monkeypatch.setattr(home, "time", SimpleNamespace(monotonic=lambda: reader.joint_time, time=lambda: 0.))
    monkeypatch.setattr(arm, "execute_route", Mock(side_effect=AssertionError("sent motion")))
    monkeypatch.setattr(arm, "recover_zero", Mock(side_effect=AssertionError("sent correction")))
    # Recorded start from motion-1798599429583260327 with synthetic feedback.
    q = np.r_[np.array([-87540, 8, 1 if case == "edge" else 0, 0, 17989, 575])/arm.RAD_FACTOR, .0005]
    target = SAVED.astype(np.float32).astype(float)
    original = reader.read

    def frames():
        if case == "drift":
            q[4] += .001
        data = original()
        data[0x2A1] = bytes([1, 7 if case == "fault" else 0, 1, 0, status, 0, 0, 0])
        return data

    reader.read = frames
    if case in ("moving", "missing"):
        reader.motor_speeds = lambda: (.02,)*6 if case == "moving" else None
    monkeypatch.setattr(arm, "feedback", lambda _: q.copy())
    stop = home.autonomy.RunGuard()
    monkeypatch.setattr(stop, "wait", lambda dt: False)

    def run():
        return home.run(ID, target, None, None, stop, Mock(), collision_check=False)

    if case in ("inside", "edge"):
        result = run()
        assert ("driver limit warning" if case == "edge" else "home verified") in result
        assert 1.21 <= reader.joint_time < 1.3
    else:
        with pytest.raises(RuntimeError, match="Stationary|collision|drift"):
            run()
    arm.execute_route.assert_not_called()
    arm.recover_zero.assert_not_called()
    reader.expect.assert_not_called()


@pytest.mark.parametrize("case", ["home", "autonomous", "other_arm", "other_target", "moving"])
def test_only_bound_manual_final_uses_saved_joints(monkeypatch, case):
    """Recorded endpoint of motion-1798600490493993468, synthetic motor feedback."""
    import time
    from types import SimpleNamespace
    from tests.rua_fakes import mock_motion_feedback

    arm = home.arm
    reader = mock_motion_feedback(monkeypatch)
    target = np.array([-1.5299904346466064, .0013089969288557768, -.001117010717280209,
                       0., .31209975481033325, .007470008917152882, .0010000000474974513])
    actual = np.r_[np.array([-87643, 22, -109, 0, 17847, 508])/arm.RAD_FACTOR, .0005]
    goal = np.r_[target[:6], actual[6]]
    start = goal.copy()
    start[0] += .004
    tcp_delta = home.piper_path.tcp(actual)[:3, 3] - home.piper_path.tcp(goal)[:3, 3]
    assert np.linalg.norm(tcp_delta)*1000 == pytest.approx(.764, abs=.001)
    assert arm.at_home(actual, target)
    driver = Mock()
    driver._vla_joint_limits = arm.NOMINAL_JOINT_LIMITS_RAD
    monkeypatch.setattr(arm, "feedback", lambda _: actual if driver.JointCtrl.called else start)
    monkeypatch.setattr(arm.socket, "if_nametoindex", lambda _: ID[2])
    if case == "moving":
        reader.motor_speeds = lambda: (.02,)*6
    obs = arm.Observation(ID, time.monotonic(), tuple(start), 1)
    stop = SimpleNamespace(check=lambda: None, wait=lambda _: False)
    binding = ("other", "can0", 3) if case == "other_arm" else ID
    if case == "other_target":
        target[0] += .001
    token = arm.MANUAL_HOME.set(None if case == "autonomous" else (binding, tuple(target)))
    try:
        def send():
            return arm._send_segment(obs, np.array([start, goal]), driver, None, stop,
                                     start, [(0, goal)], SimpleNamespace(hz=100), collision_check=False)
        if case == "home":
            np.testing.assert_allclose(send(), actual)
        elif case == "moving":
            with pytest.raises(RuntimeError, match="unsettled"):
                send()
        else:
            with pytest.raises(arm.SettledTCPMiss, match="0.50 mm"):
                send()
    finally:
        arm.MANUAL_HOME.reset(token)
    driver.JointCtrl.assert_called_once()
    driver.GripperCtrl.assert_not_called()


def test_motion_limit_diagnostic_keeps_rejection(monkeypatch):
    arm = home.arm
    log = Mock()
    monkeypatch.setattr(arm.motion_log, "record", log)
    start = np.deg2rad([-87.437, 0, -6.235, -4.212, 24.927, 5.091, 0])
    last = np.deg2rad([-87.438, 0, -6.216, -4.199, 24.906, 5.077, 0])
    actual = np.deg2rad([-87.437, -.102, -6.109, -4.212, 25.370, 5.091, 0])
    with pytest.raises(ValueError, match=r"J2 -0.1020.*Tick 6.*J5.*\+0.443.*-0.021"):
        arm._check_motion_limits(actual, arm.NOMINAL_JOINT_LIMITS_RAD, False, start, last, 6)
    assert log.call_args.args == ("motion_limit_stop",)
    assert log.call_args.kwargs["opposite_joints"] == [5]
