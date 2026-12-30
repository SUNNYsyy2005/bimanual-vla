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


@pytest.mark.parametrize("case", ["normal", "no depth", "stop", "miss", "busy", "wrong arm"])
def test_return_sequence(case, monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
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
        return home.arm.Observation(ID, 0, tuple(actual), 1)

    def execute(obs, route, live, guard, *, gentle, collision_check):
        assert guard is stop and gentle and collision_check == depth
        np.testing.assert_array_equal(route[0], obs.q)
        home.piper_path.check_segments(route)
        routes.append(route)
        if case == "stop":
            stop.set()
        if case != "miss":
            actual[:] = route[-1]
        return actual

    monkeypatch.setattr(home, "_observe", observe)
    monkeypatch.setattr(home.arm, "execute_route", execute)

    def run():
        return home.run(ID, TARGET, stream, ({}, 30), stop, Mock(), collision_check=depth)

    if case in ("stop", "miss", "busy", "wrong arm"):
        with pytest.raises((RuntimeError, ValueError)):
            run()
        assert len(routes) == (0 if case in ("busy", "wrong arm") else 1)
    else:
        assert "verified" in run()
        assert len(routes) == 2
        assert np.all(routes[0][:, 6] == .031)
        assert np.all(routes[1][:, :6] == TARGET[:6])
        np.testing.assert_allclose(actual, TARGET)


# First snapshot in motion-1798594172832573521, in millidegrees.
START = np.r_[np.array([-86924, -124, 293, -4266, 20212, 5466])/home.arm.RAD_FACTOR, .0005]
SAVED = np.r_[np.array([-87664, 75, -64, 0, 17882, 428])/home.arm.RAD_FACTOR, .001]


@pytest.mark.parametrize("case", ["ok", "still_outside", "outward", "stop"])
def test_saved_home_recovers_zero_before_interpolating(case, monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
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
        assert len(routes) == 3
        assert (routes[1][:, 1] >= 0).all() and (routes[1][:, 2] <= 0).all()
        np.testing.assert_allclose(q, SAVED)
    else:
        with pytest.raises((RuntimeError, ValueError)):
            home.run(*args, collision_check=False)
        assert len(routes) == 1
    assert not home.piper_path.ZERO_RECOVERY.get()
