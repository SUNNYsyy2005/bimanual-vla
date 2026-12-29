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
