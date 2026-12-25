"""Integration tests against the optional official Fast-RUA proxy."""
import numpy as np
import pytest

pytest.importorskip("rua_harness")
from rua_harness.robot.proxy import RobotError
from rua_harness.robot.results import Move

from bimanual_vla.rua.preview import PiperPreview
from scripts.run_rua import demo, raise_tools


def test_feedback():
    host = demo()
    robot = host.robot
    assert robot.task.instruction.startswith("Raise")
    raise_tools(robot)
    assert robot.state().step == 7
    np.testing.assert_allclose(host.state20[[2, 12, 9, 19]], [.23, .23, 0, 1])
    assert robot.gripper("left", .5).width_m == pytest.approx(.035)
    robot.home("right")
    np.testing.assert_allclose(host.state20[[2, 12, 9, 19]], [.23, .2, .5, 1])
    robot.home()
    np.testing.assert_allclose(host.state20, demo().state20)


def test_frames_and_action():
    bases = np.stack([np.eye(4)] * 2)
    bases[0, :3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    tools = np.stack([np.eye(4)] * 2)
    tools[0, 0, 3] = .1
    host = PiperPreview(demo().state20, bases, tools)
    robot = host.robot
    np.testing.assert_allclose(robot.state().arms["left"].at, [-.25, .1, .2])
    move = robot.goto("left", [-.25, .1, .2], by=[0, .02, 0], yaw=90, grip=.3)
    assert isinstance(move, Move)
    np.testing.assert_allclose(move.at, [-.25, .12, .2])
    np.testing.assert_allclose(host.trace[0]["action14"],
                               [.12, -.1, 0, 0, 0, np.pi/2, .3] + [0]*6 + [1], atol=1e-6)
    robot.goto("left", by=[0, 0, .01])
    np.testing.assert_allclose(host.trace[1]["action14"][:7], [0, 0, .01, 0, 0, 0, .3], atol=1e-6)


def test_no_mutation():
    host = demo()
    robot = host.robot
    before = host.state20
    move = robot.goto("right", by=[0, 0, .1], grip=0, dry_run=True)
    assert not move.moved and "unknown" in str(move)
    for call in (lambda: robot.gripper("left", 1.1), lambda: robot.goto("both"),
                 lambda: robot.goto("right", by=[0, np.nan, 0]),
                 lambda: robot.goto("left", contact=True), lambda: robot.find(text="cup"),
                 lambda: host.dispatch("__init__", (), {}), lambda: robot.wait(-1)):
        with pytest.raises(RobotError):
            call()
    assert not host.trace
    np.testing.assert_array_equal(host.state20, before)
    robot.wait(200)
    with pytest.raises(RobotError):
        robot.gripper("right", 0)
    np.testing.assert_array_equal(host.state20, before)
    assert robot.state().step == 200


def test_snapshot():
    frames = np.stack([np.eye(4)] * 2)
    image = np.ones((3, 4, 3), dtype=np.uint8)
    host = PiperPreview(demo().state20, frames, frames, images={"head": image})
    host.robot.image()[:] = 0
    assert host.robot.image().all()
    frames[0, 0, 0] = -1
    with pytest.raises(ValueError):
        PiperPreview(demo().state20, frames, frames)
