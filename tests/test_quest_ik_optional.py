"""Run in quest_collection after setup_quest_assets.py; no robot attached."""
import time

import numpy as np
import pytest

from bimanual_vla.collection.quest import DEFAULT_MODEL_DIR
from bimanual_vla.collection.quest.ik import IKRejected, QuestIK, portable_urdf

pytest.importorskip("pinocchio.casadi")
pytest.importorskip("casadi")


@pytest.fixture(scope="module")
def solver():
    if not (DEFAULT_MODEL_DIR / "meshes/link2.STL").exists():
        pytest.skip("download the pinned Quest model first")
    limits = np.deg2rad([[-150, 150], [0, 180], [-170, 0], [-100, 100], [-70, 70], [-170, 170]])
    return QuestIK(DEFAULT_MODEL_DIR, limits)


def test_real_official_solver_finite_bounded_and_warmstart_committed_only_on_accept(solver):
    q = np.array([0., .7, -1.1, 0., .4, 0.])
    solver.reset(q)
    pose = solver.fk(q)
    result = solver.solve(pose, .035)
    assert np.isfinite(result).all()
    assert not solver.collides(result, .035)
    assert np.all(result >= solver.limits[:, 0]) and np.all(result <= solver.limits[:, 1])
    np.testing.assert_array_equal(solver.seed, q)
    solver.accept(result)
    np.testing.assert_array_equal(solver.seed, result)
    # Task tracking and continuity are both represented in the objective.
    assert np.linalg.norm(solver.fk(result)[:3, 3] - pose[:3, 3]) < .03


@pytest.mark.parametrize("q", [
    [1.570657, .006370, -.112102, -.509182, .285449, .489094],
    [-1.297949, .044506, -.004974, .089413, .137462, .367601],
])
def test_measured_boundary_pose_does_not_pull_joints_toward_zero(solver, q):
    q = np.asarray(q)
    solver.reset(q)
    target = solver.fk(q)
    for _ in range(30):
        result = solver.solve(target, .036)
        assert np.max(np.abs(result - q)) < .01
        assert np.linalg.norm(solver.fk(result)[:3, 3] - target[:3, 3]) < .001
        solver.accept(result)


def test_real_solver_continuous_small_teleop_targets(solver):
    q = np.array([0., .7, -1.1, 0., .4, 0.])
    solver.reset(q)
    pose = solver.fk(q)
    previous = solver.solve(pose, .035)
    solver.accept(previous)
    durations = []
    for _ in range(30):
        pose[0, 3] += .0005
        started = time.monotonic()
        result = solver.solve(pose, .035)
        durations.append(time.monotonic() - started)
        assert np.max(np.abs(result - previous)) < .20
        assert not solver.collides(result, .035)
        solver.accept(result)
        previous = result
    print(f"Quest warm IK: median={np.median(durations)*1000:.2f}ms p95={np.percentile(durations,95)*1000:.2f}ms")


def test_model_mesh_paths_are_portable(solver):
    xml = portable_urdf(DEFAULT_MODEL_DIR, solver.limits)
    assert str(DEFAULT_MODEL_DIR / "meshes/link2.STL") in xml
    assert 'filename="/home/robot' not in xml


def test_model_limits_are_per_arm_and_preserve_cached_asset(solver):
    source = DEFAULT_MODEL_DIR / "urdf/piper_description.urdf"
    before = source.read_bytes()
    np.testing.assert_array_equal(solver.full.model.upperPositionLimit[:6], solver.limits[:, 1])
    np.testing.assert_allclose(np.rad2deg(solver.limits[5]), [-170, 170])
    other = solver.limits.copy()
    other[5] = np.deg2rad([-105, 110])
    model = solver.pin.buildModelFromXML(portable_urdf(DEFAULT_MODEL_DIR, other))
    np.testing.assert_array_equal(model.lowerPositionLimit[:6], other[:, 0])
    np.testing.assert_array_equal(model.upperPositionLimit[:6], other[:, 1])
    np.testing.assert_array_equal(model.upperPositionLimit[6:], solver.full.model.upperPositionLimit[6:])
    assert source.read_bytes() == before
    for invalid in (None, other[:5], np.zeros_like(other), other * np.nan, other * 10):
        with pytest.raises(ValueError, match="invalid driver limits"):
            portable_urdf(DEFAULT_MODEL_DIR, invalid)


def test_quest_flange_matches_both_arms_recorded_feedback(solver):
    import json
    import tarfile
    from pathlib import Path

    archive = Path(__file__).resolve().parents[1] / "analysis/real_robot_runs_20261210/eef_085731.tar.gz"
    if not archive.is_file():
        pytest.skip("archived dual-arm telemetry unavailable")
    with tarfile.open(archive) as recording:
        trajectory = next(m for m in recording if m.name.endswith("/trajectory.jsonl"))
        rows = [json.loads(line) for line in recording.extractfile(trajectory)]
    pin = solver.pin
    for side in (0, 1):
        q = np.array([r["qpos"][7*side:7*side+6] for r in rows])
        xyz = np.array([r["delivery_state"][10*side:10*side+3] for r in rows])
        quiet = np.max(np.abs(np.diff(q, axis=0)), axis=1) < .001
        indices = np.flatnonzero(quiet[:-1] & quiet[1:]) + 1
        assert len(indices) >= 70
        for model in (solver.model, solver.full.model):
            data = model.createData()
            joint = model.getJointId("joint6")
            errors = []
            for i in indices:
                pin.forwardKinematics(model, data, np.r_[q[i], np.zeros(model.nq - 6)])
                errors.append(np.linalg.norm(data.oMi[joint].translation - xyz[i]))
            assert np.percentile(errors, 95) < .0001
