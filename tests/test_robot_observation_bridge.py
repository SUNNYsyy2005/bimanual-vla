from __future__ import annotations

import json
from dataclasses import replace
from threading import Event
from types import SimpleNamespace
import os
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from bimanual_vla.data.action_conventions import (
    DELIVERY_CHUNK_ORIGIN_ACTION_SEMANTICS,
    DELIVERY_MODEL_ACTION_SEMANTICS,
    DELIVERY_STEP_ACTION_SEMANTICS,
    JOINT_ACTION_SEMANTICS,
    LEGACY_GRIPPER_SEMANTICS,
    NEW_GRIPPER_SEMANTICS,
    matrix_to_rotation6d,
)
from bimanual_vla.data.contract import (
    CONTRACT_VERSION,
    GRIPPER_MAX_M,
    LEGACY_GRIPPER_OPENING_METRES_SEMANTICS,
)
from bimanual_vla.collection.camera import CameraCapture, CameraFrameSet
from bimanual_vla.deployment.client import (
    AsyncPolicyInference,
    DEFAULT_BLEND_STEPS,
    DEFAULT_INFERENCE_HZ,
    DEFAULT_MAX_GRIPPER_STEP,
    DEFAULT_MAX_ROTATION_STEP_RAD,
    DEFAULT_MAX_TRANSLATION_STEP_M,
    DEFAULT_MIN_ACTION_CHUNK_STEPS,
    DEFAULT_WORKSPACE_X_M,
    DEFAULT_WORKSPACE_Y_M,
    DEFAULT_WORKSPACE_Z_M,
    ExecutionBlocked,
    ExecutionController,
    IK_FEEDBACK_LIMIT_TOLERANCE_RAD,
    PiperContinuousIK,
    PiperFeedbackStaleError,
    RuntimeHardwareFault,
    GRIPPER_CLOSED_FRACTION,
    GRIPPER_OPENING_FRACTION,
    GRIPPER_OPENING_METRES,
    InferenceLaunch,
    InferenceWorkerResult,
    TimedTarget,
    ManualInferenceTrigger,
    MonitoringRecorder,
    PeriodicSchedule,
    PolicyProtocol,
    RAD_FACTOR,
    _require_fresh_feedback,
    aggregate_action_chunk,
    build_checked_joint_target,
    build_checked_target,
    build_client_transport_timing,
    build_observation,
    decode_action_queue,
    make_observation_snapshot,
    policy_observation_state,
    read_output_qpos,
    request_metadata_for_inference,
    resolve_action_chunk_steps,
    rotation_from_state,
    validate_policy_metadata,
)


class MonitoringRecorderTest(unittest.TestCase):
    def test_jsonl_session_preserves_finite_safe_events_and_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder = MonitoringRecorder(directory, SimpleNamespace(arm_mode="single"))
            recorder.record(
                "control_tick",
                qpos_m=np.array([1.0, np.nan], dtype=np.float64),
                nested={"vector": np.array([2, 3], dtype=np.int64)},
            )
            events_path = recorder.events_path
            manifest_path = recorder.manifest_path
            recorder.close(reason="test")

            self.assertTrue(events_path.exists())
            self.assertTrue(manifest_path.exists())
            rows = [json.loads(line) for line in events_path.read_text().splitlines()]
            self.assertEqual([row["event_type"] for row in rows], [
                "session_started", "control_tick", "session_finished"
            ])
            self.assertIsNone(rows[1]["qpos_m"][1])
            self.assertEqual(rows[1]["nested"]["vector"], [2, 3])
            self.assertEqual(json.loads(manifest_path.read_text())["format"], "bimanual-vla-monitoring-v1")


def delivery_state(
    xyz=(0.20, 0.20, 0.30),
    rotation: np.ndarray | None = None,
    opening_fraction: float = 0.5,
) -> np.ndarray:
    rotation = np.eye(3) if rotation is None else np.asarray(rotation, dtype=np.float64)
    return np.concatenate(
        (
            np.asarray(xyz, dtype=np.float64),
            matrix_to_rotation6d(rotation),
            [opening_fraction],
        )
    ).astype(np.float32)


def execution_args(**overrides):
    values = dict(
        arm_mode="single",
        arm_side="right",
        allow_execution=True,
        enable_timeout_s=0.1,
        max_action_age_s=2.0,
        max_feedback_age_s=0.5,
        max_translation_step_m=DEFAULT_MAX_TRANSLATION_STEP_M,
        max_rotation_step_rad=DEFAULT_MAX_ROTATION_STEP_RAD,
        max_gripper_step=DEFAULT_MAX_GRIPPER_STEP,
        gripper_range_tolerance=0.02,
        max_joint_step_rad=0.3,
        tracking_lag_threshold_rad=0.10,
        tracking_lag_confirm_cycles=3,
        max_joint_gripper_step=0.25,
        max_joint_gripper_step_m=None,
        workspace_x=DEFAULT_WORKSPACE_X_M,
        workspace_y=DEFAULT_WORKSPACE_Y_M,
        workspace_z=DEFAULT_WORKSPACE_Z_M,
        speed_pct=10,
        gripper_effort=1000,
        hz=DEFAULT_INFERENCE_HZ,
        control_hz=20.0,
        action_hz=None,
        action_chunk_steps=None,
        min_action_chunk_steps=DEFAULT_MIN_ACTION_CHUNK_STEPS,
        blend_steps=DEFAULT_BLEND_STEPS,
        latency_skip_compensation_steps=0,
        actuator_delay_s=0.0,
        gripper_lowpass_alpha=0.5,
        gripper_hysteresis=0.05,
        gripper_confirm_steps=2,
        ik_max_joint_step_rad=0.02,
        ik_search_joint_radius_rad=0.30,
        ik_joint_regularization_weight=1.0,
        ik_position_tolerance_m=0.0015,
        ik_rotation_tolerance_rad=0.02,
        ik_max_nfev=100,
        arm_settle_s=0.0,
        arm_hold_tolerance_rad=0.02,
        max_commands=None,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def execution_result(actions: np.ndarray) -> dict:
    return {"actions": np.asarray(actions, dtype=np.float64)}


def inference_launch(
    raw_state: np.ndarray,
    qpos: np.ndarray,
    *,
    generation: int = 1,
    latency_s: float = 0.0,
    captured_monotonic: float | None = None,
    executed_plan_command_count: int = 0,
) -> tuple[InferenceLaunch, float]:
    arrived_at = time.time()
    captured_at = arrived_at - latency_s
    if captured_monotonic is None:
        captured_monotonic = time.monotonic() - latency_s
    return (
        InferenceLaunch(
            generation=generation,
            captured_at=captured_at,
            captured_monotonic=captured_monotonic,
            launched_at=captured_at,
            launched_monotonic=captured_monotonic,
            raw_delivery_state=np.asarray(raw_state, dtype=np.float64).copy(),
            qpos_m=np.asarray(qpos, dtype=np.float64).copy(),
            image_timestamps={"cam_high": captured_at, "cam_wrist": captured_at},
            executed_plan_command_count=executed_plan_command_count,
        ),
        arrived_at,
    )


DELIVERY_METADATA = {
    "transport": "openpi_websocket_v1",
    "schema": "delivery",
    "state_dim": 10,
    "action_dim": 7,
    "arm_side": "right",
    "action_semantics": DELIVERY_CHUNK_ORIGIN_ACTION_SEMANTICS,
    "delivery_action_convention": "chunk_origin",
    "gripper_semantics": NEW_GRIPPER_SEMANTICS,
    "contract_version": CONTRACT_VERSION,
    "camera_keys": ["cam_high", "cam_wrist"],
    "action_hz": 20,
}

LEGACY_DELIVERY_METADATA = dict(
    DELIVERY_METADATA,
    action_semantics=DELIVERY_STEP_ACTION_SEMANTICS,
    delivery_action_convention="step",
    gripper_semantics=LEGACY_GRIPPER_SEMANTICS,
    contract_version=2,
)

JOINT_METADATA = {
    "transport": "openpi_websocket_v1",
    "schema": "joint",
    "state_dim": 7,
    "action_dim": 7,
    "arm_side": "right",
    "action_semantics": JOINT_ACTION_SEMANTICS,
    "gripper_semantics": NEW_GRIPPER_SEMANTICS,
    "contract_version": CONTRACT_VERSION,
    "camera_keys": ["cam_high", "cam_right_wrist"],
    "action_hz": 20,
}

LEGACY_JOINT_METADATA = dict(
    JOINT_METADATA,
    action_semantics="absolute_joint_position",
    gripper_semantics=LEGACY_GRIPPER_OPENING_METRES_SEMANTICS,
    contract_version=2,
)

BIMANUAL_JOINT_METADATA = dict(
    JOINT_METADATA,
    arm_mode="bimanual",
    state_dim=14,
    action_dim=14,
    arm_side="both",
    camera_keys=["cam_high", "cam_left_wrist", "cam_right_wrist"],
)

BIMANUAL_DELIVERY_METADATA = dict(
    DELIVERY_METADATA,
    arm_mode="bimanual",
    state_dim=20,
    action_dim=14,
    arm_side="both",
    camera_keys=["cam_high", "cam_left_wrist", "cam_right_wrist"],
)


class FakePiper:
    def __init__(
        self,
        *,
        arm_status=0,
        err_code=0,
        initial_ctrl_mode=1,
        mode_feed=1,
        ctrl_mode_ready_after_status_reads=0,
        status_timestamp=None,
        side=None,
        event_log=None,
    ):
        self.calls = []
        self.arm_status = arm_status
        self.err_code = err_code
        self.current_ctrl_mode = initial_ctrl_mode
        self.mode_feed = mode_feed
        self.ctrl_mode_ready_after_status_reads = ctrl_mode_ready_after_status_reads
        self.enable_requested = False
        self.status_timestamp = status_timestamp
        self.status_read_count = 0
        self.status_ctrl_modes = []
        self.joint_ctrl_modes = []
        self.side = side
        self.event_log = event_log

    def GetArmStatus(self):
        if self.enable_requested:
            self.status_read_count += 1
            if self.status_read_count > self.ctrl_mode_ready_after_status_reads:
                self.current_ctrl_mode = 1
        self.status_ctrl_modes.append(self.current_ctrl_mode)
        status = SimpleNamespace(
            ctrl_mode=self.current_ctrl_mode,
            arm_status=self.arm_status,
            mode_feed=self.mode_feed,
            motion_status=0,
            err_code=self.err_code,
        )
        message = SimpleNamespace(arm_status=status)
        if self.status_timestamp is not None:
            message.time_stamp = self.status_timestamp
            message.Hz = 100.0
        return message

    def EnablePiper(self):
        self.calls.append(("EnablePiper",))
        self.enable_requested = True
        return True

    def ModeCtrl(self, *args):
        self.calls.append(("ModeCtrl", *args))
        if self.event_log is not None:
            self.event_log.append((self.side, "ModeCtrl"))

    def JointCtrl(self, *args):
        self.calls.append(("JointCtrl", *args))
        self.joint_ctrl_modes.append(self.current_ctrl_mode)
        if self.event_log is not None:
            self.event_log.append((self.side, "JointCtrl"))

    def EndPoseCtrl(self, *args):
        self.calls.append(("EndPoseCtrl", *args))

    def MotionCtrl_2(self, *args):
        self.calls.append(("MotionCtrl_2", *args))

    def GripperCtrl(self, *args):
        self.calls.append(("GripperCtrl", *args))
        if self.event_log is not None:
            self.event_log.append((self.side, "GripperCtrl"))


class RecordingContinuousIK:
    def __init__(self):
        self.targets: list[tuple[np.ndarray, np.ndarray]] = []

    def solve(self, current_joints_rad, target_xyz_m, target_rpy_deg, **_kwargs):
        self.targets.append(
            (
                np.asarray(target_xyz_m, dtype=np.float64).copy(),
                np.asarray(target_rpy_deg, dtype=np.float64).copy(),
            )
        )
        return np.asarray(current_joints_rad, dtype=np.float64).copy()


class RejectFirstContinuousIK(RecordingContinuousIK):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def solve(self, current_joints_rad, target_xyz_m, target_rpy_deg, **kwargs):
        self.calls += 1
        if self.calls == 1:
            raise ExecutionBlocked("continuous IK synthetic target rejection")
        return super().solve(
            current_joints_rad, target_xyz_m, target_rpy_deg, **kwargs
        )


class LinearForwardKinematics:
    """Small deterministic FK used to test the bounded numerical IK itself."""

    def CalFK(self, joints):
        joints = np.asarray(joints, dtype=np.float64)
        pose = np.concatenate((joints[:3] * 1000.0, np.rad2deg(joints[3:6])))
        return [pose.copy() for _ in range(6)]


class FeedbackFreshnessTest(unittest.TestCase):
    def test_stale_piper_feedback_is_rejected(self):
        message = SimpleNamespace(time_stamp=time.time(), Hz=200.0)
        _require_fresh_feedback({"joint": message})
        message.time_stamp -= 1.0
        with self.assertRaises(PiperFeedbackStaleError):
            _require_fresh_feedback({"joint": message})

    def test_joint_qpos_feedback_does_not_read_eef_pose(self):
        timestamp = time.time()

        class JointOnlyPiper:
            def GetArmJointMsgs(self):
                return SimpleNamespace(
                    time_stamp=timestamp,
                    Hz=100.0,
                    joint_state=SimpleNamespace(
                        joint_1=0,
                        joint_2=RAD_FACTOR,
                        joint_3=-RAD_FACTOR,
                        joint_4=0,
                        joint_5=0,
                        joint_6=0,
                    ),
                )

            def GetArmGripperMsgs(self):
                return SimpleNamespace(
                    time_stamp=timestamp,
                    Hz=100.0,
                    gripper_state=SimpleNamespace(grippers_angle=35_000),
                )

            def GetArmEndPoseMsgs(self):
                raise AssertionError("joint policies must not request EEF feedback")

        qpos = read_output_qpos(JointOnlyPiper())
        np.testing.assert_allclose(qpos[:6], [0, 1, -1, 0, 0, 0])
        self.assertAlmostEqual(float(qpos[6]), 0.035)


class ContinuousIKTest(unittest.TestCase):
    def setUp(self):
        self.solver = PiperContinuousIK(fk=LinearForwardKinematics())
        self.joints = np.array([0.20, 0.40, -0.40, 0.10, -0.10, 0.05])

    def test_solves_nearby_pose_without_switching_joint_branch(self):
        xyz, rotation = self.solver.pose(self.joints)
        target_xyz = xyz + np.array([0.002, 0.003, -0.001])
        target_rotation = Rotation.from_rotvec([0.01, -0.005, 0.004]).as_matrix() @ rotation
        target_rpy = Rotation.from_matrix(target_rotation).as_euler("xyz", degrees=True)
        solved = self.solver.solve(
            self.joints,
            target_xyz,
            target_rpy,
            max_joint_step_rad=0.08,
            position_tolerance_m=0.0015,
            rotation_tolerance_rad=0.02,
            max_nfev=100,
        )
        solved_xyz, solved_rotation = self.solver.pose(solved)
        self.assertLessEqual(float(np.max(np.abs(solved - self.joints))), 0.080001)
        self.assertLessEqual(float(np.linalg.norm(solved_xyz - target_xyz)), 0.0015)
        self.assertLessEqual(
            float(np.linalg.norm(Rotation.from_matrix(target_rotation @ solved_rotation.T).as_rotvec())),
            0.02,
        )

    def test_rejects_pose_without_a_nearby_joint_solution(self):
        xyz, rotation = self.solver.pose(self.joints)
        target_rpy = Rotation.from_matrix(rotation).as_euler("xyz", degrees=True)
        with self.assertRaisesRegex(ExecutionBlocked, "could not reach a nearby solution"):
            self.solver.solve(
                self.joints,
                xyz + np.array([0.05, 0.0, 0.0]),
                target_rpy,
                max_joint_step_rad=0.01,
                position_tolerance_m=0.0005,
                rotation_tolerance_rad=0.005,
                max_nfev=50,
            )

    def test_soft_joint_preference_does_not_reject_a_reachable_pose(self):
        class SmallTranslationFK:
            def CalFK(self, q):
                return [[10 * q[0], 0., 0., 0., 0., 0.]]
        solver = PiperContinuousIK(fk=SmallTranslationFK())
        desired = self.joints.copy()
        desired[0] += .25
        xyz, rotation = solver.pose(desired)
        result = solver.solve_with_diagnostics(self.joints, xyz,
            Rotation.from_matrix(rotation).as_euler('xyz', degrees=True),
            max_joint_step_rad=.3, position_tolerance_m=.0015,
            rotation_tolerance_rad=.02, max_nfev=100)
        self.assertLessEqual(result.solution_position_error_m, .0015)
        self.assertLessEqual(float(np.max(abs(result.solution_joints_rad - self.joints))), .3)

    def test_retries_local_task_solve_when_regularized_wrist_solution_misses_tolerance(self):
        """A wrist-limit local minimum must not reject a reachable EEF target."""
        solver = PiperContinuousIK()
        current = np.array([1.9673001766, 1.6102057695, -1.8361561298,
                            0.4228758216, 1.2048182487, -1.0162004238])
        target_xyz = np.array([-0.2349500060, 0.2537649870, 0.4338020086])
        target_rpy = np.array([-158.2720005, 38.7960001, 6.92699994])
        result = solver.solve_with_diagnostics(
            current, target_xyz, target_rpy, max_joint_step_rad=.02,
            search_joint_radius_rad=.30, joint_regularization_weight=1.0,
            position_tolerance_m=.0015, rotation_tolerance_rad=.02, max_nfev=100,
        )
        self.assertLessEqual(result.solution_position_error_m, .0015)
        self.assertLessEqual(result.solution_rotation_error_rad, .02)

    def test_accepts_bounded_local_ik_miss_without_stopping(self):
        solver = PiperContinuousIK()
        current = np.array([2.00527859, 1.61161947, -1.83366036,
                            .42395791, 1.215168, -1.02628851])
        target_xyz = np.array([-0.269265, .244955, .412784])
        target_rpy = np.array([-161.36899948, 36.379999, 8.58599997])
        result = solver.solve_with_diagnostics(
            current, target_xyz, target_rpy, max_joint_step_rad=.30,
            search_joint_radius_rad=.30, joint_regularization_weight=1.0,
            position_tolerance_m=.0015, rotation_tolerance_rad=.02, max_nfev=100,
        )
        self.assertTrue(result.tolerance_relaxed)
        self.assertLessEqual(result.solution_position_error_m, .005)
        self.assertLessEqual(result.solution_rotation_error_rad, .08)

    def test_uses_effective_driver_limits_for_ik(self):
        solver = PiperContinuousIK()
        limits = np.array([
            [-2.6179, 2.6179], [0.0, 3.14], [-2.967, 0.0],
            [-1.745, 1.745], [-1.220, 1.10], [-2.0944, 2.0944],
        ])
        current = np.array([.2, 1., -1., .2, 1.0, .2])
        xyz, rotation = solver.pose(current)
        result = solver.solve_with_diagnostics(
            current, xyz, Rotation.from_matrix(rotation).as_euler('xyz', degrees=True),
            max_joint_step_rad=.08, search_joint_radius_rad=.30,
            position_tolerance_m=.0015, rotation_tolerance_rad=.02, max_nfev=100,
            joint_limits=limits,
        )
        self.assertTrue(np.all(result.solution_joints_rad <= limits[:, 1] + 1e-9))

    def test_rate_limits_a_reachable_future_pose_and_still_makes_progress(self):
        xyz, rotation = self.solver.pose(self.joints)
        target_xyz = xyz + np.array([0.05, 0.0, 0.0])
        target_rpy = Rotation.from_matrix(rotation).as_euler("xyz", degrees=True)
        solved = self.solver.solve(
            self.joints,
            target_xyz,
            target_rpy,
            max_joint_step_rad=0.01,
            search_joint_radius_rad=0.08,
            joint_regularization_weight=0.0,
            position_tolerance_m=0.0015,
            rotation_tolerance_rad=0.02,
            max_nfev=100,
        )
        solved_xyz, _ = self.solver.pose(solved)
        self.assertAlmostEqual(float(np.max(np.abs(solved - self.joints))), 0.01)
        self.assertLess(
            float(np.linalg.norm(solved_xyz - target_xyz)),
            float(np.linalg.norm(xyz - target_xyz)),
        )

    def test_feedback_tolerance_cannot_authorize_out_of_bounds_targets(self):
        joints = self.joints.copy()
        joints[1] = -0.0345
        joints[2] = 0.0491
        xyz, rotation = self.solver.pose(joints)
        target_rpy = Rotation.from_matrix(rotation).as_euler("xyz", degrees=True)
        # This linear FK requires the same illegal joints to hit this pose.
        # Accepting the feedback does not make that commanded pose legal.
        with self.assertRaisesRegex(ExecutionBlocked, 'could not reach'):
            self.solver.solve(joints, xyz, target_rpy, max_joint_step_rad=.08,
                position_tolerance_m=.0015, rotation_tolerance_rad=.02, max_nfev=100)

    def test_recorded_small_negative_j2_solves_inside_driver_bounds(self):
        from bimanual_vla.deployment.client import JOINT_LIMITS_RAD
        from bimanual_vla.deployment.ik_workers import solve_ik_request
        solver = PiperContinuousIK()
        q = np.array([1.6754462718963623, -.0009250244474969804, -.13842205703258514,
                      .007504915352910757, .33543482422828674, .024347342550754547])
        xyz, rot = solver.pose(q)
        kwargs = dict(max_joint_step_rad=.3, search_joint_radius_rad=.3,
            position_tolerance_m=.0015, rotation_tolerance_rad=.02, max_nfev=100,
            joint_limits=JOINT_LIMITS_RAD)
        result = solve_ik_request(solver, (q, xyz, Rotation.from_matrix(rot).as_euler('xyz', degrees=True)), kwargs)
        solved = result['solution_joints_rad']
        self.assertTrue(np.all(solved >= JOINT_LIMITS_RAD[:, 0]))
        self.assertTrue(np.all(solved <= JOINT_LIMITS_RAD[:, 1]))
        self.assertLess(abs(solved[1]), .002)

    def test_rejects_feedback_beyond_zero_offset_tolerance(self):
        joints = self.joints.copy()
        joints[2] = IK_FEEDBACK_LIMIT_TOLERANCE_RAD + 0.01
        xyz, rotation = self.solver.pose(joints)
        target_rpy = Rotation.from_matrix(rotation).as_euler("xyz", degrees=True)
        with self.assertRaisesRegex(ExecutionBlocked, "too far outside IK limits"):
            self.solver.solve(
                joints,
                xyz,
                target_rpy,
                max_joint_step_rad=0.08,
                position_tolerance_m=0.0015,
                rotation_tolerance_rad=0.02,
                max_nfev=100,
            )


class EnableHoldTest(unittest.TestCase):
    def test_default_firmware_speed_does_not_silently_throttle_visible_trajectory_limit(self):
        piper = FakePiper()
        piper._vla_joint_speeds = np.full(6, 3.0)
        args = execution_args(trajectory_max_speed_rad_s=0.6, servo_backend="ruckig")
        del args.speed_pct  # Exercise the inference default used without a CLI override.
        execution = ExecutionController(piper, args)
        self.assertAlmostEqual(execution._servo_config().max_velocity, 0.6)
        servo = execution.run_configuration()["servo"]
        self.assertEqual(servo["firmware_speed_pct"], 100)
        self.assertAlmostEqual(servo["requested_max_velocity_rad_s"], 0.6)
        self.assertAlmostEqual(servo["max_velocity"], 0.6)
        execution._enable_robot("right", piper, np.array([0., .2, -.2, 0., 0., 0., .01]))
        mode_calls = [call for call in piper.calls if call[0] == "ModeCtrl"]
        self.assertTrue(mode_calls)
        self.assertTrue(all(call[3] == 100 for call in mode_calls))

    def test_explicit_cli_firmware_speed_still_bounds_trajectory_reference(self):
        piper = FakePiper()
        piper._vla_joint_speeds = np.full(6, 3.0)
        execution = ExecutionController(piper, execution_args(
            trajectory_max_speed_rad_s=0.6, servo_backend="ruckig", speed_pct=10))
        self.assertAlmostEqual(execution._servo_config().max_velocity, 0.24)
        self.assertEqual(execution.run_configuration()["servo"]["firmware_speed_pct"], 10)

    def test_enable_holds_measured_zero_offset_without_clipping(self):
        piper = FakePiper()
        execution = ExecutionController(piper, execution_args())
        measured = np.array([1.0, -0.0345, 0.0491, 0.1, 0.2, -0.3, 0.035])
        execution._enable_robot("right", piper, measured)
        joint_call = next(call for call in piper.calls if call[0] == "JointCtrl")
        np.testing.assert_array_equal(
            np.asarray(joint_call[1:]),
            np.rint(measured[:6] * RAD_FACTOR).astype(np.int64),
        )
        np.testing.assert_allclose(execution.arm_hold_targets["right"], measured[:6])
        self.assertAlmostEqual(
            execution.arm_hold_gripper_targets["right"], measured[6]
        )

    def test_enable_waits_for_delayed_can_ctrl_and_retransmits_measured_hold(self):
        piper = FakePiper(
            initial_ctrl_mode=0,
            ctrl_mode_ready_after_status_reads=3,
        )
        execution = ExecutionController(
            piper, execution_args(enable_timeout_s=0.5)
        )
        measured = np.array([1.0, -0.0345, 0.0491, 0.1, 0.2, -0.3, 0.035])
        with patch("bimanual_vla.deployment.client.time.sleep", return_value=None):
            execution._enable_robot("right", piper, measured)

        joint_calls = [call for call in piper.calls if call[0] == "JointCtrl"]
        mode_calls = [call for call in piper.calls if call[0] == "ModeCtrl"]
        gripper_calls = [call for call in piper.calls if call[0] == "GripperCtrl"]
        expected = np.rint(measured[:6] * RAD_FACTOR).astype(np.int64)
        self.assertGreaterEqual(len(joint_calls), 4)
        self.assertGreaterEqual(len(mode_calls), 4)
        self.assertGreaterEqual(len(gripper_calls), 4)
        for call in joint_calls:
            np.testing.assert_array_equal(np.asarray(call[1:]), expected)
        self.assertIn(0, piper.status_ctrl_modes)
        self.assertEqual(piper.status_ctrl_modes[-1], 1)
        self.assertIn(0, piper.joint_ctrl_modes)
        self.assertEqual(piper.joint_ctrl_modes[-1], 1)
        self.assertEqual(execution.robot_enabled, {"right"})

    def test_enable_rejects_stale_arm_status_feedback(self):
        piper = FakePiper(status_timestamp=time.time() - 1.0)
        execution = ExecutionController(piper, execution_args(enable_timeout_s=0.03))
        measured = np.array([0.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.035])
        with patch("bimanual_vla.deployment.client.time.sleep", return_value=None):
            with self.assertRaisesRegex(ExecutionBlocked, "enable timed out"):
                execution._enable_robot("right", piper, measured)
        self.assertNotIn("right", execution.robot_enabled)

    def test_protocol_reconnect_preserves_active_enable_hold(self):
        piper = FakePiper()
        execution = ExecutionController(piper, execution_args())
        measured = np.array([0.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.035])
        execution._enable_robot("right", piper, measured)
        execution.waiting_fresh_after_enable = True
        execution.configure_protocol(validate_policy_metadata(JOINT_METADATA, "right"))
        self.assertIn("right", execution.arm_hold_targets)
        self.assertTrue(execution.waiting_fresh_after_enable)

    def test_enable_confirmation_requires_distinct_status_frames(self):
        piper = FakePiper(status_timestamp=time.time())
        execution = ExecutionController(
            piper, execution_args(enable_timeout_s=0.03)
        )
        measured = np.array([0.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.035])
        with patch("bimanual_vla.deployment.client.time.sleep", return_value=None):
            with self.assertRaisesRegex(ExecutionBlocked, "enable timed out"):
                execution._enable_robot("right", piper, measured)
        self.assertNotIn("right", execution.robot_enabled)

    def test_enable_waits_past_cached_native_limit_rejection(self):
        piper = FakePiper()
        execution = ExecutionController(piper, execution_args(enable_timeout_s=.1))
        measured = np.array([0., 0., -.2, 0., 0., 0., .035])
        def frame(stamp, mode, status=0):
            return dict(ctrl_mode=1, mode_feed=mode, arm_status=status, err_code=0,
                        feedback_fresh=True, feedback_timestamp=stamp)
        frames = [frame(99.997, 0, 4), frame(99.997, 0, 4),
                  frame(100.01, 1), frame(100.02, 1), frame(100.03, 1)]
        with patch('bimanual_vla.deployment.client.time.time', return_value=100.), \
             patch('bimanual_vla.deployment.client.time.sleep'), \
             patch('bimanual_vla.deployment.client.arm_status_dict', side_effect=frames):
            execution._enable_robot('right', piper, measured)
        self.assertIn('right', execution.robot_enabled)
        self.assertEqual(len([c for c in piper.calls if c[0] == 'JointCtrl']), 5)
        piper_calls = [c[0] for c in piper.calls]
        self.assertNotIn('EndPoseCtrl', piper_calls)
        self.assertNotIn('DisableArm', piper_calls)

    def test_enable_does_not_defer_new_limit_fault_or_other_old_faults(self):
        for stamp, mode, status, err in ((100.01, 0, 4, 0), (100.01, 1, 4, 0),
                                         (99.997, 1, 4, 0), (99.997, 0, 7, 0),
                                         (99.997, 0, 4, 1)):
            with self.subTest(stamp=stamp, mode=mode, status=status, err=err):
                piper = FakePiper()
                execution = ExecutionController(piper, execution_args(enable_timeout_s=.1))
                frame = dict(ctrl_mode=1, mode_feed=mode, arm_status=status, err_code=err,
                             feedback_fresh=True, feedback_timestamp=stamp)
                with patch('bimanual_vla.deployment.client.time.time', return_value=100.), \
                     patch('bimanual_vla.deployment.client.arm_status_dict', return_value=frame):
                    with self.assertRaisesRegex(ExecutionBlocked, 'became unhealthy'):
                        execution._enable_robot('right', piper, np.array([0., 0., -.2, 0., 0., 0., .035]))
                self.assertNotIn('right', execution.robot_enabled)
                self.assertEqual(len([c for c in piper.calls if c[0] == 'JointCtrl']), 1)

    def test_cached_native_limit_rejection_cannot_confirm_or_wait_forever(self):
        piper = FakePiper()
        execution = ExecutionController(piper, execution_args(enable_timeout_s=.01))
        frame = dict(ctrl_mode=1, mode_feed=0, arm_status=4, err_code=0,
                     feedback_fresh=True, feedback_timestamp=99.997)
        with patch('bimanual_vla.deployment.client.time.time', return_value=100.), \
             patch('bimanual_vla.deployment.client.time.sleep'), \
             patch('bimanual_vla.deployment.client.arm_status_dict', return_value=frame):
            with self.assertRaisesRegex(ExecutionBlocked, 'enable timed out'):
                execution._enable_robot('right', piper, np.array([0., 0., -.2, 0., 0., 0., .035]))
        self.assertNotIn('right', execution.robot_enabled)

    def test_enable_waits_for_all_six_driver_enable_bits(self):
        class DriverFeedbackPiper(FakePiper):
            def __init__(self):
                super().__init__()
                self.driver_reads = 0

            def GetArmLowSpdInfoMsgs(self):
                self.driver_reads += 1
                enabled = self.driver_reads >= 3
                motors = {}
                for index in range(1, 7):
                    foc = SimpleNamespace(
                        driver_enable_status=enabled,
                        voltage_too_low=False,
                        motor_overheating=False,
                        driver_overcurrent=False,
                        driver_overheating=False,
                        collision_status=False,
                        driver_error_status=False,
                        stall_status=False,
                    )
                    motors[f"motor_{index}"] = SimpleNamespace(
                        can_id=0x260 + index, foc_status=foc
                    )
                return SimpleNamespace(
                    time_stamp=time.time(), Hz=100.0, **motors
                )

        piper = DriverFeedbackPiper()
        execution = ExecutionController(
            piper, execution_args(enable_timeout_s=0.5)
        )
        measured = np.array([0.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.035])
        with patch("bimanual_vla.deployment.client.time.sleep", return_value=None):
            execution._enable_robot("right", piper, measured)
        self.assertGreaterEqual(piper.driver_reads, 4)
        self.assertTrue(
            execution.robot_driver_enable_status["right"]["ready"]
        )
        self.assertIn("right", execution.robot_enabled)


class MetadataCompatibilityTest(unittest.TestCase):
    def test_explicitly_unready_policy_is_rejected_before_contract_admission(self):
        metadata = dict(
            BIMANUAL_DELIVERY_METADATA,
            deployment_ready=False,
            deployment_reason="EEF-to-joint bridge has not been validated",
        )
        with self.assertRaisesRegex(RuntimeError, "deployment_ready=false.*EEF-to-joint bridge"):
            validate_policy_metadata(metadata, "both", "bimanual")

    def test_output_mode_locks_server_schema_without_reinterpreting_actions(self):
        self.assertEqual(
            validate_policy_metadata(JOINT_METADATA, "right", output_mode="auto").schema,
            "joint",
        )
        self.assertEqual(
            validate_policy_metadata(JOINT_METADATA, "right", output_mode="joint").schema,
            "joint",
        )
        with self.assertRaisesRegex(RuntimeError, "--output-mode='joint'"):
            validate_policy_metadata(
                DELIVERY_METADATA,
                "right",
                output_mode="joint",
            )
        with self.assertRaisesRegex(ValueError, "output_mode must be one of"):
            validate_policy_metadata(JOINT_METADATA, "right", output_mode="cartesian")

    def test_v3_delivery_accepts_side_specific_wrist_key(self):
        metadata = dict(
            DELIVERY_METADATA,
            camera_keys=["cam_high", "cam_right_wrist"],
        )
        protocol = validate_policy_metadata(metadata, "right")
        self.assertEqual(protocol.camera_keys, ("cam_high", "cam_right_wrist"))

        wrong_side = dict(metadata, camera_keys=["cam_high", "cam_left_wrist"])
        with self.assertRaisesRegex(RuntimeError, "camera_keys"):
            validate_policy_metadata(wrong_side, "right")

    def test_explicit_delivery_metadata_selects_old_and_new_conventions(self):
        new = validate_policy_metadata(DELIVERY_METADATA, "right")
        old = validate_policy_metadata(LEGACY_DELIVERY_METADATA, "right")
        self.assertEqual(new.action_semantics, DELIVERY_CHUNK_ORIGIN_ACTION_SEMANTICS)
        self.assertEqual(new.gripper_semantics, GRIPPER_OPENING_FRACTION)
        self.assertEqual(old.action_semantics, DELIVERY_STEP_ACTION_SEMANTICS)
        self.assertEqual(old.gripper_semantics, GRIPPER_CLOSED_FRACTION)

    def test_delivery_metadata_rejects_mixed_semantics(self):
        bad = dict(
            DELIVERY_METADATA,
            action_semantics=DELIVERY_MODEL_ACTION_SEMANTICS,
            gripper_semantics=LEGACY_GRIPPER_SEMANTICS,
        )
        with self.assertRaisesRegex(RuntimeError, "conflicts"):
            validate_policy_metadata(bad, "right")

    def test_legacy_checkpoint_may_advertise_preconverted_chunk_with_closed_fraction(self):
        metadata = dict(
            LEGACY_DELIVERY_METADATA,
            action_semantics=DELIVERY_CHUNK_ORIGIN_ACTION_SEMANTICS,
            delivery_action_convention="chunk_origin",
        )
        protocol = validate_policy_metadata(metadata, "right")
        self.assertEqual(protocol.action_semantics, DELIVERY_CHUNK_ORIGIN_ACTION_SEMANTICS)
        self.assertEqual(protocol.gripper_semantics, GRIPPER_CLOSED_FRACTION)

    def test_joint_metadata_distinguishes_fraction_and_legacy_metres(self):
        new = validate_policy_metadata(JOINT_METADATA, "right")
        old = validate_policy_metadata(LEGACY_JOINT_METADATA, "right")
        self.assertEqual(new.gripper_semantics, GRIPPER_OPENING_FRACTION)
        self.assertEqual(old.gripper_semantics, GRIPPER_OPENING_METRES)

    def test_legacy_joint_can_have_metre_state_but_fraction_wire(self):
        metadata = dict(
            LEGACY_JOINT_METADATA,
            gripper_semantics=NEW_GRIPPER_SEMANTICS,
            wire_gripper_semantics=NEW_GRIPPER_SEMANTICS,
            state_gripper_semantics=LEGACY_GRIPPER_OPENING_METRES_SEMANTICS,
        )
        protocol = validate_policy_metadata(metadata, "right")
        self.assertEqual(protocol.gripper_semantics, GRIPPER_OPENING_FRACTION)
        self.assertEqual(protocol.state_gripper_semantics, GRIPPER_OPENING_METRES)
        qpos = np.array([0, 1, -1, 0, 0, 0, 0.035], dtype=np.float32)
        state = policy_observation_state(delivery_state(), qpos, protocol)
        self.assertAlmostEqual(state[6], 0.035)

    def test_legacy_joint_missing_metadata_uses_names_or_fails_closed(self):
        inferred = dict(LEGACY_JOINT_METADATA)
        inferred.pop("gripper_semantics")
        inferred.pop("contract_version")
        inferred["action_names"] = [f"joint_{i}_rad" for i in range(1, 7)] + [
            "gripper_opening_m"
        ]
        self.assertEqual(
            validate_policy_metadata(inferred, "right").gripper_semantics,
            GRIPPER_OPENING_METRES,
        )

        ambiguous = dict(inferred)
        ambiguous.pop("action_names")
        with self.assertRaisesRegex(RuntimeError, "refusing to guess"):
            validate_policy_metadata(ambiguous, "right")

    def test_wire_action_fields_override_raw_delivery_dimension(self):
        metadata = dict(
            DELIVERY_METADATA,
            action_dim=10,
            model_action_dim=7,
            model_action_semantics=DELIVERY_METADATA["action_semantics"],
        )
        self.assertEqual(validate_policy_metadata(metadata, "right").action_dim, 7)


class ActionQueueDecodeTest(unittest.TestCase):
    def test_finite_gripper_overshoot_saturates_without_dropping_chunk(self):
        protocol = validate_policy_metadata(DELIVERY_METADATA, "right")
        actions = np.zeros((4, 7), dtype=np.float64)
        actions[:, 6] = [-0.02792, 1.05, -100, 100]
        original = actions.copy()
        _, decoded = decode_action_queue(actions, protocol,
            delivery_state(opening_fraction=.5), np.array([0, 1, -1, 0, 0, 0, .035]))
        self.assertEqual(len(decoded), 4)
        np.testing.assert_allclose([x.absolute_target[-1] for x in decoded], [0, 1, 0, 1])
        np.testing.assert_array_equal(actions, original)
        for value in (np.nan, np.inf, -np.inf):
            actions[0, 6] = value
            with self.assertRaises(ExecutionBlocked):
                decode_action_queue(actions, protocol, delivery_state(), np.zeros(7))

    def test_resolves_five_20hz_actions_per_4hz_compatibility_interval(self):
        self.assertEqual(resolve_action_chunk_steps(action_hz=20, command_hz=4), 5)
        self.assertEqual(resolve_action_chunk_steps(action_hz=20, command_hz=10), 2)
        self.assertEqual(resolve_action_chunk_steps(action_hz=20, command_hz=30), 1)
        self.assertEqual(
            resolve_action_chunk_steps(action_hz=20, command_hz=4, override=3), 3
        )

    def test_v3_chunk_rows_decode_independently_from_one_anchor(self):
        anchor_rotation = Rotation.from_euler("z", 0.4).as_matrix()
        raw_state = delivery_state(rotation=anchor_rotation, opening_fraction=0.4)
        qpos = np.array([0, 1, -1, 0, 0, 0, 0.4 * GRIPPER_MAX_M])
        protocol = validate_policy_metadata(DELIVERY_METADATA, "right")
        actions = np.zeros((4, 7), dtype=np.float64)
        actions[:, :3] = [
            [0.002, 0.0, 0.0],
            [0.004, 0.001, 0.0],
            [0.006, 0.001, 0.002],
            [0.008, -0.001, 0.002],
        ]
        actions[:, 3:6] = [
            [0.02, 0.00, 0.00],
            [0.00, 0.03, 0.00],
            [0.00, 0.00, -0.04],
            [0.01, 0.02, -0.03],
        ]
        actions[:, 6] = [0.4, 0.5, 0.6, 0.7]

        anchor, decoded = decode_action_queue(
            actions, protocol, raw_state, qpos, steps=4
        )

        np.testing.assert_allclose(anchor, raw_state)
        self.assertEqual([item.queue_index for item in decoded], [0, 1, 2, 3])
        for index, item in enumerate(decoded):
            np.testing.assert_allclose(
                item.absolute_target[:3], raw_state[:3] + actions[index, :3], atol=1e-7
            )
            expected_rotation = (
                Rotation.from_rotvec(actions[index, 3:6]).as_matrix() @ anchor_rotation
            )
            np.testing.assert_allclose(
                rotation_from_state(item.absolute_target), expected_rotation, atol=1e-6
            )
            self.assertAlmostEqual(item.absolute_target[9], actions[index, 6])
        self.assertFalse(
            np.allclose(
                decoded[1].absolute_target[:3],
                decoded[0].absolute_target[:3] + actions[1, :3],
            )
        )

    def test_every_decoded_row_has_capture_relative_monotonic_time(self):
        protocol = validate_policy_metadata(JOINT_METADATA, "right")
        qpos = np.array([0, 1, -1, 0, 0, 0, 0.035], dtype=np.float64)
        actions = np.stack(
            [np.array([0.01 * index, 1, -1, 0, 0, 0, 0.5]) for index in range(4)]
        )
        _, decoded = decode_action_queue(
            actions,
            protocol,
            delivery_state(),
            qpos,
            observation_capture_monotonic=50.0,
            action_hz=20.0,
        )
        np.testing.assert_allclose(
            [target.target_monotonic for target in decoded],
            [50.05, 50.10, 50.15, 50.20],
        )

    def test_legacy_rows_accumulate_and_closed_fraction_is_preserved_on_wire(self):
        raw_state = delivery_state(opening_fraction=0.8)
        qpos = np.array([0, 1, -1, 0, 0, 0, 0.8 * GRIPPER_MAX_M])
        protocol = validate_policy_metadata(LEGACY_DELIVERY_METADATA, "right")
        actions = np.zeros((3, 7), dtype=np.float64)
        actions[:, :3] = [[0.002, 0, 0], [0.003, 0.001, 0], [0, 0, 0.004]]
        actions[:, 3:6] = [[0.02, 0, 0], [0, 0.03, 0], [0, 0, -0.04]]
        actions[:, 6] = [0.2, 0.5, 0.75]

        anchor, decoded = decode_action_queue(
            actions, protocol, raw_state, qpos, steps=3
        )

        self.assertAlmostEqual(anchor[9], 0.2)  # opening 0.8 -> legacy closed 0.2
        np.testing.assert_allclose(
            decoded[-1].absolute_target[:3],
            raw_state[:3] + actions[:, :3].sum(axis=0),
            atol=1e-7,
        )
        expected_rotation = np.eye(3)
        for rotvec in actions[:, 3:6]:
            expected_rotation = Rotation.from_rotvec(rotvec).as_matrix() @ expected_rotation
        np.testing.assert_allclose(
            rotation_from_state(decoded[-1].absolute_target), expected_rotation, atol=1e-6
        )
        self.assertAlmostEqual(decoded[-1].absolute_target[9], 0.75)

    def test_aggregate_preview_keeps_current_compatibility(self):
        legacy = validate_policy_metadata(LEGACY_DELIVERY_METADATA, "right")
        actions = np.zeros((3, 7))
        actions[:, 0] = [0.001, 0.002, 0.003]
        actions[:, 6] = [0.1, 0.2, 0.3]
        preview, used = aggregate_action_chunk(actions, legacy, 3)
        self.assertEqual(used, 3)
        self.assertAlmostEqual(preview[0], 0.006)
        self.assertAlmostEqual(preview[6], 0.3)

    def test_policy_image_size_defaults_to_openpi_and_accepts_lingbot(self):
        self.assertEqual(validate_policy_metadata(JOINT_METADATA, "right").image_size, 224)
        self.assertEqual(
            validate_policy_metadata(dict(JOINT_METADATA, image_size=256), "right").image_size,
            256,
        )
        with self.assertRaisesRegex(RuntimeError, "image_size"):
            validate_policy_metadata(dict(JOINT_METADATA, image_size=0), "right")


class ObservationConventionTest(unittest.TestCase):
    def test_policy_preresize_uses_exact_pixels_without_changing_recorded_frames(self):
        from openpi_client import image_tools

        rng = np.random.default_rng(41)
        images = {
            key: rng.integers(0, 256, (3, 256, 256), dtype=np.uint8)
            for key in ("cam_high", "cam_wrist")
        }
        original = {key: frame.copy() for key, frame in images.items()}
        camera = CameraCapture(policy_image_hw=(224, 224))
        policy_images = camera._prepare_policy_images(images)
        self.assertIsNotNone(policy_images)
        for key, frame in images.items():
            np.testing.assert_array_equal(frame, original[key])
            expected = image_tools.resize_with_pad(
                frame.transpose(1, 2, 0), 224, 224
            ).transpose(2, 0, 1)
            np.testing.assert_array_equal(policy_images[key], expected)

        now, monotonic_now = time.time(), time.monotonic()
        frame_set = CameraFrameSet(
            images=images,
            timestamps={key: now for key in images},
            monotonic_timestamps={key: monotonic_now for key in images},
            captured_monotonic=monotonic_now,
            policy_images=policy_images,
        )
        snapshot = make_observation_snapshot(
            generation=1,
            raw_delivery_state=delivery_state(opening_fraction=0.5),
            qpos_m=np.array([0, 1, -1, 0, 0, 0, 0.035]),
            protocol=validate_policy_metadata(DELIVERY_METADATA, "right"),
            captured_at=now,
            captured_monotonic=monotonic_now,
            frame_set=frame_set,
            rtc_metadata={},
            execution_metadata={},
            executed_plan_command_count=0,
        )
        self.assertEqual(snapshot.images["cam_high"].shape, (3, 224, 224))
        self.assertEqual(frame_set.images["cam_high"].shape, (3, 256, 256))

    def test_policy_state_selects_delivery_closed_or_opening(self):
        raw = delivery_state(opening_fraction=0.8)
        qpos = np.array([0, 1, -1, 0, 0, 0, 0.8 * GRIPPER_MAX_M])
        new = policy_observation_state(
            raw, qpos, validate_policy_metadata(DELIVERY_METADATA, "right")
        )
        old = policy_observation_state(
            raw, qpos, validate_policy_metadata(LEGACY_DELIVERY_METADATA, "right")
        )
        self.assertAlmostEqual(new[9], 0.8)
        self.assertAlmostEqual(old[9], 0.2)

    def test_policy_state_selects_joint_metres_or_fraction(self):
        raw = delivery_state()
        qpos = np.array([0, 1, -1, 0, 0, 0, 0.035], dtype=np.float32)
        new = policy_observation_state(
            raw, qpos, validate_policy_metadata(JOINT_METADATA, "right")
        )
        old = policy_observation_state(
            raw, qpos, validate_policy_metadata(LEGACY_JOINT_METADATA, "right")
        )
        self.assertAlmostEqual(new[6], 0.5)
        self.assertAlmostEqual(old[6], 0.035)

    def test_build_observation_reports_protocol_and_queue_telemetry(self):
        args = SimpleNamespace(
            arm_mode="single",
            arm_side="right",
            can="can0",
            cam_high_device="/dev/video8",
            cam_wrist_device="/dev/video16",
        )
        now = time.time()
        monotonic_now = time.monotonic()
        rtc_metadata = {
            "enabled": True,
            "previous_chunk_offset_steps": 5,
            "previous_chunk_generation": 3,
            "inference_delay_steps": 1,
        }
        execution_metadata = {
            "allow_execution": False,
            "execution_state": "client_disabled",
        }
        snapshot = make_observation_snapshot(
            generation=4,
            raw_delivery_state=delivery_state(opening_fraction=0.75),
            qpos_m=np.array([0, 1, -1, 0, 0, 0, 0.0525]),
            protocol=validate_policy_metadata(DELIVERY_METADATA, "right"),
            captured_at=now,
            captured_monotonic=monotonic_now,
            frame_set=CameraFrameSet(
                images={
                    "cam_high": np.zeros((3, 4, 4), dtype=np.uint8),
                    "cam_wrist": np.zeros((3, 4, 4), dtype=np.uint8),
                },
                timestamps={"cam_high": now, "cam_wrist": now},
                monotonic_timestamps={
                    "cam_high": monotonic_now,
                    "cam_wrist": monotonic_now,
                },
                captured_monotonic=monotonic_now,
            ),
            rtc_metadata=rtc_metadata,
            execution_metadata=execution_metadata,
            executed_plan_command_count=2,
        )

        # Mutating live controller-like data after launch cannot change this
        # inference payload.
        rtc_metadata["previous_chunk_offset_steps"] = 7
        execution_metadata["execution_state"] = "executing"
        observation = build_observation(
            snapshot=snapshot,
            protocol=validate_policy_metadata(DELIVERY_METADATA, "right"),
            instruction="pick",
            source_name="robot",
            args=args,
        )
        self.assertAlmostEqual(observation["state"][9], 0.75)
        self.assertEqual(
            observation["client_metadata"]["policy_gripper_semantics"],
            NEW_GRIPPER_SEMANTICS,
        )
        self.assertEqual(
            observation["client_metadata"]["rtc"]["previous_chunk_offset_steps"],
            5,
        )
        self.assertEqual(
            observation["client_metadata"]["execution_state"], "client_disabled"
        )
        self.assertAlmostEqual(observation["client_metadata"]["image_state_skew_ms"], 0.0)
        args.send_policy_telemetry = False
        minimal_observation = build_observation(
            snapshot=snapshot,
            protocol=validate_policy_metadata(DELIVERY_METADATA, "right"),
            instruction="pick",
            source_name="robot",
            args=args,
        )
        minimal = minimal_observation["client_metadata"]
        self.assertEqual(
            set(minimal), {"captured_at", "source_name", "allow_execution", "rtc"}
        )
        self.assertEqual(minimal["rtc"], observation["client_metadata"]["rtc"])
        self.assertNotIn("execution_state", minimal)
        self.assertNotIn("image_captured_at", minimal)
        request_fields = dict(
            prompt_revision=3,
            request_sent_at=now + 0.01,
            inference_generation=4,
            camera_capture_started_at=now - 0.03,
            camera_capture_finished_at=now - 0.01,
            camera_selection_started_monotonic=monotonic_now - 0.03,
            camera_selection_finished_monotonic=monotonic_now - 0.01,
        )
        minimal.update(request_metadata_for_inference(
            send_policy_telemetry=False, **request_fields
        ))
        self.assertEqual(set(minimal), {
            "captured_at", "source_name", "allow_execution", "rtc",
            "prompt_revision", "request_sent_at", "inference_generation",
        })
        self.assertEqual(minimal["inference_generation"], 4)
        self.assertNotIn("camera_capture_started_at", minimal)
        self.assertIn(
            "camera_capture_started_at",
            request_metadata_for_inference(send_policy_telemetry=True, **request_fields),
        )
        np.testing.assert_array_equal(minimal_observation["state"], observation["state"])
        for key in observation["images"]:
            np.testing.assert_array_equal(
                minimal_observation["images"][key], observation["images"][key]
            )
        with self.assertRaises(ValueError):
            snapshot.state[0] = 123.0
        with self.assertRaises(ValueError):
            snapshot.images["cam_high"][0, 0, 0] = 255


class TargetSafetyTest(unittest.TestCase):
    def setUp(self):
        self.qpos = np.array([0.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.035])
        self.delivery_kwargs = dict(
            max_translation_step_m=0.015,
            max_rotation_step_rad=0.15,
            max_gripper_step=0.25,
            gripper_range_tolerance=0.02,
            workspace_x=(0.05, 0.60),
            workspace_y=(-0.45, 0.45),
            workspace_z=(0.02, 0.60),
            gripper_semantics=GRIPPER_OPENING_FRACTION,
        )

    def test_delivery_workspace_translation_rotation_and_gripper_gates(self):
        state = delivery_state(opening_fraction=0.5)
        action = np.array([0.01, 0, 0, 0.05, 0, 0, 0.6])
        xyz, _, gripper_m = build_checked_target(state, action, **self.delivery_kwargs)
        np.testing.assert_allclose(xyz, [0.21, 0.20, 0.30])
        self.assertAlmostEqual(gripper_m, 0.6 * GRIPPER_MAX_M)

        for index, value, message in ((0, 0.016, "translation step"), (3, 0.16, "rotation step")):
            bad = action.copy()
            bad[index] = value
            with self.assertRaisesRegex(ExecutionBlocked, message):
                build_checked_target(state, bad, **self.delivery_kwargs)
        bad = action.copy()
        bad[6] = 1.5
        # Saturation accepts the endpoint; the independent step gate remains.
        with self.assertRaisesRegex(ExecutionBlocked, "gripper step"):
            build_checked_target(state, bad, **self.delivery_kwargs)

    def test_8_3_64eps_default_envelope_accepts_observed_maxima(self):
        kwargs = dict(
            max_translation_step_m=DEFAULT_MAX_TRANSLATION_STEP_M,
            max_rotation_step_rad=DEFAULT_MAX_ROTATION_STEP_RAD,
            max_gripper_step=DEFAULT_MAX_GRIPPER_STEP,
            gripper_range_tolerance=0.02,
            workspace_x=DEFAULT_WORKSPACE_X_M,
            workspace_y=DEFAULT_WORKSPACE_Y_M,
            workspace_z=DEFAULT_WORKSPACE_Z_M,
            gripper_semantics=GRIPPER_OPENING_FRACTION,
        )
        state = delivery_state(xyz=(0.20, 0.20, 0.30), opening_fraction=0.5)
        observed_max_step = np.array([0.04830, 0, 0, 0, 0, 0.15766, 0.761])
        xyz, _, gripper_m = build_checked_target(state, observed_max_step, **kwargs)
        np.testing.assert_allclose(xyz, [0.24830, 0.20, 0.30], atol=1e-8)
        self.assertAlmostEqual(gripper_m, 0.761 * GRIPPER_MAX_M)

        workspace_state = delivery_state(xyz=(0.25, 0.45, 0.48))
        workspace_max = np.array(
            [0.02987, 0.02802, 0.02322, 0, 0, 0, 0.5], dtype=np.float64
        )
        xyz, _, _ = build_checked_target(workspace_state, workspace_max, **kwargs)
        np.testing.assert_allclose(xyz, [0.27987, 0.47802, 0.50322], atol=1e-8)

    def test_8_3_64eps_default_envelope_still_blocks_clear_violations(self):
        kwargs = dict(
            max_translation_step_m=DEFAULT_MAX_TRANSLATION_STEP_M,
            max_rotation_step_rad=DEFAULT_MAX_ROTATION_STEP_RAD,
            max_gripper_step=DEFAULT_MAX_GRIPPER_STEP,
            gripper_range_tolerance=0.02,
            workspace_x=DEFAULT_WORKSPACE_X_M,
            workspace_y=DEFAULT_WORKSPACE_Y_M,
            workspace_z=DEFAULT_WORKSPACE_Z_M,
            gripper_semantics=GRIPPER_OPENING_FRACTION,
        )
        state = delivery_state(opening_fraction=0.5)
        for action, message in (
            (np.array([0.051, 0, 0, 0, 0, 0, 0.5]), "translation step"),
            (np.array([0, 0, 0, 0, 0, 0.181, 0.5]), "rotation step"),
            (np.array([0, 0, 0, 0, 0, 0, 0.801]), "gripper step"),
        ):
            with self.subTest(message=message):
                with self.assertRaisesRegex(ExecutionBlocked, message):
                    build_checked_target(state, action, **kwargs)

        near_x_max = delivery_state(xyz=(0.28, 0.20, 0.30))
        with self.assertRaisesRegex(ExecutionBlocked, "outside workspace"):
            build_checked_target(
                near_x_max,
                np.array([0.021, 0, 0, 0, 0, 0, 0.5]),
                **kwargs,
            )

    def test_joint_fraction_and_legacy_metres_never_mix(self):
        new_target = np.array([0.1, 1, -1, 0, 0, 0, 0.6])
        joints, gripper_m = build_checked_joint_target(
            self.qpos,
            new_target,
            max_joint_step_rad=0.3,
            max_gripper_step=0.25,
            gripper_semantics=GRIPPER_OPENING_FRACTION,
        )
        np.testing.assert_allclose(joints, new_target[:6])
        self.assertAlmostEqual(gripper_m, 0.6 * GRIPPER_MAX_M)

        legacy_target = new_target.copy()
        legacy_target[6] = 0.042
        _, legacy_gripper_m = build_checked_joint_target(
            self.qpos,
            legacy_target,
            max_joint_step_rad=0.3,
            max_gripper_step=0.25,
            gripper_semantics=GRIPPER_OPENING_METRES,
        )
        self.assertAlmostEqual(legacy_gripper_m, 0.042)

    def test_joint_limit_tolerance_clips_small_policy_overshoot(self):
        target = self.qpos.copy()
        target[2] = 0.02  # Piper joint 3 hard upper limit is exactly 0 rad.
        target[6] = 0.5
        joints, _ = build_checked_joint_target(
            self.qpos,
            target,
            max_joint_step_rad=2.0,
            max_gripper_step=0.25,
            joint_limit_tolerance_rad=0.05,
            gripper_semantics=GRIPPER_OPENING_FRACTION,
        )
        self.assertEqual(float(joints[2]), 0.0)

        target[2] = 0.051
        with self.assertRaisesRegex(ExecutionBlocked, "joint3 target"):
            build_checked_joint_target(
                self.qpos,
                target,
                max_joint_step_rad=2.0,
                max_gripper_step=0.25,
                joint_limit_tolerance_rad=0.05,
                gripper_semantics=GRIPPER_OPENING_FRACTION,
            )

    def test_recorded_joint2_overshoot_projects_to_bound_but_large_error_rejects(self):
        from bimanual_vla.deployment.client import DEFAULT_JOINT_LIMIT_TOLERANCE_RAD
        target = self.qpos.copy()
        target[6] = .5
        for value in (-.07312, -.12):
            target[1] = value
            joints, _ = build_checked_joint_target(self.qpos, target,
                max_joint_step_rad=2., joint_limit_tolerance_rad=DEFAULT_JOINT_LIMIT_TOLERANCE_RAD)
            self.assertEqual(joints[1], 0.)
        target[1] = -.121
        with self.assertRaisesRegex(ExecutionBlocked, 'joint2 target'):
            build_checked_joint_target(self.qpos, target, max_joint_step_rad=2.,
                joint_limit_tolerance_rad=DEFAULT_JOINT_LIMIT_TOLERANCE_RAD)


class ClientTransportTimingTest(unittest.TestCase):
    def test_build_client_transport_timing_uses_fixed_boundaries_and_generation(self):
        timing = build_client_transport_timing(
            request_sent_at=100.000,
            request_sent_monotonic=10.000,
            response_received_at=100.250,
            response_received_monotonic=10.200,
            server_timing={
                "server_request_received_at": 100.050,
                "server_model_completed_at": 100.190,
                "server_response_ready_at": 100.210,
                "model_inference_ms": 180.0,
            },
            camera_capture_ms=12.5,
            inference_generation=42,
        )

        self.assertAlmostEqual(timing["camera_capture_ms"], 12.5)
        self.assertAlmostEqual(timing["observation_upload_ms"], 50.0)
        self.assertAlmostEqual(timing["client_observation_upload_ms"], 50.0)
        self.assertAlmostEqual(timing["result_download_ms"], 40.0)
        self.assertAlmostEqual(timing["client_result_download_ms"], 40.0)
        self.assertAlmostEqual(timing["network_transport_total_ms"], 90.0)
        self.assertAlmostEqual(timing["client_network_transport_total_ms"], 90.0)
        self.assertAlmostEqual(timing["round_trip_ms"], 200.0)
        self.assertAlmostEqual(timing["non_model_rtt_ms"], 20.0)
        self.assertEqual(timing["inference_generation"], 42)
        self.assertEqual(timing["timing_source"], "client_wall_clock_echo")
        self.assertEqual(timing["one_way_timing_clock"], "wall_clock")
        self.assertTrue(timing["one_way_timing_requires_clock_sync"])

    def test_build_client_transport_timing_fails_closed_for_missing_or_reversed_wall_timestamps(self):
        timing = build_client_transport_timing(
            request_sent_at=100.100,
            request_sent_monotonic=10.200,
            response_received_at=100.200,
            response_received_monotonic=10.100,
            server_timing={
                # Server clock is earlier than the client send timestamp.
                "server_request_received_at": 100.000,
                # Server response-ready time is after the client receive time.
                "server_response_ready_at": 100.300,
                "model_inference_ms": -1.0,
            },
            camera_capture_ms=float("nan"),
            inference_generation=7,
        )

        self.assertIsNone(timing["camera_capture_ms"])
        self.assertIsNone(timing["observation_upload_ms"])
        self.assertIsNone(timing["client_observation_upload_ms"])
        self.assertIsNone(timing["result_download_ms"])
        self.assertIsNone(timing["client_result_download_ms"])
        self.assertIsNone(timing["network_transport_total_ms"])
        self.assertIsNone(timing["client_network_transport_total_ms"])
        # A reversed local monotonic interval is clamped, never reported negative.
        self.assertEqual(timing["round_trip_ms"], 0.0)
        self.assertIsNone(timing["non_model_rtt_ms"])
        self.assertEqual(timing["inference_generation"], 7)
        self.assertEqual(timing["request_sent_at"], 100.1)
        self.assertEqual(timing["response_received_at"], 100.2)

    def test_build_client_transport_timing_accepts_missing_server_timing_without_throwing(self):
        timing = build_client_transport_timing(
            request_sent_at=200.0,
            request_sent_monotonic=20.0,
            response_received_at=200.3,
            response_received_monotonic=20.3,
            server_timing=None,
            camera_capture_ms=5.0,
            inference_generation=8,
        )

        self.assertAlmostEqual(timing["round_trip_ms"], 300.0)
        self.assertIsNone(timing["observation_upload_ms"])
        self.assertIsNone(timing["result_download_ms"])
        self.assertIsNone(timing["model_inference_ms"])
        self.assertIsNone(timing["network_transport_total_ms"])
        self.assertEqual(timing["inference_generation"], 8)

    def test_clock_skew_invalidates_both_one_way_legs_but_preserves_rtt(self):
        timing = build_client_transport_timing(
            request_sent_at=100.300,
            request_sent_monotonic=10.0,
            response_received_at=100.600,
            response_received_monotonic=10.3,
            server_timing={
                "server_request_received_at": 100.100,
                "server_response_ready_at": 100.330,
                "model_inference_ms": 220.0,
            },
            camera_capture_ms=1.0,
            inference_generation=9,
        )
        self.assertIsNone(timing["observation_upload_ms"])
        self.assertIsNone(timing["result_download_ms"])
        self.assertIsNone(timing["network_transport_total_ms"])
        self.assertAlmostEqual(timing["round_trip_ms"], 300.0)
        self.assertAlmostEqual(timing["non_model_rtt_ms"], 80.0)

    def test_compact_observation_carries_previous_request_timing(self):
        execution = ExecutionController(FakePiper(), execution_args())
        execution._record_client_transport_timing({
            "_client_transport_timing": {
                "round_trip_ms": 270.0,
                "model_inference_ms": 220.0,
                "non_model_rtt_ms": 50.0,
                "timing_source": "client_wall_clock_echo",
            }
        }, generation=4)
        compact = execution.metadata(compact=True)
        self.assertEqual(compact["round_trip_ms"], 270.0)
        self.assertEqual(compact["timing_generation"], 4)
        self.assertEqual(compact["client_transport_timing"]["non_model_rtt_ms"], 50.0)


class AsyncInferencePipelineTest(unittest.TestCase):
    def test_independent_arm_planning_is_scoped_to_local_delivery(self):
        joint, _ = self.configured_execution(self.joint_protocol)
        local, _ = self.configured_execution(self.delivery_protocol)
        native, _ = self.configured_execution(self.delivery_protocol, eef_control_mode="piper_eef")
        opted_out, _ = self.configured_execution(self.delivery_protocol, ik_independent_arms=False)
        self.assertFalse(joint._servo_config().independent_arms)
        self.assertTrue(local._servo_config().independent_arms)
        self.assertFalse(native._servo_config().independent_arms)
        self.assertFalse(opted_out._servo_config().independent_arms)

    def test_invalid_future_chunk_point_is_dropped_without_pausing_writer(self):
        from unittest.mock import Mock
        protocol = replace(self.joint_protocol, rtc_supported=True, rtc_mode="trained",
                           rtc_client_planner_prefix=True)
        execution, piper = self.configured_execution(protocol, servo_backend="ruckig")
        actions = self.joint_chunk(50, .02)
        # 10:01 failure: a future joint3 target, not the current command.
        actions[31, 2] = .12799222439527512
        result = execution_result(actions)
        result['rtc'] = {'prefix_source': 'client_planner', 'client_plan_id': None}
        self.assertTrue(execution.queue_result(result, self.raw_state, self.qpos, protocol,
                                              {"cam_high": time.time(), "cam_wrist": time.time()}, .01))
        loop = Mock()
        loop.has_chunk.return_value = False
        execution.servo_loop = loop
        self.assertFalse(execution.execute_next(self.raw_state, self.qpos, protocol,
                                                feedback_captured_at=time.time()))
        self.assertEqual(execution.state, 'ready')
        self.assertFalse(execution.pending_actions)
        self.assertTrue(execution.unsafe_active)
        self.assertIn('source_index=31', execution.blocked_reason)
        self.assertIn('joint3 target 0.12799', execution.blocked_reason)
        loop.hold.assert_called_once()
        loop.pause.assert_not_called()
        loop.install_chunk.assert_not_called()
        loop.submit.assert_not_called()
        self.assertNotIn('JointCtrl', [call[0] for call in piper.calls])

    def test_unpublished_compilation_failure_uses_recoverable_rejection(self):
        from unittest.mock import Mock
        from bimanual_vla.deployment.servo import ChunkPlanRejected
        execution, _ = self.configured_execution(servo_backend="ruckig")
        execution.queue_result(execution_result(self.joint_chunk(20, .02)),
                               self.raw_state, self.qpos, self.joint_protocol,
                               {"cam_high": time.time(), "cam_wrist": time.time()}, .01)
        loop = Mock(); execution.servo_loop = loop
        with patch.object(execution, '_servo_publish_target', side_effect=ChunkPlanRejected('planned minimum')):
            self.assertFalse(execution.execute_next(self.raw_state, self.qpos, self.joint_protocol,
                                                    feedback_captured_at=time.time()))
        self.assertFalse(execution.pending_actions)
        self.assertEqual(execution.state, 'ready')
        loop.hold.assert_called_once()
        loop.pause.assert_not_called()

    def test_chunk_deferral_preserves_queue_and_does_not_safety_pause(self):
        from unittest.mock import Mock
        from bimanual_vla.deployment.servo import ChunkPlanDeferred, ServoError
        execution, _ = self.configured_execution(servo_backend="ruckig")
        now = time.time()
        execution.queue_result(execution_result(self.joint_chunk(20, .02)),
                               self.raw_state, self.qpos, self.joint_protocol,
                               {"cam_high": now, "cam_wrist": now}, .01)
        loop = Mock()
        execution.servo_loop = loop
        with patch.object(execution, '_servo_publish_target', side_effect=ChunkPlanDeferred('splice deadline')):
            self.assertFalse(execution.execute_next(self.raw_state, self.qpos, self.joint_protocol,
                                                    feedback_captured_at=time.time()))
        self.assertTrue(execution.pending_actions)
        self.assertEqual(execution.state, 'ready')
        self.assertIn('deferred', execution.blocked_reason)
        loop.pause.assert_not_called()
        loop.hold.assert_not_called()
        # Hardware/tracking failures must still stop publication, not retry.
        with patch.object(execution, '_servo_publish_target', side_effect=ServoError('tracking fault')):
            self.assertFalse(execution.execute_next(self.raw_state, self.qpos, self.joint_protocol,
                                                    feedback_captured_at=time.time()))
        loop.pause.assert_called_once()
        self.assertEqual(execution.state, 'blocked')
        self.assertFalse(execution.pending_actions)

    def test_planner_prefix_uses_wire_gripper_units_and_keeps_fixed_delay(self):
        protocol = replace(self.joint_protocol, rtc_supported=True, rtc_mode="trained",
                           rtc_client_planner_prefix=True)
        execution, _ = self.configured_execution(protocol, servo_backend="ruckig",
                                                 rtc_inference_delay_steps=5)
        positions = np.tile(self.qpos, (5, 1))
        positions[:, 6] = np.linspace(0, GRIPPER_MAX_M, 5)
        execution.servo_loop = SimpleNamespace(rtc_prefix=lambda capture, steps, hz: {
            "plan_id": "1:2", "positions": positions.copy(), "action_hz": hz,
            "sample_offsets_s": ((np.arange(steps)+1)/hz).tolist()})
        payload = execution.rtc_request_metadata(protocol, observation_monotonic=100.)
        self.assertEqual(payload["prefix_source"], "client_planner")
        self.assertIsNone(payload["previous_chunk_generation"])
        self.assertEqual(payload["inference_delay_steps"], 5)
        np.testing.assert_allclose(np.array(payload["planned_prefix"]["actions"])[:, 6],
                                   np.linspace(0, 1, 5))

    def test_result_conditioned_on_invalidated_planner_prefix_is_rejected(self):
        protocol = replace(self.joint_protocol, rtc_supported=True, rtc_mode="trained",
                           rtc_client_planner_prefix=True)
        execution, _ = self.configured_execution(protocol, servo_backend="ruckig")
        execution.servo_loop = SimpleNamespace(prefix_is_valid=lambda token: False)
        launch, arrived = inference_launch(self.raw_state, self.qpos, generation=15)
        launch = replace(launch, observation_snapshot=SimpleNamespace(
            rtc_metadata={"planned_prefix": {"plan_id": "1:2"}}))
        result = execution_result(self.joint_chunk(50))
        result["rtc"] = {"prefix_source": "client_planner", "client_plan_id": "1:2"}
        self.assertFalse(execution.accept_inference_result(result, launch, protocol,
                         arrived_at=arrived, arrived_monotonic=time.monotonic()))
        self.assertEqual(execution.pending_action_count, 0)

    def test_old_server_cannot_silently_ignore_client_planner_prefix(self):
        protocol = replace(self.joint_protocol, rtc_supported=True, rtc_mode="trained")
        with self.assertRaisesRegex(RuntimeError, "client_planner_prefix"):
            self.configured_execution(protocol, servo_backend="ruckig")

    def test_rtc_prefix_offset_advances_with_observation_time_without_dispatch(self):
        execution, _ = self.configured_execution(self.joint_protocol)
        execution.active_generation = 119
        execution.active_chunk_capture_monotonic = 100.
        metadata = execution.rtc_request_metadata(self.joint_protocol, observation_monotonic=100.30)
        self.assertEqual(metadata['previous_chunk_offset_steps'], 6)
        self.assertEqual(metadata['previous_chunk_generation'], 119)
        execution.unsafe_active = True
        metadata = execution.rtc_request_metadata(self.joint_protocol, observation_monotonic=100.30)
        self.assertIsNone(metadata['previous_chunk_generation'])

    def test_unsafe_plan_is_not_reused_as_rtc_prefix(self):
        execution, _ = self.configured_execution(self.joint_protocol)
        execution.active_generation = 119
        execution.unsafe_active = True
        metadata = execution.rtc_request_metadata(self.joint_protocol)
        self.assertIsNone(metadata['previous_chunk_generation'])
        self.assertEqual(metadata['previous_chunk_offset_steps'], 0)
        execution.unsafe_active = False
        execution.active_generation = 120
        self.assertEqual(execution.rtc_request_metadata(self.joint_protocol)['previous_chunk_generation'], 120)

    def test_rejected_client_splice_clears_server_prefix_metadata(self):
        execution, _ = self.configured_execution(self.joint_protocol)
        execution.active_generation = 119
        execution.planner_prefix_fallback_reason = "candidate chunk could not be spliced"
        metadata = execution.rtc_request_metadata(self.joint_protocol)
        self.assertIsNone(metadata["previous_chunk_generation"])
        self.assertEqual(metadata["previous_chunk_offset_steps"], 0)
        self.assertEqual(
            execution.metadata(compact=False)["rtc"]["planner_prefix_fallback_reason"],
            "candidate chunk could not be spliced",
        )

    def test_ruckig_never_advertises_raw_model_prefix_even_with_source_progress(self):
        protocol = replace(self.joint_protocol, rtc_supported=True, rtc_mode="trained",
                           rtc_client_planner_prefix=True)
        execution, _ = self.configured_execution(protocol, servo_backend="ruckig")
        execution.active_generation = 119
        execution.active_chunk_capture_monotonic = 100.0
        # Source row 2 was consumed, but its raw model endpoint may still be far
        # ahead of the bounded writer. Neither the index nor elapsed time makes
        # the server's raw model curve a valid execution prefix.
        execution.last_safe_target = TimedTarget(
            queue_index=2,
            wire_action=np.zeros(7),
            absolute_target=np.zeros(7),
            target_monotonic=100.1,
            generation=119,
            source_index=2,
        )
        metadata = execution.rtc_request_metadata(protocol, observation_monotonic=100.6)
        self.assertEqual(metadata["prefix_source"], "client_planner")
        self.assertIsNone(metadata["previous_chunk_generation"])
        self.assertIsNone(metadata["planned_prefix"])
        self.assertEqual(metadata["previous_chunk_offset_steps"], 0)

    def test_repeated_splice_rejection_cannot_enable_raw_server_rtc(self):
        from unittest.mock import Mock
        from bimanual_vla.deployment.servo import ChunkPlanRejected
        protocol = replace(self.joint_protocol, rtc_supported=True, rtc_mode="trained",
                           rtc_client_planner_prefix=True)
        execution, _ = self.configured_execution(protocol, servo_backend="ruckig")
        loop = Mock()
        loop.has_chunk.return_value = False
        loop.rtc_prefix.return_value = None
        loop.install_chunk.side_effect = ChunkPlanRejected("no bounded continuous splice")
        execution.servo_loop = loop
        prepared = {"right": (self.qpos[:6].copy(), float(self.qpos[6]))}
        for generation, delay in enumerate((.25, .30, .35), start=1):
            with self.subTest(generation=generation):
                capture = 100.0 + generation
                request = execution.rtc_request_metadata(protocol, observation_monotonic=capture)
                self.assertEqual(request["prefix_source"], "client_planner")
                self.assertIsNone(request["previous_chunk_generation"])
                self.assertIsNone(request["planned_prefix"])
                launch, wall = inference_launch(self.raw_state, self.qpos,
                                               generation=generation, captured_monotonic=capture)
                result = execution_result(self.joint_chunk(50, .02))
                result["rtc"] = {"prefix_source": "client_planner", "enabled": False}
                self.assertTrue(execution.accept_inference_result(
                    result, launch, protocol, arrived_at=wall, arrived_monotonic=capture+delay))
                execution._servo_publish_target(
                    self.qpos, prepared, ("right",), hold=False,
                    context={"generation": generation}, protocol=protocol)
                self.assertTrue(execution.planner_prefix_enabled)
                self.assertEqual(execution.planner_prefix_fallback_generation, generation)
                self.assertTrue(loop.submit.call_args.kwargs["discard_chunk"])
                # Do not retry a known rejected chunk on every control tick.
                installs = loop.install_chunk.call_count
                execution._servo_publish_target(
                    self.qpos, prepared, ("right",), hold=False,
                    context={"generation": generation}, protocol=protocol)
                self.assertEqual(loop.install_chunk.call_count, installs)

        # A new generation may recover materialized planning and supply a real
        # writer prefix again; fallback is not a permanent loss of RTC.
        loop.install_chunk.side_effect = None
        execution.pending_actions = [replace(r, generation=4) for r in execution.pending_actions]
        execution._servo_publish_target(self.qpos, prepared, ("right",), hold=False,
                                       context={"generation": 4}, protocol=protocol)
        self.assertIsNone(execution.planner_prefix_fallback_reason)
        self.assertIsNone(execution.planner_prefix_fallback_generation)

    def test_fixed_rtc_delay_and_actual_time_selection(self):
        from dataclasses import replace
        protocol = replace(self.joint_protocol, rtc_supported=True,
                           rtc_max_execution_horizon=3)
        execution, _ = self.configured_execution(protocol, rtc_inference_delay_steps=6,
                                                  rtc_execution_horizon=10)
        self.assertEqual(execution.rtc_execution_horizon, 10)
        for latency in (0.1, 0.9):
            execution.inference_latency_s = latency
            self.assertEqual(execution.rtc_request_metadata(protocol)["inference_delay_steps"], 6)
        launch, wall = inference_launch(self.raw_state, self.qpos, captured_monotonic=100.)
        with self.assertLogs(level="WARNING") as logs:
            self.assertTrue(execution.accept_inference_result(
                execution_result(self.joint_chunk(50, .01)), launch, protocol,
                arrived_at=wall, arrived_monotonic=100.41))
        self.assertIn("RTC delay exceeded", " ".join(logs.output))
        self.assertEqual(execution.inference_skip_steps, 8)
        self.assertFalse(execution.inference_timeline_resynced)
        self.assertEqual(execution.blend_steps, 0)


    def test_event_admission_does_not_bypass_execution_safety(self):
        execution, piper = self.configured_execution()
        worker = AsyncPolicyInference()
        self.addCleanup(worker.shutdown)
        launch, _ = inference_launch(self.raw_state, self.qpos, generation=23)
        worker.launch_callable(lambda: execution_result(self.joint_chunk(50, 0.01)), launch)
        def accept(completion):
            return execution.accept_inference_result(
                completion.result, completion.launch, self.joint_protocol,
                arrived_at=completion.arrived_at, arrived_monotonic=completion.arrived_monotonic)
        self.assertTrue(worker.wait_until(time.monotonic() + 0.2, accept))
        self.assertFalse(any(call[0] == "JointCtrl" for call in piper.calls))
        execution.args.allow_execution = False
        self.assertFalse(execution.execute_next(self.raw_state, self.qpos, self.joint_protocol,
                                                feedback_captured_at=time.time()))
        self.assertFalse(any(call[0] == "JointCtrl" for call in piper.calls))

    def setUp(self):
        self.raw_state = delivery_state(opening_fraction=0.5)
        self.qpos = np.array([0.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.035])
        self.joint_protocol = validate_policy_metadata(JOINT_METADATA, "right")
        self.delivery_protocol = validate_policy_metadata(DELIVERY_METADATA, "right")

    @staticmethod
    def joint_chunk(count: int, first_joint: float | np.ndarray = 0.1) -> np.ndarray:
        values = np.asarray(first_joint, dtype=np.float64)
        if values.ndim == 0:
            values = np.full(count, float(values), dtype=np.float64)
        if values.shape != (count,):
            raise ValueError(f"expected {count} first-joint values, got {values.shape}")
        return np.stack(
            [np.array([value, 1, -1, 0, 0, 0, 0.5]) for value in values]
        )

    def configured_execution(self, protocol=None, **overrides):
        protocol = self.joint_protocol if protocol is None else protocol
        piper = FakePiper()
        execution = ExecutionController(piper, execution_args(**overrides))
        execution.configure_protocol(protocol)
        execution.ik_solver = RecordingContinuousIK()
        execution.robot_enabled = {"right"}
        return execution, piper

    def settled_enable_hold(self, *, base: float, **overrides):
        piper = FakePiper()
        execution = ExecutionController(
            piper, execution_args(arm_settle_s=0.0, **overrides)
        )
        execution.configure_protocol(self.joint_protocol)
        execution.robot_enabled = {"right"}
        execution.arm_hold_targets["right"] = self.qpos[:6].copy()
        execution.arm_hold_gripper_targets["right"] = float(self.qpos[6])
        execution.arm_hold_started_at["right"] = base - 1.0
        execution.arm_hold_stable_since["right"] = base - 1.0
        execution.waiting_fresh_after_enable = True
        execution.fresh_inference_required_after_monotonic = base
        execution.enable_hold_settled_at = time.time()
        execution.state = "armed"
        return execution, piper

    def test_enable_settle_freezes_pre_settle_plan_and_requires_post_settle_inference(self):
        piper = FakePiper(initial_ctrl_mode=0, ctrl_mode_ready_after_status_reads=1)
        execution = ExecutionController(
            piper,
            execution_args(arm_settle_s=0.25, enable_timeout_s=0.5),
        )
        execution.configure_protocol(self.joint_protocol)
        base = time.monotonic()
        initial = self.joint_chunk(20, 0.10)
        launch, _ = inference_launch(
            self.raw_state,
            self.qpos,
            generation=10,
            captured_monotonic=base,
        )
        self.assertTrue(
            execution.accept_inference_result(
                execution_result(initial),
                launch,
                self.joint_protocol,
                arrived_at=time.time(),
                arrived_monotonic=base,
            )
        )

        with patch("bimanual_vla.deployment.client.time.monotonic", return_value=base), patch(
            "bimanual_vla.deployment.client.time.sleep", return_value=None
        ):
            self.assertFalse(
                execution.execute_next(
                    self.raw_state,
                    self.qpos,
                    self.joint_protocol,
                    feedback_captured_at=time.time(),
                )
            )
        self.assertEqual(execution.robot_enabled, {"right"})
        self.assertEqual(execution.pending_action_count, 0)
        self.assertTrue(execution.waiting_fresh_after_enable)
        self.assertEqual(execution.expired_drop_count, 0)
        enable_hold = execution.metadata()["robot_enable_hold"]
        self.assertTrue(enable_hold["active"])
        self.assertFalse(enable_hold["settled"])

        pre_settle = self.joint_chunk(20, 0.20)
        stale_launch, _ = inference_launch(
            self.raw_state,
            self.qpos,
            generation=11,
            captured_monotonic=base + 0.01,
        )
        self.assertFalse(
            execution.accept_inference_result(
                execution_result(pre_settle),
                stale_launch,
                self.joint_protocol,
                arrived_at=time.time(),
                arrived_monotonic=base + 0.10,
            )
        )
        self.assertEqual(execution.pending_action_count, 0)

        for tick in (base + 0.10, base + 0.20):
            with patch("bimanual_vla.deployment.client.time.monotonic", return_value=tick):
                self.assertFalse(
                    execution.execute_next(
                        self.raw_state,
                        self.qpos,
                        self.joint_protocol,
                        feedback_captured_at=time.time(),
                    )
                )
        with patch(
            "bimanual_vla.deployment.client.time.monotonic", return_value=base + 0.36
        ):
            self.assertFalse(
                execution.execute_next(
                    self.raw_state,
                    self.qpos,
                    self.joint_protocol,
                    feedback_captured_at=time.time(),
                )
            )
        self.assertTrue(execution.waiting_fresh_after_enable)
        self.assertEqual(execution.expired_drop_count, 0)
        enable_hold = execution.metadata()["robot_enable_hold"]
        self.assertTrue(enable_hold["active"])
        self.assertTrue(enable_hold["settled"])
        hold_calls = [call for call in piper.calls if call[0] == "JointCtrl"]
        expected_hold = np.rint(self.qpos[:6] * RAD_FACTOR).astype(np.int64)
        for call in hold_calls[2:]:
            np.testing.assert_array_equal(np.asarray(call[1:]), expected_hold)
        self.assertNotIn(
            int(np.rint(0.20 * RAD_FACTOR)),
            [call[1] for call in hold_calls],
        )

        fresh = self.joint_chunk(20, 0.02)
        fresh_launch, _ = inference_launch(
            self.raw_state,
            self.qpos,
            generation=12,
            captured_monotonic=base + 0.37,
        )
        self.assertTrue(
            execution.accept_inference_result(
                execution_result(fresh),
                fresh_launch,
                self.joint_protocol,
                arrived_at=time.time(),
                arrived_monotonic=base + 0.37,
            )
        )
        self.assertFalse(execution.waiting_fresh_after_enable)
        enable_hold = execution.metadata()["robot_enable_hold"]
        self.assertTrue(enable_hold["active"])
        self.assertEqual(enable_hold["staged_generation"], 12)
        with patch(
            "bimanual_vla.deployment.client.time.monotonic", return_value=base + 0.37
        ):
            self.assertTrue(
                execution.execute_next(
                    self.raw_state,
                    self.qpos,
                    self.joint_protocol,
                    feedback_captured_at=time.time(),
                )
            )
        self.assertFalse(execution.metadata()["robot_enable_hold"]["active"])
        last_joint_call = [
            call for call in piper.calls if call[0] == "JointCtrl"
        ][-1]
        self.assertEqual(last_joint_call[1], int(np.rint(0.02 * RAD_FACTOR)))

    def test_enable_settle_requires_one_continuous_stable_window(self):
        base = time.monotonic()
        execution, _ = self.settled_enable_hold(base=base)
        execution.args.arm_settle_s = 0.25
        execution.arm_hold_stable_since.clear()
        execution.fresh_inference_required_after_monotonic = None
        execution.enable_hold_settled_at = None
        for tick, qpos in (
            (base + 0.10, self.qpos),
            (base + 0.20, self.qpos + np.array([0.05, 0, 0, 0, 0, 0, 0])),
            (base + 0.40, self.qpos),
            (base + 0.60, self.qpos),
        ):
            with patch("bimanual_vla.deployment.client.time.monotonic", return_value=tick):
                self.assertFalse(
                    execution.execute_next(
                        self.raw_state, qpos, self.joint_protocol,
                        feedback_captured_at=time.time(),
                    )
                )
            self.assertIsNone(execution.fresh_inference_required_after_monotonic)
        with patch(
            "bimanual_vla.deployment.client.time.monotonic", return_value=base + 0.66
        ):
            self.assertFalse(
                execution.execute_next(
                    self.raw_state, self.qpos, self.joint_protocol,
                    feedback_captured_at=time.time(),
                )
            )
        self.assertAlmostEqual(
            execution.fresh_inference_required_after_monotonic, base + 0.66
        )

    def test_staged_first_target_unsafe_keeps_enable_hold_until_new_inference(self):
        base = time.monotonic()
        execution, piper = self.settled_enable_hold(base=base)
        unsafe = self.joint_chunk(20, 0.40)
        launch, _ = inference_launch(
            self.raw_state, self.qpos, generation=20, captured_monotonic=base + 0.01
        )
        self.assertTrue(
            execution.accept_inference_result(
                execution_result(unsafe),
                launch,
                self.joint_protocol,
                arrived_at=time.time(),
                arrived_monotonic=base + 0.01,
            )
        )
        self.assertEqual(execution.enable_staged_generation, 20)
        with patch(
            "bimanual_vla.deployment.client.time.monotonic", return_value=base + 0.01
        ):
            self.assertFalse(
                execution.execute_next(
                    self.raw_state, self.qpos, self.joint_protocol,
                    feedback_captured_at=time.time(),
                )
            )
        self.assertIsNone(execution.enable_staged_generation)
        self.assertTrue(execution.waiting_fresh_after_enable)
        self.assertIn("right", execution.arm_hold_targets)
        self.assertEqual(execution.last_queue_drop_kind, "unsafe")
        sent_before_hold = len([c for c in piper.calls if c[0] == "JointCtrl"] )
        with patch(
            "bimanual_vla.deployment.client.time.monotonic", return_value=base + 0.02
        ):
            self.assertFalse(
                execution.execute_next(
                    self.raw_state, self.qpos, self.joint_protocol,
                    feedback_captured_at=time.time(),
                )
            )
        joint_calls = [c for c in piper.calls if c[0] == "JointCtrl"]
        self.assertEqual(len(joint_calls), sent_before_hold + 1)
        np.testing.assert_array_equal(
            np.asarray(joint_calls[-1][1:]),
            np.rint(self.qpos[:6] * RAD_FACTOR).astype(np.int64),
        )

    def test_legacy_server_authorization_does_not_gate_client_execution(self):
        execution, _ = self.configured_execution()
        safe = self.joint_chunk(20, 0.02)
        launch, _ = inference_launch(
            self.raw_state, self.qpos, generation=21
        )
        result = execution_result(safe)
        result["execution_control"] = {"mode": "shadow", "expired": True}
        self.assertTrue(
            execution.accept_inference_result(
                result,
                launch,
                self.joint_protocol,
                arrived_at=time.time(),
                arrived_monotonic=time.monotonic(),
            )
        )
        self.assertEqual(execution.state, "ready")
        self.assertGreater(execution.pending_action_count, 0)
        self.assertFalse(hasattr(execution, "authorization_deadline_monotonic"))

    def test_blocked_policy_state_streams_last_safe_target_after_commit(self):
        execution, piper = self.configured_execution()
        target = self.joint_chunk(1, 0.02)
        now = time.time()
        execution.queue_result(
            execution_result(target),
            self.raw_state,
            self.qpos,
            self.joint_protocol,
            {"cam_high": now, "cam_wrist": now},
            0.01,
        )
        self.assertTrue(
            execution.execute_next(
                self.raw_state, self.qpos, self.joint_protocol,
                feedback_captured_at=time.time(),
            )
        )
        first_joint_call = [c for c in piper.calls if c[0] == "JointCtrl"][-1]
        execution.state = "blocked"
        execution.blocked_reason = "policy connection unavailable"
        qpos_after = target[0].copy()
        qpos_after[6] *= GRIPPER_MAX_M
        self.assertTrue(
            execution.execute_next(
                self.raw_state, qpos_after, self.joint_protocol,
                feedback_captured_at=time.time(),
            )
        )
        last_joint_call = [c for c in piper.calls if c[0] == "JointCtrl"][-1]
        self.assertEqual(last_joint_call[1:], first_joint_call[1:])
        self.assertEqual(execution.state, "holding")

    def test_blocked_policy_state_does_not_stop_existing_enable_hold(self):
        base = time.monotonic()
        execution, piper = self.settled_enable_hold(base=base)
        execution.state = "blocked"
        execution.blocked_reason = "policy connection unavailable"
        with patch(
            "bimanual_vla.deployment.client.time.monotonic", return_value=base + 0.02
        ):
            self.assertFalse(
                execution.execute_next(
                    self.raw_state, self.qpos, self.joint_protocol,
                    feedback_captured_at=time.time(),
                )
            )
        self.assertIn("right", execution.arm_hold_targets)
        self.assertTrue(execution.waiting_fresh_after_enable)
        self.assertIn("JointCtrl", [call[0] for call in piper.calls])

    def test_slow_async_inference_does_not_stop_old_20hz_queue(self):
        class BlockingPolicy:
            def __init__(self):
                self.started = Event()
                self.release = Event()

            def infer(self, _observation):
                self.started.set()
                self.release.wait(timeout=2.0)
                return execution_result(AsyncInferencePipelineTest.joint_chunk(16, 0.2))

        execution, piper = self.configured_execution()
        old_targets = self.joint_chunk(8, np.linspace(0.01, 0.08, 8))
        now = time.time()
        execution.queue_result(
            execution_result(old_targets),
            self.raw_state,
            self.qpos,
            self.joint_protocol,
            {"cam_high": now, "cam_wrist": now},
            0.01,
        )
        launch, _ = inference_launch(self.raw_state, self.qpos, generation=2)
        policy = BlockingPolicy()
        worker = AsyncPolicyInference()
        try:
            self.assertTrue(worker.launch(policy, {}, launch))
            self.assertTrue(policy.started.wait(timeout=1.0))
            self.assertTrue(worker.in_flight)
            self.assertIsNone(worker.poll())

            qpos = self.qpos.copy()
            for target in old_targets[:3]:
                self.assertTrue(
                    execution.execute_next(
                        self.raw_state,
                        qpos,
                        self.joint_protocol,
                        feedback_captured_at=time.time(),
                    )
                )
                qpos[:6] = target[:6]
                qpos[6] = target[6] * GRIPPER_MAX_M
            self.assertEqual(execution.pending_action_count, 5)
            self.assertEqual(
                len([call for call in piper.calls if call[0] == "JointCtrl"]), 3
            )
            self.assertTrue(worker.in_flight)
        finally:
            policy.release.set()
            deadline = time.monotonic() + 1.0
            while worker.in_flight and time.monotonic() < deadline:
                worker.poll()
                time.sleep(0.001)
            worker.shutdown()

    def test_worker_callable_returns_camera_timestamps_without_control_wait(self):
        worker = AsyncPolicyInference()
        launch, _ = inference_launch(self.raw_state, self.qpos, generation=22)
        release = Event()

        def capture_and_infer():
            release.wait(timeout=1.0)
            return InferenceWorkerResult(
                execution_result(self.joint_chunk(16, 0.2)),
                {"cam_high": 123.0, "cam_wrist": 124.0},
            )

        try:
            started_at = time.monotonic()
            self.assertTrue(worker.launch_callable(capture_and_infer, launch))
            self.assertLess(time.monotonic() - started_at, 0.05)
            self.assertTrue(worker.in_flight)
            self.assertIsNone(worker.poll())
            release.set()
            completion = None
            deadline = time.monotonic() + 1.0
            while completion is None and time.monotonic() < deadline:
                completion = worker.poll()
                time.sleep(0.001)
            self.assertIsNotNone(completion)
            self.assertIsNone(completion.error)
            self.assertEqual(
                completion.launch.image_timestamps,
                {"cam_high": 123.0, "cam_wrist": 124.0},
            )
        finally:
            release.set()
            worker.shutdown()

    def test_180_200_240ms_latency_selects_monotonic_future_target(self):
        actions = self.joint_chunk(20, np.linspace(0.01, 0.20, 20))
        cases = ((0.18, 0.0, 3), (0.20, 0.0, 3), (0.24, 0.0, 4), (0.20, 0.02, 4))
        for latency_s, actuator_delay_s, expected_source_index in cases:
            with self.subTest(
                latency_s=latency_s, actuator_delay_s=actuator_delay_s
            ):
                execution, _ = self.configured_execution(
                    control_hz=20.0, actuator_delay_s=actuator_delay_s
                )
                now = time.time()
                execution.queue_result(
                    execution_result(self.joint_chunk(8, 0.0)),
                    self.raw_state,
                    self.qpos,
                    self.joint_protocol,
                    {"cam_high": now, "cam_wrist": now},
                    0.0,
                )
                execution.last_safe_target = execution.pending_actions[0]
                launch, _ = inference_launch(
                    self.raw_state,
                    self.qpos,
                    generation=3,
                    captured_monotonic=100.0,
                )
                # Simulate the old plan continuing to send commands while the
                # new inference is in flight.  The controller may only skip a
                # prefix that actually progressed after capture.
                execution.executed_plan_command_count = expected_source_index
                self.assertTrue(
                    execution.accept_inference_result(
                        execution_result(actions),
                        launch,
                        self.joint_protocol,
                        arrived_at=launch.captured_at + latency_s,
                        arrived_monotonic=100.0 + latency_s,
                        blend_steps_override=0,
                    )
                )
                self.assertEqual(
                    execution.inference_skip_steps, expected_source_index
                )
                selected = execution.pending_actions[0]
                self.assertEqual(selected.source_index, expected_source_index)
                self.assertAlmostEqual(
                    selected.target_monotonic,
                    100.0 + (expected_source_index + 1) / 20.0,
                )
                self.assertAlmostEqual(
                    selected.absolute_target[0], actions[expected_source_index, 0]
                )


    def test_cold_start_keeps_unexecuted_prefix_and_does_not_blend_pending_rows(self):
        execution, _ = self.configured_execution(control_hz=20.0, blend_steps=4)
        actions = self.joint_chunk(20, np.linspace(0.01, 0.20, 20))
        launch, _ = inference_launch(
            self.raw_state,
            self.qpos,
            generation=41,
            captured_monotonic=100.0,
        )

        self.assertTrue(
            execution.accept_inference_result(
                execution_result(actions),
                launch,
                self.joint_protocol,
                arrived_at=launch.captured_at + 0.24,
                arrived_monotonic=100.24,
            )
        )
        self.assertIsNone(execution.last_safe_target)
        self.assertFalse(execution.hold_active)
        self.assertEqual(execution.inference_old_remaining, 0)
        self.assertEqual(execution.inference_skip_steps, 0)
        self.assertEqual(execution.inference_blend_steps, 0)
        self.assertEqual(execution.pending_actions[0].source_index, 0)

        # A second result before the first command must replace the unexecuted
        # plan, not blend against actions that never reached the robot.
        second_launch, _ = inference_launch(
            self.raw_state,
            self.qpos,
            generation=42,
            captured_monotonic=101.0,
        )
        self.assertTrue(
            execution.accept_inference_result(
                execution_result(actions),
                second_launch,
                self.joint_protocol,
                arrived_at=second_launch.captured_at + 0.24,
                arrived_monotonic=101.24,
            )
        )
        self.assertEqual(execution.inference_old_remaining, 20)
        self.assertEqual(execution.inference_skip_steps, 0)
        self.assertEqual(execution.inference_blend_steps, 0)
        self.assertEqual(execution.pending_actions[0].source_index, 0)
        self.assertEqual(execution.pending_actions[0].generation, 42)

    def test_cold_start_retimes_chunk_and_executes_rows_sequentially(self):
        execution, piper = self.configured_execution(control_hz=20.0)
        actions = self.joint_chunk(20, np.linspace(0.01, 0.20, 20))
        launch, _ = inference_launch(
            self.raw_state,
            self.qpos,
            generation=43,
            captured_monotonic=100.0,
        )
        self.assertTrue(
            execution.accept_inference_result(
                execution_result(actions),
                launch,
                self.joint_protocol,
                arrived_at=launch.captured_at + 0.24,
                arrived_monotonic=100.24,
            )
        )

        self.assertTrue(execution.inference_timeline_resynced)
        self.assertTrue(execution.timeline_resync_active)
        np.testing.assert_allclose(
            [item.target_monotonic for item in execution.pending_actions[:3]],
            [100.29, 100.34, 100.39],
            atol=1e-9,
        )

        for now_monotonic, row_index in ((100.24, 0), (100.29, 1), (100.34, 2)):
            with self.subTest(now_monotonic=now_monotonic):
                with patch(
                    "bimanual_vla.deployment.client.time.monotonic",
                    return_value=now_monotonic,
                ):
                    self.assertTrue(
                        execution.execute_next(
                            self.raw_state,
                            self.qpos,
                            self.joint_protocol,
                            feedback_captured_at=time.time(),
                        )
                    )
                self.assertEqual(execution.last_queued_action_index, row_index)

        joint_call = [call for call in piper.calls if call[0] == "JointCtrl"][-1]
        self.assertEqual(joint_call[1], int(np.rint(actions[2, 0] * RAD_FACTOR)))
        self.assertIsNotNone(execution.last_safe_target)
        self.assertFalse(execution.last_safe_target.hold)

    def test_partial_old_plan_progress_limits_skip_and_retimes_remainder(self):
        execution, _ = self.configured_execution(control_hz=20.0, blend_steps=3)
        old = self.joint_chunk(12, np.linspace(0.0, 0.11, 12))
        now = time.time()
        execution.queue_result(
            execution_result(old),
            self.raw_state,
            self.qpos,
            self.joint_protocol,
            {"cam_high": now, "cam_wrist": now},
            0.0,
        )
        execution.last_safe_target = execution.pending_actions[0]
        launch, _ = inference_launch(
            self.raw_state,
            self.qpos,
            generation=44,
            captured_monotonic=100.0,
            executed_plan_command_count=10,
        )
        # Only two old-plan commands actually reached the robot while wall time
        # advanced by roughly four action periods.
        execution.executed_plan_command_count = 12
        actions = self.joint_chunk(20, np.linspace(0.01, 0.20, 20))

        self.assertTrue(
            execution.accept_inference_result(
                execution_result(actions),
                launch,
                self.joint_protocol,
                arrived_at=launch.captured_at + 0.24,
                arrived_monotonic=100.24,
            )
        )

        self.assertEqual(execution.inference_elapsed_prefix_steps, 4)
        self.assertEqual(execution.inference_progress_steps, 2)
        self.assertEqual(execution.inference_skip_steps, 2)
        self.assertTrue(execution.inference_timeline_resynced)
        self.assertEqual(execution.pending_actions[0].source_index, 2)
        self.assertAlmostEqual(execution.pending_actions[0].target_monotonic, 100.29)
        self.assertAlmostEqual(execution.pending_actions[1].target_monotonic, 100.34)

    def test_control_tick_reselects_closest_future_target_as_time_advances(self):
        execution, piper = self.configured_execution(control_hz=20.0)
        actions = self.joint_chunk(20, np.linspace(0.01, 0.20, 20))
        launch, _ = inference_launch(
            self.raw_state,
            self.qpos,
            generation=31,
            captured_monotonic=100.0,
        )
        self.assertTrue(
            execution.accept_inference_result(
                execution_result(actions),
                launch,
                self.joint_protocol,
                arrived_at=launch.captured_at + 0.01,
                arrived_monotonic=100.01,
            )
        )
        self.assertEqual(execution.pending_actions[0].source_index, 0)

        with patch("bimanual_vla.deployment.client.time.monotonic", return_value=100.01):
            self.assertTrue(
                execution.execute_next(
                    self.raw_state,
                    self.qpos,
                    self.joint_protocol,
                    feedback_captured_at=time.time(),
                )
            )
        self.assertEqual(execution.last_queued_action_index, 0)

        with patch("bimanual_vla.deployment.client.time.monotonic", return_value=100.18):
            self.assertTrue(
                execution.execute_next(
                    self.raw_state,
                    self.qpos,
                    self.joint_protocol,
                    feedback_captured_at=time.time(),
                )
            )
        self.assertEqual(execution.last_queued_action_index, 3)
        self.assertEqual(execution.pending_actions[0].source_index, 4)
        self.assertEqual(execution.dropped_action_count, 2)
        joint_call = [call for call in piper.calls if call[0] == "JointCtrl"][-1]
        self.assertEqual(joint_call[1], int(np.rint(actions[3, 0] * RAD_FACTOR)))

    def test_result_shorter_than_16_rows_is_rejected_without_losing_old_queue(self):
        execution, _ = self.configured_execution()
        old = self.joint_chunk(6, np.linspace(0.01, 0.06, 6))
        now = time.time()
        execution.queue_result(
            execution_result(old),
            self.raw_state,
            self.qpos,
            self.joint_protocol,
            {"cam_high": now, "cam_wrist": now},
            0.01,
        )
        old_targets = [item.absolute_target.copy() for item in execution.pending_actions]
        launch, arrived_at = inference_launch(self.raw_state, self.qpos, generation=4)
        self.assertFalse(
            execution.accept_inference_result(
                execution_result(self.joint_chunk(15, 0.2)),
                launch,
                self.joint_protocol,
                arrived_at=arrived_at,
                arrived_monotonic=time.monotonic(),
            )
        )
        self.assertEqual(execution.pending_action_count, len(old_targets))
        for queued, expected in zip(execution.pending_actions, old_targets):
            np.testing.assert_allclose(queued.absolute_target, expected)
        self.assertIn("requires at least 16", execution.rejected_result["reason"])

    def test_joint_trajectory_switch_blends_four_rows_then_uses_new_rows(self):
        execution, _ = self.configured_execution(blend_steps=4)
        old_first = np.array([0.00, 0.04, 0.08, 0.12, 0.16, 0.20])
        old = self.joint_chunk(len(old_first), old_first)
        now = time.time()
        execution.queue_result(
            execution_result(old),
            self.raw_state,
            self.qpos,
            self.joint_protocol,
            {"cam_high": now, "cam_wrist": now},
            0.01,
        )
        execution.last_safe_target = execution.pending_actions[0]
        new = self.joint_chunk(20, 0.20)
        launch, arrived_at = inference_launch(self.raw_state, self.qpos, generation=5)
        self.assertTrue(
            execution.accept_inference_result(
                execution_result(new),
                launch,
                self.joint_protocol,
                arrived_at=arrived_at,
                arrived_monotonic=time.monotonic(),
            )
        )
        expected = [
            old_first[index] + ((index + 1) / 4.0) * (0.20 - old_first[index])
            for index in range(4)
        ]
        np.testing.assert_allclose(
            [item.absolute_target[0] for item in execution.pending_actions[:4]],
            expected,
        )
        self.assertTrue(all(item.blended for item in execution.pending_actions[:4]))
        self.assertEqual([item.blend_step for item in execution.pending_actions[:4]], [1, 2, 3, 4])
        self.assertFalse(execution.pending_actions[4].blended)
        self.assertAlmostEqual(execution.pending_actions[4].absolute_target[0], 0.20)

    def test_default_three_step_blend_keeps_old_gripper_then_switches(self):
        self.assertEqual(DEFAULT_BLEND_STEPS, 3)
        execution, _ = self.configured_execution(blend_steps=DEFAULT_BLEND_STEPS)
        old = self.joint_chunk(6, 0.0)
        old[:, 6] = 0.2
        now = time.time()
        execution.queue_result(
            execution_result(old),
            self.raw_state,
            self.qpos,
            self.joint_protocol,
            {"cam_high": now, "cam_wrist": now},
            0.01,
        )
        execution.last_safe_target = execution.pending_actions[0]
        new = self.joint_chunk(20, 0.2)
        new[:, 6] = 0.8
        launch, arrived_at = inference_launch(self.raw_state, self.qpos, generation=51)
        self.assertTrue(
            execution.accept_inference_result(
                execution_result(new),
                launch,
                self.joint_protocol,
                arrived_at=arrived_at,
                arrived_monotonic=launch.captured_monotonic,
            )
        )
        np.testing.assert_allclose(
            [target.absolute_target[6] for target in execution.pending_actions[:3]],
            [0.2, 0.2, 0.2],
        )
        self.assertAlmostEqual(execution.pending_actions[3].absolute_target[6], 0.8)

    def test_bimanual_blend_uses_the_same_alpha_for_both_arms(self):
        protocol = validate_policy_metadata(BIMANUAL_JOINT_METADATA, "both", "bimanual")
        pipers = {"left": FakePiper(), "right": FakePiper()}
        execution = ExecutionController(
            pipers,
            execution_args(arm_mode="bimanual", arm_side="both", blend_steps=3),
        )
        execution.configure_protocol(protocol)
        qpos = np.concatenate([self.qpos, self.qpos])

        old_arm = np.array([0.0, 1, -1, 0, 0, 0, 0.5])
        old = np.tile(np.concatenate([old_arm, old_arm]), (6, 1))
        now = time.time()
        execution.queue_result(
            execution_result(old),
            np.concatenate([self.raw_state, self.raw_state]),
            qpos,
            protocol,
            {"cam_high": now, "cam_left_wrist": now, "cam_right_wrist": now},
            0.01,
        )
        execution.last_safe_target = execution.pending_actions[0]
        new_left = old_arm.copy()
        new_right = old_arm.copy()
        new_left[0] = 0.3
        new_right[0] = -0.3
        new = np.tile(np.concatenate([new_left, new_right]), (20, 1))
        launch, arrived_at = inference_launch(
            np.concatenate([self.raw_state, self.raw_state]),
            qpos,
            generation=52,
        )
        self.assertTrue(
            execution.accept_inference_result(
                execution_result(new),
                launch,
                protocol,
                arrived_at=arrived_at,
                arrived_monotonic=launch.captured_monotonic,
            )
        )
        np.testing.assert_allclose(
            [target.absolute_target[0] for target in execution.pending_actions[:3]],
            [0.1, 0.2, 0.3],
        )
        np.testing.assert_allclose(
            [target.absolute_target[7] for target in execution.pending_actions[:3]],
            [-0.1, -0.2, -0.3],
        )

    def test_delivery_rotation_blend_uses_so3_interpolation(self):
        execution, _ = self.configured_execution(self.delivery_protocol, blend_steps=4)
        old = np.zeros((8, 7), dtype=np.float64)
        old[:, 6] = 0.5
        now = time.time()
        execution.queue_result(
            execution_result(old),
            self.raw_state,
            self.qpos,
            self.delivery_protocol,
            {"cam_high": now, "cam_wrist": now},
            0.01,
        )
        execution.last_safe_target = execution.pending_actions[0]
        new = np.zeros((20, 7), dtype=np.float64)
        new[:, 5] = np.pi / 2
        new[:, 6] = 0.5
        launch, arrived_at = inference_launch(self.raw_state, self.qpos, generation=6)
        self.assertTrue(
            execution.accept_inference_result(
                execution_result(new),
                launch,
                self.delivery_protocol,
                arrived_at=arrived_at,
                arrived_monotonic=time.monotonic(),
            )
        )
        angles = [
            Rotation.from_matrix(rotation_from_state(item.absolute_target)).as_euler("zxy")[0]
            for item in execution.pending_actions[:4]
        ]
        np.testing.assert_allclose(angles, np.deg2rad([22.5, 45.0, 67.5, 90.0]), atol=1e-6)

    def test_fully_stale_result_is_rejected_and_old_queue_survives(self):
        execution, _ = self.configured_execution()
        old = self.joint_chunk(6, np.linspace(0.01, 0.06, 6))
        now = time.time()
        execution.queue_result(
            execution_result(old),
            self.raw_state,
            self.qpos,
            self.joint_protocol,
            {"cam_high": now, "cam_wrist": now},
            0.01,
        )
        execution.last_safe_target = execution.pending_actions[0]
        old_targets = [item.absolute_target.copy() for item in execution.pending_actions]
        launch, arrived_at = inference_launch(
            self.raw_state, self.qpos, generation=7, latency_s=1.0
        )
        self.assertFalse(
            execution.accept_inference_result(
                execution_result(self.joint_chunk(16, 0.2)),
                launch,
                self.joint_protocol,
                arrived_at=arrived_at,
                arrived_monotonic=time.monotonic(),
            )
        )
        self.assertEqual(execution.inference_skip_steps, 16)
        self.assertIn("fully stale", execution.rejected_result["reason"])
        for queued, expected in zip(execution.pending_actions, old_targets):
            np.testing.assert_allclose(queued.absolute_target, expected)

    def test_queue_underrun_holds_last_safe_target_without_zero_command(self):
        execution, piper = self.configured_execution()
        target = self.joint_chunk(1, 0.02)
        now = time.time()
        execution.queue_result(
            execution_result(target),
            self.raw_state,
            self.qpos,
            self.joint_protocol,
            {"cam_high": now, "cam_wrist": now},
            0.01,
        )
        self.assertTrue(
            execution.execute_next(
                self.raw_state,
                self.qpos,
                self.joint_protocol,
                feedback_captured_at=time.time(),
            )
        )
        sent = len([call for call in piper.calls if call[0] == "JointCtrl"])
        qpos_after_command = target[0].copy()
        qpos_after_command[6] *= GRIPPER_MAX_M
        self.assertTrue(
            execution.execute_next(
                self.raw_state,
                qpos_after_command,
                self.joint_protocol,
                feedback_captured_at=time.time(),
            )
        )
        joint_calls = [call for call in piper.calls if call[0] == "JointCtrl"]
        self.assertEqual(len(joint_calls), sent + 1)
        self.assertEqual(joint_calls[-1][1:], joint_calls[-2][1:])
        self.assertTrue(any(value != 0 for value in joint_calls[-1][1:]))
        self.assertEqual(execution.state, "holding")
        self.assertTrue(execution.queue_underrun)
        self.assertEqual(execution.queue_underrun_count, 1)
        self.assertIn("queue underrun", execution.blocked_reason)
        telemetry = execution.metadata()["timed_target"]
        self.assertTrue(telemetry["hold"])
        self.assertEqual(telemetry["source_generation"], execution.active_generation)
        self.assertIn("target_monotonic", telemetry)
        self.assertIn("target_age_s", telemetry)

        recovery = self.joint_chunk(16, 0.20)
        launch, arrived_at = inference_launch(
            self.raw_state, qpos_after_command, generation=53
        )
        self.assertTrue(
            execution.accept_inference_result(
                execution_result(recovery),
                launch,
                self.joint_protocol,
                arrived_at=arrived_at,
                arrived_monotonic=launch.captured_monotonic,
            )
        )
        self.assertEqual(execution.inference_blend_steps, 3)
        self.assertTrue(execution.pending_actions[0].blended)
        self.assertFalse(execution.hold_active)

    def test_gripper_endpoint_requires_two_confirmed_steps_and_is_step_limited(self):
        execution, piper = self.configured_execution(
            gripper_lowpass_alpha=1.0,
            gripper_confirm_steps=2,
            max_joint_gripper_step=0.25,
        )
        actions = self.joint_chunk(2, 0.0)
        actions[:, 6] = 1.0
        now = time.time()
        execution.queue_result(
            execution_result(actions),
            self.raw_state,
            self.qpos,
            self.joint_protocol,
            {"cam_high": now, "cam_wrist": now},
            0.01,
        )

        qpos = self.qpos.copy()
        self.assertTrue(
            execution.execute_next(
                self.raw_state,
                qpos,
                self.joint_protocol,
                feedback_captured_at=time.time(),
            )
        )
        first_gripper = [call for call in piper.calls if call[0] == "GripperCtrl"][-1][1]
        self.assertEqual(first_gripper, round(0.5 * GRIPPER_MAX_M * 1_000_000.0))

        self.assertTrue(
            execution.execute_next(
                self.raw_state,
                qpos,
                self.joint_protocol,
                feedback_captured_at=time.time(),
            )
        )
        second_gripper = [call for call in piper.calls if call[0] == "GripperCtrl"][-1][1]
        self.assertEqual(second_gripper, round(0.75 * GRIPPER_MAX_M * 1_000_000.0))
        self.assertGreater(second_gripper, first_gripper)

    def test_legacy_closed_fraction_is_converted_before_gripper_confirmation(self):
        protocol = validate_policy_metadata(LEGACY_DELIVERY_METADATA, "right")
        execution, piper = self.configured_execution(
            protocol,
            gripper_lowpass_alpha=1.0,
            gripper_confirm_steps=2,
            max_gripper_step=0.30,
        )
        actions = np.zeros((2, 7), dtype=np.float64)
        actions[:, 6] = 0.0  # legacy closed fraction 0 means fully open
        now = time.time()
        execution.queue_result(
            execution_result(actions),
            self.raw_state,
            self.qpos,
            protocol,
            {"cam_high": now, "cam_wrist": now},
            0.01,
        )
        for _ in range(2):
            self.assertTrue(
                execution.execute_next(
                    self.raw_state,
                    self.qpos,
                    protocol,
                    feedback_captured_at=time.time(),
                )
            )
        gripper_calls = [call for call in piper.calls if call[0] == "GripperCtrl"]
        self.assertEqual(gripper_calls[0][1], round(0.5 * GRIPPER_MAX_M * 1_000_000.0))
        self.assertEqual(gripper_calls[1][1], round(0.8 * GRIPPER_MAX_M * 1_000_000.0))

    def test_default_schedule_is_4hz_while_control_remains_20hz(self):
        self.assertEqual(DEFAULT_INFERENCE_HZ, 4.0)
        execution, _ = self.configured_execution(hz=4.0, control_hz=20.0)
        self.assertEqual(execution.inference_hz, 4.0)
        self.assertEqual(execution.control_hz, 20.0)
        self.assertEqual(execution.policy_action_hz, 20.0)

        schedule = PeriodicSchedule(DEFAULT_INFERENCE_HZ, next_at=0.0)
        due_at = [tick * 0.05 for tick in range(20) if schedule.due(tick * 0.05)]
        np.testing.assert_allclose(due_at, [0.0, 0.25, 0.50, 0.75], atol=1e-12)
        self.assertAlmostEqual(schedule.period_s, 0.25)

    def test_periodic_inference_coalesces_missed_slots_and_uses_latest_tick(self):
        execution, _ = self.configured_execution(
            hz=4.0, control_hz=20.0, inference_trigger_mode="periodic"
        )
        schedule = PeriodicSchedule(4.0, next_at=0.0)
        self.assertTrue(execution.async_launch_due(schedule, 0.0, in_flight=False))
        schedule.mark_launched(0.0)

        # Three scheduled slots pass while one model request remains in flight.
        for tick in (0.25, 0.50, 0.75):
            self.assertFalse(execution.async_launch_due(schedule, tick, in_flight=True))
        self.assertTrue(schedule.pending_latest)
        self.assertEqual(execution.inference_launch_deferred_count, 3)

        # The next free control tick sends one fresh observation immediately.
        self.assertTrue(execution.async_launch_due(schedule, 0.80, in_flight=False))
        schedule.mark_launched(0.80)
        self.assertFalse(schedule.pending_latest)
        self.assertFalse(execution.async_launch_due(schedule, 1.00, in_flight=False))
        self.assertTrue(execution.async_launch_due(schedule, 1.05, in_flight=False))

    def test_chunk_step_trigger_uses_published_source_index_once_per_generation(self):
        execution, _ = self.configured_execution(
            inference_trigger_mode="chunk_step", inference_trigger_step=10
        )
        _, actions = decode_action_queue(
            self.joint_chunk(20), self.joint_protocol, self.raw_state, self.qpos,
            generation=7, observation_capture_monotonic=100.0, action_hz=20.0,
        )
        schedule = PeriodicSchedule(4.0, next_at=0.0)
        self.assertTrue(execution.async_launch_due(schedule, 0.0))  # first request
        execution.active_generation = 7
        execution.pending_actions = actions[10:]
        execution.last_safe_target = actions[8]
        self.assertFalse(execution.chunk_step_launch_due())
        self.assertFalse(execution.async_launch_due(schedule, 0.10))
        execution.last_safe_target = actions[9]
        self.assertTrue(execution.chunk_step_launch_due())
        self.assertTrue(execution.async_launch_due(schedule, 0.10))
        launch, _ = inference_launch(self.raw_state, self.qpos, generation=8)
        execution.record_inference_launch(launch)
        self.assertFalse(execution.chunk_step_launch_due())
        self.assertFalse(execution.async_launch_due(schedule, 0.20))
        execution.rejected_result = {"generation": 8}
        self.assertTrue(execution.async_launch_due(schedule, 0.25))
        execution.rejected_result = None

        # A replacement may start after skipped rows. Its own source index,
        # rather than the number of rows left in the local queue, governs the
        # next request.
        execution.active_generation = 8
        execution.last_safe_target = replace(actions[9], generation=8)
        self.assertTrue(execution.chunk_step_launch_due())

    def test_chunk_step_must_fit_advertised_horizon(self):
        with self.assertRaisesRegex(ValueError, "trigger step"):
            self.configured_execution(
                inference_trigger_mode="chunk_step", inference_trigger_step=50
            )

    def test_control_rate_must_match_policy_action_rate(self):
        execution = ExecutionController(
            FakePiper(), execution_args(control_hz=10.0, action_hz=None)
        )
        with self.assertRaisesRegex(ValueError, "must match policy_action_hz"):
            execution.configure_protocol(self.joint_protocol)

    def test_tracking_lag_guard_freezes_suffix_and_requires_fresh_observation(self):
        execution, _ = self.configured_execution(
            tracking_lag_threshold_rad=0.05,
            tracking_lag_confirm_cycles=3,
        )
        _, decoded = decode_action_queue(
            self.joint_chunk(3, 0.10),
            self.joint_protocol,
            np.empty(0, dtype=np.float32),
            self.qpos,
            generation=11,
            observation_capture_monotonic=time.monotonic(),
            action_hz=20.0,
        )
        execution.last_safe_target = decoded[0]
        execution.pending_actions = decoded[1:]
        lagging_qpos = self.qpos.copy()
        lagging_qpos[0] = 0.20

        for cycle in range(3):
            execution._pending_feedback_command = {
                "hold": False,
                "generation": 11,
                "command_at": time.time() - 0.05,
                "sides": {
                    "right": {
                        "commanded_joints_rad": np.zeros(6).tolist(),
                        "commanded_gripper_m": float(self.qpos[6]),
                        "pre_ik_eef_target": None,
                    }
                },
            }
            execution._complete_pending_command_feedback(
                np.empty(0, dtype=np.float32),
                lagging_qpos,
                self.joint_protocol,
                feedback_at=time.time(),
            )
            if cycle < 2:
                self.assertFalse(execution.tracking_lag_active)
                self.assertEqual(len(execution.pending_actions), 2)

        self.assertTrue(execution.tracking_lag_active)
        self.assertEqual(execution.tracking_lag_consecutive_cycles, 3)
        self.assertEqual(execution.pending_action_count, 0)
        self.assertTrue(execution.hold_active)
        self.assertIsNone(
            execution.last_command_feedback["sides"]["right"]
            ["next_cycle_feedback"]["eef_state"]
        )
        guard = execution.metadata()["tracking_lag_guard"]
        self.assertTrue(guard["active"])
        self.assertEqual(guard["trigger_generation"], 11)

        barrier = execution.tracking_lag_required_after_monotonic
        assert barrier is not None
        result = execution_result(self.joint_chunk(2, 0.10))
        stale_launch, stale_arrived_at = inference_launch(
            np.empty(0, dtype=np.float32),
            self.qpos,
            generation=12,
            captured_monotonic=barrier - 0.01,
        )
        self.assertFalse(
            execution.accept_inference_result(
                result,
                stale_launch,
                self.joint_protocol,
                arrived_at=stale_arrived_at,
                arrived_monotonic=barrier,
                min_steps_override=1,
                skip_steps_override=0,
                blend_steps_override=0,
            )
        )
        self.assertTrue(execution.tracking_lag_active)
        self.assertIn("post-trigger observation", execution.rejected_result["reason"])

        fresh_launch, fresh_arrived_at = inference_launch(
            np.empty(0, dtype=np.float32),
            self.qpos,
            generation=13,
            captured_monotonic=barrier + 0.01,
        )
        self.assertTrue(
            execution.accept_inference_result(
                result,
                fresh_launch,
                self.joint_protocol,
                arrived_at=fresh_arrived_at,
                arrived_monotonic=barrier + 0.02,
                min_steps_override=1,
                skip_steps_override=0,
                blend_steps_override=0,
            )
        )
        self.assertFalse(execution.tracking_lag_active)
        self.assertEqual(execution.tracking_lag_recovered_generation, 13)
        self.assertEqual(execution.pending_action_count, 2)

    def test_blended_target_cannot_bypass_per_tick_delivery_safety(self):
        execution, piper = self.configured_execution(self.delivery_protocol, blend_steps=4)
        old = np.zeros((8, 7), dtype=np.float64)
        old[:, 6] = 0.5
        now = time.time()
        execution.queue_result(
            execution_result(old),
            self.raw_state,
            self.qpos,
            self.delivery_protocol,
            {"cam_high": now, "cam_wrist": now},
            0.01,
        )
        new = np.zeros((20, 7), dtype=np.float64)
        new[:, 0] = 0.24  # first 1/4 blend row is a 0.06 m live-state step
        new[:, 6] = 0.5
        launch, arrived_at = inference_launch(self.raw_state, self.qpos, generation=8)
        self.assertTrue(
            execution.accept_inference_result(
                execution_result(new),
                launch,
                self.delivery_protocol,
                arrived_at=arrived_at,
                arrived_monotonic=time.monotonic(),
            )
        )
        self.assertTrue(execution.pending_actions[0].blended)
        self.assertFalse(
            execution.execute_next(
                self.raw_state,
                self.qpos,
                self.delivery_protocol,
                feedback_captured_at=time.time(),
            )
        )
        self.assertIn("translation step", execution.blocked_reason)
        self.assertNotIn("EndPoseCtrl", [call[0] for call in piper.calls])

    def test_async_inference_default_keeps_full_accepted_chunk(self):
        execution, _piper = self.configured_execution()
        chunk = self.joint_chunk(50, 0.1)
        launch, arrived_at = inference_launch(self.raw_state, self.qpos, generation=1)
        self.assertTrue(
            execution.accept_inference_result(
                execution_result(chunk),
                launch,
                self.joint_protocol,
                arrived_at=arrived_at,
                arrived_monotonic=time.monotonic(),
            )
        )
        self.assertEqual(execution.pending_action_count, len(chunk))

    def test_sync_inference_truncates_accepted_chunk_to_wait_steps(self):
        execution, _piper = self.configured_execution(
            async_inference=False, sync_wait_steps=5
        )
        self.assertFalse(execution.async_inference)
        self.assertEqual(execution.sync_wait_steps, 5)
        chunk = self.joint_chunk(50, 0.1)
        launch, arrived_at = inference_launch(self.raw_state, self.qpos, generation=1)
        self.assertTrue(
            execution.accept_inference_result(
                execution_result(chunk),
                launch,
                self.joint_protocol,
                arrived_at=arrived_at,
                arrived_monotonic=time.monotonic(),
            )
        )
        self.assertEqual(execution.pending_action_count, 5)

    def test_sync_wait_steps_defaults_and_clamps_to_at_least_one(self):
        execution, _piper = self.configured_execution(sync_wait_steps=0)
        self.assertEqual(execution.sync_wait_steps, 1)

    def test_sync_mode_truncated_chunk_survives_realistic_latency_without_stale_drop(self):
        """Regression test for the concern that a delayed (but truncated) sync
        chunk could be immediately eaten by the execute-time staleness catch-up
        (``_first_future_target_index`` in ``execute_next``). The chunk is
        retimed from ``arrived_monotonic`` on accept (same cold-start path
        exercised by ``test_cold_start_retimes_chunk_and_executes_rows_sequentially``),
        so every truncated row should still execute exactly once, one per
        control tick, with zero rows dropped as stale.
        """
        execution, piper = self.configured_execution(
            control_hz=20.0, async_inference=False, sync_wait_steps=5
        )
        actions = self.joint_chunk(50, np.linspace(0.01, 0.50, 50))
        launch, _ = inference_launch(
            self.raw_state,
            self.qpos,
            generation=1,
            captured_monotonic=100.0,
        )
        # 0.24s of round-trip latency, matching real measured Policy latency.
        self.assertTrue(
            execution.accept_inference_result(
                execution_result(actions),
                launch,
                self.joint_protocol,
                arrived_at=launch.captured_at + 0.24,
                arrived_monotonic=100.24,
            )
        )
        self.assertEqual(execution.pending_action_count, 5)
        self.assertEqual(execution.expired_drop_count, 0)

        for tick, now_monotonic in enumerate((100.24, 100.29, 100.34, 100.39, 100.44)):
            with self.subTest(tick=tick):
                with patch(
                    "bimanual_vla.deployment.client.time.monotonic",
                    return_value=now_monotonic,
                ):
                    self.assertTrue(
                        execution.execute_next(
                            self.raw_state,
                            self.qpos,
                            self.joint_protocol,
                            feedback_captured_at=time.time(),
                        )
                    )
                self.assertEqual(execution.last_queued_action_index, tick)
                self.assertEqual(execution.expired_drop_count, 0)

        self.assertEqual(execution.pending_action_count, 0)

    def test_auto_next_inference_defaults_true_and_reads_from_args(self):
        execution, _piper = self.configured_execution()
        self.assertTrue(execution.async_inference)
        self.assertTrue(execution.auto_next_inference)
        manual, _piper = self.configured_execution(
            async_inference=False, auto_next_inference=False
        )
        self.assertFalse(manual.auto_next_inference)


class ManualInferenceTriggerTest(unittest.TestCase):
    def test_disabled_without_a_path_never_fires(self):
        trigger = ManualInferenceTrigger(None)
        self.assertFalse(trigger.enabled)
        self.assertFalse(trigger.consume())
        self.assertFalse(trigger.consume())

    def test_missing_file_is_treated_as_no_request_yet(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "does-not-exist.txt")
            trigger = ManualInferenceTrigger(path)
            self.assertTrue(trigger.enabled)
            self.assertFalse(trigger.consume())

    def test_each_distinct_value_fires_exactly_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "trigger.txt")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("0")
            trigger = ManualInferenceTrigger(path)

            # The GUI writes an initial sentinel before the subprocess starts;
            # that first value must not itself count as a click.
            self.assertFalse(trigger.consume())
            self.assertFalse(trigger.consume())

            with open(path, "w", encoding="utf-8") as handle:
                handle.write("1727600000.123")
            self.assertTrue(trigger.consume())
            # Repeated polls before the next click must not re-fire.
            self.assertFalse(trigger.consume())
            self.assertFalse(trigger.consume())

            with open(path, "w", encoding="utf-8") as handle:
                handle.write("1727600001.456")
            self.assertTrue(trigger.consume())
            self.assertFalse(trigger.consume())


class ExecutionQueueTest(unittest.TestCase):
    def setUp(self):
        self.raw_state = delivery_state(opening_fraction=0.5)
        self.qpos = np.array([0.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.035])

    def recovery_execution(self, *, exhausted=False, full_solve=False, initial_failure=False):
        from dataclasses import asdict
        from unittest.mock import Mock
        from bimanual_vla.deployment.ik_workers import IKUnreachableError
        protocol = validate_policy_metadata(BIMANUAL_DELIVERY_METADATA, "both", "bimanual")
        pipers = {side: FakePiper() for side in ("left", "right")}
        execution = ExecutionController(pipers, execution_args(
            arm_mode="bimanual", arm_side="both", servo_backend="ruckig", rtc_enabled=True))
        execution.configure_protocol(protocol)
        execution.robot_enabled = set(pipers)
        execution.ik_solver = RecordingContinuousIK()
        solved = execution._solve_delivery_ik(self.qpos[:6], self.raw_state[:3], np.zeros(3), side="right")
        solved.solution_joints_rad[0] = .02
        def solve(requests, **kwargs):
            nonlocal initial_failure
            fraction = requests['right'][1]['recovery_fraction']
            if exhausted or (fraction == 1. and (not full_solve or initial_failure)):
                initial_failure = False
                raise IKUnreachableError('right geometric failure')
            results = {side: dict(asdict(solved), recovery=dict(fraction=fraction,
                xyz_m=self.raw_state[:3].tolist(), rpy_deg=[0., 0., 0.],
                goal_score_before=10., goal_score_after=5., progress=True)) for side in pipers}
            if fraction == 1.:
                for result in results.values():
                    result.pop('recovery')
            return results
        execution.ik_workers = Mock(last_wall_ms=1., solve=Mock(side_effect=solve))
        qpos = np.tile(self.qpos, 2)
        state = np.tile(self.raw_state, 2)
        actions = np.zeros((4, 14))
        actions[:, [6, 13]] = .8  # Must not open either gripper during recovery.
        now = time.time()
        execution.queue_result(execution_result(actions), state, qpos, protocol,
                               {key: now for key in protocol.camera_keys}, .01)
        execution.servo_loop = Mock()
        # These continuation tests model a stationary initial writer. Moving
        # handoff behavior is exercised separately with measured settling.
        execution._recovery_needs_braking = Mock(return_value=False)
        execution._servo_publish_target = Mock(return_value={
            "qpos": qpos.copy(), "sides": {s: {} for s in pipers}, "sequence": 1})
        return execution, protocol, state, qpos

    def test_shrink_recovery_holds_grippers_clears_suffix_and_waits_for_arrival(self):
        execution, protocol, state, qpos = self.recovery_execution()
        self.assertTrue(execution.execute_next(state, qpos, protocol))
        self.assertEqual(execution.state, 'recovering')
        self.assertEqual(execution.pending_actions, [])
        prepared = execution._servo_publish_target.call_args.args[1]
        for side in ('left', 'right'):
            self.assertEqual(prepared[side][1], .035)
            self.assertEqual(execution.last_actuator_command['sides'][side]['ik_recovery']['fraction'], .5)
        target = execution.ik_recovery_target.copy()
        self.assertIsNone(execution.rtc_request_metadata(protocol)['previous_chunk_generation'])
        launch, arrived = inference_launch(state, qpos, generation=50)
        self.assertFalse(execution.accept_inference_result(
            execution_result(np.zeros((4, 14))), launch, protocol,
            arrived_at=arrived, min_steps_override=1))
        self.assertIn('still moving', execution.rejected_result['reason'])
        indices = [i for i in range(14) if i % 7 != 6]
        execution.servo_loop.metrics.return_value = dict(fault=None, paused=False, stopping=False,
            state=dict(position=target[indices], velocity=np.zeros(12), acceleration=np.zeros(12)))
        execution.servo_loop.submit.side_effect = lambda reference, **kw: {'qpos': reference.copy()}
        goal = execution.eef_goal_action
        far_state = state.copy()
        far_state[0] += .02
        # Planner arrival alone is insufficient: measured joints must arrive too.
        execution._advance_ik_recovery(qpos, time.monotonic(), raw_delivery_state=far_state, protocol=protocol)
        self.assertIsNotNone(execution.ik_recovery_target)
        # Reaching the intermediate reference still cannot release the grippers.
        execution._advance_ik_recovery(target, time.monotonic(), raw_delivery_state=far_state, protocol=protocol)
        self.assertIs(execution.eef_goal_action, goal)
        self.assertEqual(execution.eef_goal_step_count, 2)
        np.testing.assert_array_equal(execution.servo_loop.submit.call_args.args[0][[6, 13]], [.035, .035])
        requests = execution.ik_workers.solve.call_args.args[0]
        np.testing.assert_array_equal(requests['left'][1]['progress_goal'][0], goal.absolute_target[:3])
        self.assertTrue(requests['right'][1]['hold_position'])
        self.assertFalse(requests['left'][1]['hold_position'])
        # Only original-goal feedback permits filtering/ramping the opening.
        feedback = target.copy()
        for _ in range(30):
            execution._advance_ik_recovery(feedback, time.monotonic(), raw_delivery_state=state, protocol=protocol)
            feedback = execution.servo_loop.submit.call_args.args[0].copy()
            if execution.ik_recovery_target is None:
                break
        self.assertIsNone(execution.ik_recovery_target)
        self.assertIsNone(execution.eef_goal_action)
        np.testing.assert_allclose(feedback[[6, 13]], [.056, .056], atol=.0005)
        self.assertTrue(execution.servo_loop.submit.call_args.kwargs['context']['eef_goal'])
        barrier = execution.ik_recovery_barrier
        actions = np.zeros((4, 14))
        actions[:, [6, 13]] = .5
        for offset, accepted in ((-.01, False), (.01, True)):
            launch, arrived = inference_launch(state, target, generation=51,
                captured_monotonic=barrier+offset)
            self.assertEqual(execution.accept_inference_result(execution_result(actions), launch,
                protocol, arrived_at=arrived, arrived_monotonic=barrier+.02,
                min_steps_override=1, skip_steps_override=0, blend_steps_override=0), accepted)
        self.assertFalse(execution.ik_recovery_prefix_reset)

    def test_moving_recovery_brakes_then_resolves_from_fresh_settled_feedback(self):
        from unittest.mock import Mock
        execution, protocol, raw, qpos = self.recovery_execution()
        execution._recovery_needs_braking.return_value = True
        indices = [i for i in range(14) if i % 7 != 6]
        execution.servo_loop.metrics.return_value = dict(state=dict(position=qpos[indices]))
        stamp = [100.]
        for piper in execution.pipers.values():
            piper.GetArmJointMsgs = Mock(side_effect=lambda: SimpleNamespace(time_stamp=stamp[0]))
        self.assertTrue(execution.execute_next(raw, qpos, protocol))
        self.assertTrue(execution.ik_recovery_braking)
        self.assertTrue(execution._servo_publish_target.call_args.kwargs['hold'])
        for i, side in enumerate(('left', 'right')):
            np.testing.assert_array_equal(execution._servo_publish_target.call_args.args[1][side][0], qpos[i*7:i*7+6])
        self.assertEqual(execution.pending_action_count, 0)
        self.assertIsNone(execution.rtc_request_metadata(protocol)['previous_chunk_generation'])
        calls = execution.ik_workers.solve.call_count
        indices = [i for i in range(14) if i % 7 != 6]
        measured = qpos.copy(); measured[0] = .04
        state = dict(position=measured[indices].copy(), velocity=np.ones(12)*.3,
                     acceleration=np.ones(12))
        execution.servo_loop.metrics.return_value = dict(fault=None, paused=False, stopping=False, state=state)
        started = execution.ik_recovery_started
        far = raw.copy(); far[0] += .03
        def tick(dt, *, fresh=True):
            if fresh:
                stamp[0] = 100.+dt
            execution._advance_ik_recovery(measured.copy(), started+dt,
                raw_delivery_state=far, protocol=protocol, feedback_at=100.+dt)
        tick(.03)
        state['velocity'][:] = 0.; state['acceleration'][:] = 0.
        # A stationary planner with lagging feedback cannot authorize handoff.
        state['position'][0] += .04
        tick(.07); tick(.11)
        self.assertTrue(execution.ik_recovery_braking)
        state['position'][:] = measured[indices]
        tick(.15)
        # Wall clock advancing with frozen encoder timestamps is not settling.
        tick(.4, fresh=False)
        self.assertTrue(execution.ik_recovery_braking)
        execution.servo_loop.submit.assert_not_called()
        self.assertEqual(execution.ik_workers.solve.call_count, calls)
        execution.servo_loop.submit.side_effect = lambda target, **kw: {'qpos': target.copy()}
        for dt in (.45, .49, .53, .57, .61):
            tick(dt)
            if not execution.ik_recovery_braking:
                break
        self.assertFalse(execution.ik_recovery_braking)
        requests = execution.ik_workers.solve.call_args.args[0]
        np.testing.assert_array_equal(requests['left'][0][0], measured[:6])
        self.assertIsNone(requests['left'][1]['initial_joints_rad'])
        for call in execution.servo_loop.submit.call_args_list:
            np.testing.assert_array_equal(call.args[0][[6, 13]], [.035, .035])

    def test_recovery_retains_fast_sent_command_tracking_guard(self):
        execution, protocol, raw, qpos = self.recovery_execution()
        execution.execute_next(raw, qpos, protocol)
        indices = [i for i in range(14) if i % 7 != 6]
        sent = qpos[indices].copy(); sent[0] += .12
        execution.servo_loop.metrics.return_value = dict(fault=None, paused=False, stopping=False,
            state=dict(position=sent, velocity=np.ones(12)*.2, acceleration=np.zeros(12)))
        execution.servo_loop.submit.side_effect = lambda target, **kw: {'qpos': target.copy()}
        started = execution.ik_recovery_started
        for dt in (.03, .03, .03, .06):
            execution._advance_ik_recovery(qpos, started+dt, raw_delivery_state=raw, protocol=protocol)
        self.assertEqual(execution._recovery_tracking_cycles, 2)
        self.assertIsNone(execution.ik_recovery_fault)
        execution._advance_ik_recovery(qpos, started+.09, raw_delivery_state=raw, protocol=protocol)
        self.assertIn('sent-command tracking lag', execution.ik_recovery_fault)
        execution.servo_loop.hold.assert_called()
        self.assertIsNone(execution.ik_recovery_target)

    def test_shrink_recovery_exhaustion_holds_for_reinference_without_partial_publication(self):
        execution, protocol, state, qpos = self.recovery_execution(exhausted=True)
        self.assertFalse(execution.execute_next(state, qpos, protocol))
        execution._servo_publish_target.assert_not_called()
        self.assertEqual(execution.ik_workers.solve.call_count, 3)
        self.assertEqual(execution.pending_actions, [])
        # An unreachable goal is abandoned: hold, then a post-settle observation.
        self.assertIsNone(execution.ik_recovery_fault)
        self.assertTrue(execution.tracking_lag_active)
        self.assertIn('unreachable goal abandoned (1/2)', execution.blocked_reason)
        schedule = PeriodicSchedule(2., next_at=0.)
        self.assertFalse(execution.async_launch_due(schedule, time.monotonic()))
        launch, arrived = inference_launch(state, qpos, generation=50)
        self.assertFalse(execution.accept_inference_result(
            execution_result(np.zeros((4, 14))), launch, protocol,
            arrived_at=arrived, min_steps_override=1))

    def test_repeated_unreachable_goals_latch_stop(self):
        execution, protocol, state, qpos = self.recovery_execution(exhausted=True)
        self.assertFalse(execution._abandon_unreachable_goal('first'))
        self.assertFalse(execution._abandon_unreachable_goal('second'))
        self.assertIsNone(execution.ik_recovery_fault)
        execution._abandon_unreachable_goal('third')
        self.assertIn('3 consecutive unreachable goals; stop and restart', execution.ik_recovery_fault)
        self.assertEqual(execution.state, 'blocked')

    def test_full_ik_gripper_transition_keeps_continuous_queue(self):
        execution, protocol, state, qpos = self.recovery_execution()
        execution.gripper_endpoint_filter = False
        execution.rtc_enabled = True
        sent_openings = []
        def publish(current, prepared, sides, **kwargs):
            sent_openings.extend(prepared[side][1] for side in sides)
            return {"qpos": qpos.copy(), "sides": {s: {} for s in sides}, "sequence": 1}
        execution._servo_publish_target.side_effect = publish
        solve = execution.ik_workers.solve.side_effect
        def full_solve(requests, **kw):
            result = solve({side: (args, dict(options, recovery_fraction=.5))
                            for side, (args, options) in requests.items()}, **kw)
            for value in result.values():
                value.pop('recovery')
            return result
        execution.ik_workers.solve.side_effect = full_solve
        self.assertTrue(execution.execute_next(state, qpos, protocol))
        self.assertIsNone(execution.last_ik_recovery)
        self.assertIsNone(execution.eef_goal_action)
        self.assertIsNone(execution.ik_recovery_target)
        self.assertGreater(execution.pending_action_count, 0)
        self.assertFalse(execution.ik_recovery_prefix_reset)
        self.assertTrue(all(opening > .035 for opening in sent_openings))

    def test_real_ik_continues_multiple_local_steps_to_original_goal(self):
        self._check_real_ik_goal_continuation(smoothing=False)

    def test_rtc_projected_targets_and_grippers_do_not_stop_each_row(self):
        execution, protocol, state, qpos = self.recovery_execution(full_solve=True)
        execution.rtc_enabled = True
        execution.args.pose_trajectory = True
        execution.gripper_endpoint_filter = False
        execution.args.ik_projection_translation_m = .008
        for index, row in enumerate(execution.pending_actions):
            goal = row.absolute_target.copy()
            goal[[0, 10]] += .02
            execution.pending_actions[index] = replace(row, absolute_target=goal)
        rows = list(execution.pending_actions)
        for row in rows:
            with patch('bimanual_vla.deployment.client.time.monotonic', return_value=row.target_monotonic):
                self.assertTrue(execution.execute_next(state, qpos, protocol))
            self.assertFalse(execution.tracking_lag_active)
            self.assertIsNone(execution.eef_goal_action)
            self.assertFalse(execution.ik_recovery_prefix_reset)
            self.assertEqual(execution.last_safe_target.source_index, row.source_index)
            self.assertFalse(execution._pose_trajectories)
            for side in ('left', 'right'):
                trace = execution.last_actuator_command['sides'][side]
                self.assertTrue(trace['pre_ik_eef_target']['projected_for_local_ik'])
                self.assertEqual(trace['pose_trajectory_bypass_reason'], 'rtc_continuous_tracking')
                self.assertNotIn('original_goal_retained', trace)
        execution.servo_loop.hold.assert_not_called()

    def test_tracking_guard_detects_policy_lag_even_when_sent_joints_track(self):
        for error_kind in ('policy_position', 'policy_rotation'):
            with self.subTest(error_kind=error_kind):
                execution, protocol, state, qpos = self.recovery_execution(full_solve=True)
                execution.args.pose_trajectory = True
                self.assertTrue(execution.execute_next(state, qpos, protocol))
                trace = execution.last_actuator_command
                for side in ('left', 'right'):
                    issued = trace['sides'][side]
                    issued['commanded_joints_rad'] = qpos[:6].tolist()
                    issued['full_ik_solution_joints_rad'] = qpos[:6].copy()
                    target = state[:10].copy()
                    if error_kind == 'policy_position':
                        target[0] += .06
                    else:
                        target[3:9] = matrix_to_rotation6d(Rotation.from_euler('z', .25).as_matrix())
                    issued['policy_eef_target'] = target
                for tick in range(11):
                    execution._pending_feedback_command = trace
                    execution._complete_pending_command_feedback(state, qpos, protocol, feedback_at=100.+tick*.05)
                    if tick < 10:
                        self.assertFalse(execution.tracking_lag_active)
                        self.assertGreater(execution.pending_action_count, 0)
                self.assertTrue(execution.tracking_lag_active)
                self.assertEqual(execution.pending_action_count, 0)
                execution.servo_loop.hold.assert_called_once()
                self.assertIsNone(execution.tracking_lag_required_after_monotonic)
                self.assertIsNone(execution.rtc_request_metadata(protocol)['previous_chunk_generation'])
                self.assertFalse(execution.async_launch_due(PeriodicSchedule(2., next_at=0.), time.monotonic()))
                self.assertAlmostEqual(execution.last_command_feedback['max_joint_abs_error_rad'], 0.)

                # Braking/feedback convergence is required before new inference.
                joints = np.delete(qpos, [6, 13])
                metrics = dict(fault=None, paused=False, stopping=False,
                    state=dict(position=joints, velocity=np.ones(12)*.01, acceleration=np.zeros(12)))
                execution.servo_loop.metrics.return_value = metrics
                sent_count = execution._servo_publish_target.call_count
                self.assertFalse(execution.execute_next(state, qpos, protocol))
                self.assertEqual(execution._servo_publish_target.call_count, sent_count)
                # Independent fake clock for the explicit settling sequence.
                execution.tracking_lag_settle_feedback_at = None
                execution._update_tracking_lag_settle(qpos, 200., feedback_at=100.15)
                self.assertIsNone(execution.tracking_lag_required_after_monotonic)
                result = execution_result(np.tile(np.array([0.]*6+[.5]+[0.]*6+[.5]), (4, 1)))
                launch, arrived = inference_launch(state, qpos, generation=50, captured_monotonic=200.01)
                self.assertFalse(execution.accept_inference_result(result, launch, protocol,
                    arrived_at=arrived, arrived_monotonic=200.02,
                    min_steps_override=1, skip_steps_override=0, blend_steps_override=0))
                self.assertIn('still settling', execution.rejected_result['reason'])
                metrics['state']['velocity'][:] = 0.
                for _ in range(4):
                    execution._update_tracking_lag_settle(qpos, 200.01, feedback_at=100.15)
                self.assertIsNone(execution.tracking_lag_required_after_monotonic)
                for tick in range(1, 4):
                    execution._update_tracking_lag_settle(qpos, 200.+tick*.05, feedback_at=100.15+tick*.05)
                barrier = execution.tracking_lag_required_after_monotonic
                self.assertIsNotNone(barrier)
                for offset, accepted in ((-.01, False), (.01, True)):
                    launch, arrived = inference_launch(state, qpos, generation=51, captured_monotonic=barrier+offset)
                    self.assertEqual(execution.accept_inference_result(result, launch, protocol,
                        arrived_at=arrived, arrived_monotonic=barrier+.02,
                        min_steps_override=1, skip_steps_override=0, blend_steps_override=0), accepted)
                self.assertFalse(execution.tracking_lag_active)

    def test_transient_or_duplicate_feedback_does_not_trigger_recovery(self):
        execution, protocol, state, qpos = self.recovery_execution(full_solve=True)
        self.assertTrue(execution.execute_next(state, qpos, protocol))
        trace = execution.last_actuator_command
        for tick, lag in enumerate((.2, .2, 0., .2, 0.)):
            for side in ('left', 'right'):
                trace['sides'][side]['full_ik_solution_joints_rad'] = qpos[:6] + lag
            for repeat in range(3):
                execution._pending_feedback_command = trace
                execution._complete_pending_command_feedback(state, qpos, protocol, feedback_at=100.+tick*.05)
            self.assertFalse(execution.tracking_lag_active)
        self.assertEqual(execution.tracking_lag_consecutive_cycles, 0)
        self.assertGreater(execution.pending_action_count, 0)
        execution.servo_loop.hold.assert_not_called()

    def test_planner_acceleration_lag_does_not_repeatedly_brake(self):
        execution, protocol, state, qpos = self.recovery_execution(full_solve=True)
        self.assertTrue(execution.execute_next(state, qpos, protocol))
        trace = execution.last_actuator_command
        # A persistent unsent IK difference alone must not stop a robot whose
        # sent joints AND task-space pose track, even across chunk changes.
        for tick in range(24):
            lag = .30
            trace['generation'] = tick // 3
            for side in ('left', 'right'):
                issued = trace['sides'][side]
                issued['commanded_joints_rad'] = qpos[:6].tolist()
                issued['full_ik_solution_joints_rad'] = qpos[:6] + lag
                issued['policy_eef_target'] = state[:10].copy()
            execution._pending_feedback_command = trace
            execution._complete_pending_command_feedback(state, qpos, protocol, feedback_at=100.+tick*.05)
            self.assertFalse(execution.tracking_lag_active)
            self.assertAlmostEqual(execution.last_command_feedback['reference_joint_error_rad'], .3)
            self.assertAlmostEqual(execution.last_command_feedback['tracking_guard_joint_error_rad'], 0.)
        execution.servo_loop.hold.assert_not_called()

    def test_reference_lag_evidence_requires_fresh_continuous_feedback(self):
        execution, protocol, state, qpos = self.recovery_execution(full_solve=True)
        self.assertTrue(execution.execute_next(state, qpos, protocol))
        trace = execution.last_actuator_command
        for side in ('left', 'right'):
            trace['sides'][side]['commanded_joints_rad'] = qpos[:6].tolist()
            trace['sides'][side]['full_ik_solution_joints_rad'] = qpos[:6] + .3
            trace['sides'][side]['policy_eef_target'] = state[:10].copy()
            trace['sides'][side]['policy_eef_target'][0] += .06
        for stamp in (100., 100.05, 100.1, 100.1, 101., 101., 101.05, 101.1):
            execution._pending_feedback_command = trace
            execution._complete_pending_command_feedback(state, qpos, protocol, feedback_at=stamp)
            self.assertFalse(execution.tracking_lag_active)
        self.assertEqual(execution.tracking_reference_lag_cycles, 3)
        self.assertAlmostEqual(execution.tracking_reference_lag_since, 101.)

    def test_sent_tracking_fault_still_fast_during_reference_grace(self):
        execution, protocol, state, qpos = self.recovery_execution(full_solve=True)
        self.assertTrue(execution.execute_next(state, qpos, protocol))
        trace = execution.last_actuator_command
        for side in ('left', 'right'):
            trace['sides'][side]['commanded_joints_rad'] = qpos[:6] + .2
            trace['sides'][side]['full_ik_solution_joints_rad'] = qpos[:6] + .3
        for tick in range(3):
            execution._pending_feedback_command = trace
            execution._complete_pending_command_feedback(state, qpos, protocol, feedback_at=100.+tick*.05)
        self.assertTrue(execution.tracking_lag_active)
        self.assertIn('source=sent_joint', execution.blocked_reason)
        self.assertLess(execution.last_command_feedback['tracking_lag_evidence']['reference_duration_s'], .5)
        execution.servo_loop.hold.assert_called_once()

    def test_normal_local_projection_cannot_hide_original_workspace_violation(self):
        execution, protocol, state, qpos = self.recovery_execution(full_solve=True)
        execution.args.max_translation_step_m = .008
        for index, row in enumerate(execution.pending_actions):
            goal = row.absolute_target.copy()
            goal[0] = float(execution.args.workspace_x[1]) + .01
            execution.pending_actions[index] = replace(row, absolute_target=goal)
        self.assertFalse(execution.execute_next(state, qpos, protocol))
        execution._servo_publish_target.assert_not_called()
        self.assertIn('workspace', execution.blocked_reason)

    def test_real_ik_smoothed_goal_retains_reference_state_until_arrival(self):
        self._check_real_ik_goal_continuation(smoothing=True)

    def _check_real_ik_goal_continuation(self, *, smoothing):
        from bimanual_vla.deployment.ik_workers import solve_ik_request
        execution, protocol, _, _ = self.recovery_execution()
        execution.args.pose_trajectory = smoothing
        execution.control_hz = 30.
        solver = PiperContinuousIK()
        q = np.array([.2, 1., -1., .1, .2, -.1])
        goal_q = q + [.25, .06, -.04, .06, .04, .02]
        xyz, rot = solver.pose(goal_q)
        goal = np.tile(delivery_state(xyz, rot, .8), 2)
        execution.pending_actions = [replace(row, absolute_target=goal.copy())
                                     for row in execution.pending_actions]
        execution.args.max_translation_step_m = .008
        execution.args.workspace_x = execution.args.workspace_y = execution.args.workspace_z = None
        initial_failure = True
        def solve(requests, **kw):
            nonlocal initial_failure
            if initial_failure:
                from bimanual_vla.deployment.ik_workers import IKUnreachableError
                initial_failure = False
                raise IKUnreachableError('exercise real half-step recovery')
            return {side: solve_ik_request(solver, args, options)
                    for side, (args, options) in requests.items()}
        execution.ik_workers.solve.side_effect = solve
        feedback = np.tile(np.append(q, .035), 2)
        def observation():
            return np.concatenate([delivery_state(*solver.pose(feedback[i:i+6]), feedback[i+6]/.07)
                                   for i in (0, 7)])
        state = observation()
        self.assertTrue(execution.execute_next(state, feedback, protocol))
        retained = execution.eef_goal_action
        self.assertIsNotNone(retained)
        shapers = dict(execution._pose_trajectories)
        published = []
        def submit(reference, **kw):
            # Ideal actuator, real numerical IK/FK. No hardware transport.
            feedback[:] = reference
            published.append(reference.copy())
            return {'qpos': reference.copy()}
        execution.servo_loop.submit.side_effect = submit
        indices = [i for i in range(14) if i % 7 != 6]
        started = execution.ik_recovery_started
        for tick in range(1, 61):
            feedback[:] = execution.ik_recovery_target
            execution.servo_loop.metrics.return_value = dict(fault=None, paused=False, stopping=False,
                state=dict(position=feedback[indices].copy(), velocity=np.zeros(12), acceleration=np.zeros(12)))
            raw = observation()
            before = len(published)
            arrived = all(v['arrived'] for v in execution._eef_arrival_errors(raw, goal, ('left', 'right')).values())
            now = started + tick/30.
            with patch('bimanual_vla.deployment.client.time.monotonic', return_value=now):
                execution._advance_ik_recovery(feedback.copy(), now, raw_delivery_state=raw, protocol=protocol)
            self.assertFalse(execution.ik_recovery_fault, execution.ik_recovery_fault)
            if smoothing:
                for side, shaper in shapers.items():
                    self.assertIs(execution._pose_trajectories[side], shaper)
                if not shapers:
                    shapers = dict(execution._pose_trajectories)
            if not arrived:
                for reference in published[before:]:
                    np.testing.assert_array_equal(reference[[6, 13]], [.035, .035])
            if execution.ik_recovery_target is None:
                break
            self.assertIs(execution.eef_goal_action, retained)
        self.assertIsNone(execution.ik_recovery_target)
        self.assertGreater(execution.eef_goal_step_count, 2)
        self.assertTrue(all(v['arrived'] for v in execution._eef_arrival_errors(observation(), goal, ('left', 'right')).values()))
        np.testing.assert_allclose(feedback[[6, 13]], [.056, .056], atol=.0005)

    def test_smoothed_goal_updates_while_joint_reference_is_still_moving(self):
        execution, protocol, state, qpos = self.recovery_execution(full_solve=True, initial_failure=True)
        execution.args.pose_trajectory = True
        for index, row in enumerate(execution.pending_actions):
            goal = row.absolute_target.copy()
            goal[[0, 10]] += .02
            execution.pending_actions[index] = replace(row, absolute_target=goal)
        self.assertTrue(execution.execute_next(state, qpos, protocol))
        self._settle_first_shrunk_step(execution, protocol, state)
        shapers = dict(execution._pose_trajectories)
        target = execution.ik_recovery_target.copy()
        indices = [i for i in range(14) if i % 7 != 6]
        execution.servo_loop.metrics.return_value = dict(fault=None, paused=False, stopping=False,
            state=dict(position=qpos[indices], velocity=np.full(12, .01), acceleration=np.zeros(12)))
        count = execution.ik_workers.solve.call_count
        now = execution.ik_recovery_started + 2/30
        with patch('bimanual_vla.deployment.client.time.monotonic', return_value=now):
            execution._advance_ik_recovery(qpos, now, raw_delivery_state=state, protocol=protocol)
        self.assertEqual(execution.ik_workers.solve.call_count, count+1)
        for side, shaper in shapers.items():
            self.assertIs(execution._pose_trajectories[side], shaper)
            self.assertEqual(execution.eef_goal_pose_metrics[side]['algorithm'], 'stopping_distance_reference_v2')
        np.testing.assert_array_equal(execution.ik_recovery_target[[6, 13]], target[[6, 13]])

    def test_smoothed_recovery_reanchors_only_after_planner_and_feedback_settle(self):
        execution, protocol, state, qpos = self.recovery_execution()
        execution.args.pose_trajectory = True
        self.assertTrue(execution.execute_next(state, qpos, protocol))
        self.assertTrue(execution.eef_goal_pose_reset_pending)
        target = execution.ik_recovery_target.copy()
        indices = [i for i in range(14) if i % 7 != 6]
        count = execution.ik_workers.solve.call_count
        now = execution.ik_recovery_started + 1/30
        for velocity, measured in ((.01, target), (0., qpos)):
            execution.servo_loop.metrics.return_value = dict(fault=None, paused=False, stopping=False,
                state=dict(position=target[indices], velocity=np.full(12, velocity), acceleration=np.zeros(12)))
            with patch('bimanual_vla.deployment.client.time.monotonic', return_value=now):
                execution._advance_ik_recovery(measured, now, raw_delivery_state=state, protocol=protocol)
            self.assertEqual(execution.ik_workers.solve.call_count, count)
            self.assertTrue(execution.eef_goal_pose_reset_pending)
            self.assertFalse(execution.eef_goal_releasing)
        # The next solve succeeds without shrinking; fresh reference state is
        # created only after both measured joints and the planner have stopped.
        old_solve = execution.ik_workers.solve.side_effect
        def full_solve(requests, **kwargs):
            results = old_solve({s: (args, dict(kw, recovery_fraction=.5))
                                 for s, (args, kw) in requests.items()})
            for result in results.values():
                result.pop('recovery')
            return results
        execution.ik_workers.solve.side_effect = full_solve
        with patch('bimanual_vla.deployment.client.time.monotonic', return_value=now):
            execution._advance_ik_recovery(target, now, raw_delivery_state=state, protocol=protocol)
        self.assertEqual(execution.ik_workers.solve.call_count, count+1)
        self.assertFalse(execution.eef_goal_pose_reset_pending)
        self.assertEqual(set(execution._pose_trajectories), {'left', 'right'})
        np.testing.assert_array_equal(execution.ik_recovery_target[[6, 13]], target[[6, 13]])

    def test_measured_arrival_does_not_release_grippers_with_moving_pose_reference(self):
        execution, protocol, state, qpos = self.recovery_execution(full_solve=True, initial_failure=True)
        execution.args.pose_trajectory = True
        self.assertTrue(execution.execute_next(state, qpos, protocol))
        self._settle_first_shrunk_step(execution, protocol, state)
        target = execution.ik_recovery_target.copy()
        indices = [i for i in range(14) if i % 7 != 6]
        execution.servo_loop.metrics.return_value = dict(fault=None, paused=False, stopping=False,
            state=dict(position=target[indices], velocity=np.zeros(12), acceleration=np.zeros(12)))
        for shaper in execution._pose_trajectories.values():
            shaper.linear_velocity[:] = [.01, 0., 0.]
        now = execution.ik_recovery_started + 2/30
        with patch('bimanual_vla.deployment.client.time.monotonic', return_value=now):
            execution._advance_ik_recovery(target, now, raw_delivery_state=state, protocol=protocol)
        self.assertTrue(all(value['arrived'] for value in execution.eef_goal_errors.values()))
        self.assertFalse(execution.eef_goal_releasing)
        self.assertIsNotNone(execution.eef_goal_action)
        np.testing.assert_array_equal(execution.ik_recovery_target[[6, 13]], target[[6, 13]])

    def _settle_first_shrunk_step(self, execution, protocol, state):
        target = execution.ik_recovery_target.copy()
        indices = [i for i in range(14) if i % 7 != 6]
        execution.servo_loop.metrics.return_value = dict(fault=None, paused=False, stopping=False,
            state=dict(position=target[indices], velocity=np.zeros(12), acceleration=np.zeros(12)))
        now = execution.ik_recovery_started + 1/30
        with patch('bimanual_vla.deployment.client.time.monotonic', return_value=now):
            execution._advance_ik_recovery(target, now, raw_delivery_state=state, protocol=protocol)
        self.assertFalse(execution.eef_goal_pose_reset_pending)

    def test_eef_lookahead_disabled_even_with_old_saved_setting(self):
        for metadata, mode, side, expected in ((BIMANUAL_DELIVERY_METADATA, 'bimanual', 'both', 0),
                                               (JOINT_METADATA, 'single', 'right', 30)):
            execution = ExecutionController(FakePiper(), execution_args(
                servo_backend='ruckig', gripper_open_lookahead_steps=30))
            execution.configure_protocol(validate_policy_metadata(metadata, side, mode))
            self.assertEqual(execution.gripper_open_lookahead_steps, expected)

    def test_shrink_recovery_approach_timeout_cancels_target_and_holds_for_reinference(self):
        execution, protocol, state, qpos = self.recovery_execution()
        self.assertTrue(execution.execute_next(state, qpos, protocol))
        self.assertFalse(execution.ik_recovery_braking)
        execution.servo_loop.metrics.return_value = dict(fault=None, paused=False, stopping=False)
        execution._advance_ik_recovery(qpos, execution.ik_recovery_started + 2.01,
                                      raw_delivery_state=state, protocol=protocol)
        self.assertIsNone(execution.ik_recovery_target)
        self.assertIsNone(execution.ik_recovery_fault)
        self.assertTrue(execution.tracking_lag_active)
        self.assertIn('not reached within 2s', execution.blocked_reason)
        execution.servo_loop.hold.assert_called_once()

    def test_shrink_recovery_braking_timeout_still_latches(self):
        execution, protocol, state, qpos = self.recovery_execution()
        self.assertTrue(execution.execute_next(state, qpos, protocol))
        execution.ik_recovery_braking = True
        execution.servo_loop.metrics.return_value = dict(fault=None, paused=False, stopping=False)
        execution._advance_ik_recovery(qpos, execution.ik_recovery_started + 2.01,
                                      raw_delivery_state=state, protocol=protocol)
        self.assertIsNone(execution.ik_recovery_target)
        self.assertEqual(execution.state, 'blocked')
        self.assertIn('did not settle', execution.ik_recovery_fault)
        self.assertIn('phase=braking', execution.ik_recovery_fault)

    def test_pose_drift_during_gripper_release_brakes_without_reopening(self):
        execution, protocol, state, qpos = self.recovery_execution()
        self.assertTrue(execution.execute_next(state, qpos, protocol))
        target = execution.ik_recovery_target.copy()
        indices = [i for i in range(14) if i % 7 != 6]
        execution.servo_loop.metrics.return_value = dict(fault=None, paused=False, stopping=False,
            state=dict(position=target[indices], velocity=np.zeros(12), acceleration=np.zeros(12)))
        # Writer has not finished the opening ramp yet.
        execution.servo_loop.submit.return_value = {'qpos': qpos.copy()}
        execution._advance_ik_recovery(target, time.monotonic(), raw_delivery_state=state, protocol=protocol)
        self.assertTrue(execution.eef_goal_releasing)
        count = execution.servo_loop.submit.call_count
        drifted = state.copy()
        drifted[0] += .02
        execution._advance_ik_recovery(target, time.monotonic(), raw_delivery_state=drifted, protocol=protocol)
        self.assertEqual(execution.servo_loop.submit.call_count, count)
        self.assertIsNone(execution.ik_recovery_target)
        self.assertIn('pose drifted', execution.ik_recovery_fault)
        execution.servo_loop.hold.assert_called_once()

    def test_j5_hold_within_driver_limits_is_not_rejected_by_rounded_sdk_default(self):
        from bimanual_vla.deployment.servo import RuckigJointPlanner, ServoConfig
        piper = FakePiper()
        piper._vla_joint_limits = np.deg2rad([
            [-150, 150], [0, 180], [-170, 0], [-100, 100], [-70, 70], [-180, 180]])
        execution = ExecutionController(piper, execution_args())
        qpos = self.qpos.copy()
        qpos[4] = 1.221381426  # Exact feedback from the failed 10:09 run.
        qpos[5] = np.deg2rad(150)
        lower, upper = execution._trajectory_limits(qpos)
        planner = RuckigJointPlanner(qpos[:6], lower[:6], upper[:6], ServoConfig())
        planner.retarget(qpos[:6])
        np.testing.assert_allclose(planner.target, qpos[:6])

    def test_hardware_fault_discards_even_populated_queue_without_masking_fault(self):
        for count in (0, 3):
            with self.subTest(count=count):
                execution = ExecutionController(FakePiper(), execution_args())
                execution.pending_actions = [object()] * count
                execution.queued_action_index = 0
                execution.discard_pending_actions("right CAN transmit failed", kind="hardware_fault")
                self.assertEqual(execution.pending_actions, [])
                self.assertIsNone(execution.queued_action_index)
                self.assertEqual(execution.unsafe_drop_count, count)
                self.assertTrue(execution.unsafe_active)
                self.assertEqual(execution.last_queue_drop_kind, "hardware_fault")
                self.assertEqual(execution.last_queue_drop_reason, "right CAN transmit failed")

    def test_process_ik_batch_is_atomic_at_controller_publication(self):
        from dataclasses import asdict
        from unittest.mock import Mock
        from bimanual_vla.deployment.ik_workers import IKWorkerError

        protocol = validate_policy_metadata(BIMANUAL_DELIVERY_METADATA, "both", "bimanual")
        for failure in (False, True):
            with self.subTest(worker_failure=failure):
                pipers = {side: FakePiper() for side in ("left", "right")}
                execution = ExecutionController(
                    pipers, execution_args(arm_mode="bimanual", arm_side="both"))
                execution.configure_protocol(protocol)
                execution.robot_enabled = set(pipers)
                # Reuse the injected test solver's diagnostic adapter; the real
                # spawned solver is tested independently in test_ik_workers.
                execution.ik_solver = RecordingContinuousIK()
                result = execution._solve_delivery_ik(
                    self.qpos[:6], self.raw_state[:3], np.zeros(3), side="right")
                pool = Mock(last_wall_ms=1.)
                if failure:
                    pool.solve.side_effect = IKWorkerError("right: no feasible solution")
                else:
                    pool.solve.return_value = {side: asdict(result) for side in pipers}
                execution.ik_workers = pool
                qpos = np.tile(self.qpos, 2)
                state = np.tile(self.raw_state, 2)
                actions = np.zeros((1, 14))
                actions[0, [6, 13]] = .5
                now = time.time()
                execution.queue_result(
                    execution_result(actions), state, qpos, protocol,
                    {key: now for key in protocol.camera_keys}, .01)
                self.assertEqual(execution.execute_next(
                    state, qpos, protocol, feedback_captured_at=time.time()), not failure)
                pool.solve.assert_called_once()
                self.assertEqual(set(pool.solve.call_args.args[0]), set(pipers))
                for piper in pipers.values():
                    names = [call[0] for call in piper.calls]
                    self.assertEqual("JointCtrl" in names, not failure)
                    self.assertEqual("GripperCtrl" in names, not failure)
                if failure:
                    self.assertFalse(execution._ik_warm_starts)
                else:
                    trace = execution.metadata()["last_actuator_command"]
                    for side in pipers:
                        self.assertEqual(trace["sides"][side]["ik_diagnostics"][
                            "parallel_batch_wall_ms"], 1.)

    def test_joint_queue_executes_first_four_at_individual_indices(self):
        protocol = validate_policy_metadata(JOINT_METADATA, "right")
        piper = FakePiper()
        execution = ExecutionController(piper, execution_args())
        execution.configure_protocol(protocol)
        execution.robot_enabled = {"right"}
        targets = np.stack(
            [
                np.array([step, 1, -1, 0, 0, 0, 0.5 + step])
                for step in (0.02, 0.04, 0.06, 0.08)
            ]
        )
        now = time.time()
        queued = execution.queue_result(
            execution_result(targets),
            self.raw_state,
            self.qpos,
            protocol,
            {"cam_high": now, "cam_wrist": now},
            0.01,
        )
        self.assertEqual(queued, 4)
        np.testing.assert_allclose(execution.queue_anchor_state, self.qpos / np.array([1, 1, 1, 1, 1, 1, GRIPPER_MAX_M]))

        qpos = self.qpos.copy()
        for index, target in enumerate(targets):
            self.assertEqual(execution.queued_action_index, index)
            self.assertTrue(
                execution.execute_next(
                    self.raw_state, qpos, protocol, feedback_captured_at=time.time()
                )
            )
            qpos[:6] = target[:6]
            qpos[6] = target[6] * GRIPPER_MAX_M
        self.assertEqual(execution.pending_action_count, 0)
        self.assertEqual(execution.last_queued_action_index, 3)
        joint_calls = [call for call in piper.calls if call[0] == "JointCtrl"]
        self.assertEqual(len(joint_calls), 4)
        self.assertEqual(joint_calls[-1][1], int(np.rint(targets[-1, 0] * RAD_FACTOR)))
        self.assertEqual(
            execution.metadata()["last_decoded_absolute_target"]["right"][
                "gripper_opening_fraction"
            ],
            execution.metadata()["gripper_filter"]["opening_fraction"]["right"],
        )

    def test_double_gate_blocks_motion_but_keeps_anchor_and_decode_telemetry(self):
        protocol = validate_policy_metadata(DELIVERY_METADATA, "right")
        piper = FakePiper()
        execution = ExecutionController(piper, execution_args(allow_execution=False))
        execution.configure_protocol(protocol)
        action = np.array([[0.004, 0, 0, 0, 0, 0, 0.5]])
        now = time.time()
        execution.queue_result(
            execution_result(action),
            self.raw_state,
            self.qpos,
            protocol,
            {"cam_high": now, "cam_wrist": now},
            0.01,
        )
        self.assertFalse(
            execution.execute_next(
                self.raw_state, self.qpos, protocol, feedback_captured_at=time.time()
            )
        )
        telemetry = execution.metadata()
        self.assertEqual(telemetry["execution_state"], "client_disabled")
        self.assertIsNotNone(telemetry["queue_anchor_state"])
        self.assertIsNotNone(telemetry["last_decoded_absolute_target"])
        self.assertNotIn("EndPoseCtrl", [call[0] for call in piper.calls])

    def test_delivery_queue_commands_absolute_targets_without_accumulating_v3_rows(self):
        protocol = validate_policy_metadata(DELIVERY_METADATA, "right")
        piper = FakePiper()
        execution = ExecutionController(piper, execution_args())
        execution.configure_protocol(protocol)
        ik_solver = RecordingContinuousIK()
        execution.ik_solver = ik_solver
        execution.robot_enabled = {"right"}
        actions = np.zeros((4, 7))
        actions[:, 0] = [0.004, 0.008, 0.012, 0.016]
        actions[:, 6] = 0.5
        now = time.time()
        execution.queue_result(
            execution_result(actions),
            self.raw_state,
            self.qpos,
            protocol,
            {"cam_high": now, "cam_wrist": now},
            0.01,
        )

        current_state = self.raw_state.copy()
        for expected_index in range(4):
            self.assertTrue(
                execution.execute_next(
                    current_state,
                    self.qpos,
                    protocol,
                    feedback_captured_at=time.time(),
                )
            )
            current_state[0] = self.raw_state[0] + actions[expected_index, 0]
        joint_calls = [call for call in piper.calls if call[0] == "JointCtrl"]
        self.assertEqual(len(joint_calls), 4)
        self.assertNotIn("EndPoseCtrl", [call[0] for call in piper.calls])
        target_x_m = [target_xyz[0] for target_xyz, _ in ik_solver.targets]
        np.testing.assert_allclose(
            target_x_m, self.raw_state[0] + actions[:, 0], atol=1e-6
        )
        self.assertNotAlmostEqual(target_x_m[-1], self.raw_state[0] + actions[:, 0].sum())

    def test_delivery_execution_uses_continuous_ik_joint_control(self):
        protocol = validate_policy_metadata(DELIVERY_METADATA, "right")
        piper = FakePiper()
        execution = ExecutionController(piper, execution_args())
        execution.configure_protocol(protocol)
        ik_solver = RecordingContinuousIK()
        execution.ik_solver = ik_solver
        execution.robot_enabled = {"right"}
        actions = np.zeros((1, 7), dtype=np.float64)
        actions[0, 0] = 0.004
        actions[0, 6] = 0.5
        now = time.time()
        execution.queue_result(
            execution_result(actions),
            self.raw_state,
            self.qpos,
            protocol,
            {"cam_high": now, "cam_wrist": now},
            0.01,
        )
        self.assertTrue(
            execution.execute_next(
                self.raw_state, self.qpos, protocol, feedback_captured_at=time.time()
            )
        )
        names = [call[0] for call in piper.calls]
        self.assertIn("JointCtrl", names)
        self.assertNotIn("EndPoseCtrl", names)
        self.assertEqual(len(ik_solver.targets), 1)

    def test_command_trace_correlates_ik_piper_units_and_next_cycle_feedback(self):
        protocol = validate_policy_metadata(DELIVERY_METADATA, "right")
        piper = FakePiper()
        execution = ExecutionController(piper, execution_args())
        execution.configure_protocol(protocol)
        execution.ik_solver = RecordingContinuousIK()
        execution.robot_enabled = {"right"}
        actions = np.zeros((2, 7), dtype=np.float64)
        actions[:, 0] = [0.004, 0.008]
        actions[:, 6] = 0.5
        now = time.time()
        execution.queue_result(
            execution_result(actions),
            self.raw_state,
            self.qpos,
            protocol,
            {"cam_high": now, "cam_wrist": now},
            0.01,
        )

        self.assertTrue(
            execution.execute_next(
                self.raw_state, self.qpos, protocol, feedback_captured_at=time.time()
            )
        )
        first_trace = execution.metadata()["last_actuator_command"]
        self.assertEqual(first_trace["generation"], 1)
        self.assertEqual(first_trace["source_index"], 0)
        self.assertEqual(first_trace["queue_index"], 0)
        side = first_trace["sides"]["right"]
        self.assertEqual(side["control_path"], "delivery_continuous_ik_joint")
        self.assertEqual(len(side["pre_ik_eef_target"]["absolute_target"]), 10)
        self.assertEqual(len(side["full_ik_solution_joints_rad"]), 6)
        self.assertEqual(len(side["commanded_joints_rad"]), 6)
        self.assertEqual(len(side["piper_jointctrl_units"]), 6)
        np.testing.assert_array_equal(
            side["piper_jointctrl_units"],
            np.rint(np.asarray(side["commanded_joints_rad"]) * RAD_FACTOR).astype(np.int64),
        )
        np.testing.assert_allclose(
            execution.last_commanded_joint_positions,
            np.asarray(side["piper_jointctrl_units"]) / RAD_FACTOR,
            atol=1e-6,
        )

        next_qpos = self.qpos.copy()
        next_qpos[:6] = np.asarray(side["commanded_joints_rad"])
        next_qpos[6] = float(side["commanded_gripper_m"])
        self.assertTrue(
            execution.execute_next(
                self.raw_state, next_qpos, protocol, feedback_captured_at=time.time()
            )
        )
        feedback = execution.metadata()["last_command_feedback"]
        self.assertEqual(feedback["command_sequence"], first_trace["command_sequence"])
        self.assertEqual(feedback["generation"], first_trace["generation"])
        self.assertEqual(feedback["source_index"], first_trace["source_index"])
        self.assertEqual(feedback["feedback_cycle_offset"], 1)
        self.assertAlmostEqual(feedback["max_joint_abs_error_rad"], 0.0)
        self.assertAlmostEqual(feedback["max_gripper_abs_error_m"], 0.0)
        self.assertEqual(
            feedback["sides"]["right"]["command_feedback_error"][
                "joint_error_definition"
            ],
            "feedback_minus_command",
        )

    def test_unreachable_delivery_row_abandons_dependent_chunk_and_holds(self):
        protocol = validate_policy_metadata(DELIVERY_METADATA, "right")
        piper = FakePiper()
        execution = ExecutionController(piper, execution_args())
        execution.configure_protocol(protocol)
        execution.ik_solver = RejectFirstContinuousIK()
        execution.robot_enabled = {"right"}
        actions = np.zeros((2, 7), dtype=np.float64)
        actions[:, 6] = 0.5
        now = time.time()
        execution.queue_result(
            execution_result(actions),
            self.raw_state,
            self.qpos,
            protocol,
            {"cam_high": now, "cam_wrist": now},
            0.01,
        )
        self.assertFalse(
            execution.execute_next(
                self.raw_state, self.qpos, protocol, feedback_captured_at=time.time()
            )
        )
        self.assertEqual(execution.state, "ready")
        self.assertEqual(execution.pending_action_count, 0)
        self.assertEqual(execution.unsafe_drop_count, 1)
        self.assertEqual(execution.other_drop_count, 1)
        self.assertEqual(execution.dropped_action_count, 2)
        self.assertTrue(execution.unsafe_active)
        self.assertIn("dropped unsafe queued target", execution.blocked_reason)
        # There is no last-safe target yet, so the controller must wait for a
        # fresh inference instead of trying the unsafe suffix.
        self.assertFalse(
            execution.execute_next(
                self.raw_state, self.qpos, protocol, feedback_captured_at=time.time()
            )
        )
        self.assertNotIn("JointCtrl", [call[0] for call in piper.calls])

    def test_feedback_freshness_and_status_block_before_motion(self):
        protocol = validate_policy_metadata(JOINT_METADATA, "right")
        target = np.array([[0.02, 1, -1, 0, 0, 0, 0.5]])
        now = time.time()

        stale_piper = FakePiper()
        stale = ExecutionController(stale_piper, execution_args())
        stale.robot_enabled = {"right"}
        stale.queue_result(
            execution_result(target),
            self.raw_state,
            self.qpos,
            protocol,
            {"cam_high": now, "cam_wrist": now},
            0.01,
        )
        self.assertFalse(
            stale.execute_next(
                self.raw_state,
                self.qpos,
                protocol,
                feedback_captured_at=now - 1.0,
            )
        )
        self.assertIn("feedback age", stale.blocked_reason)
        self.assertNotIn("JointCtrl", [call[0] for call in stale_piper.calls])

        bad_piper = FakePiper(err_code=1)
        bad = ExecutionController(bad_piper, execution_args())
        bad.robot_enabled = {"right"}
        bad.queue_result(
            execution_result(target),
            self.raw_state,
            self.qpos,
            protocol,
            {"cam_high": now, "cam_wrist": now},
            0.01,
        )
        with self.assertRaisesRegex(RuntimeHardwareFault, "status is not normal"):
            bad.execute_next(
                self.raw_state, self.qpos, protocol, feedback_captured_at=time.time()
            )
        self.assertIn("status is not normal", bad.blocked_reason)
        self.assertNotIn("JointCtrl", [call[0] for call in bad_piper.calls])

    def test_bimanual_prevalidation_is_atomic(self):
        protocol = validate_policy_metadata(BIMANUAL_JOINT_METADATA, "both", "bimanual")
        pipers = {"left": FakePiper(), "right": FakePiper()}
        execution = ExecutionController(
            pipers, execution_args(arm_mode="bimanual", arm_side="both")
        )
        execution.robot_enabled = {"left", "right"}
        qpos = np.concatenate([self.qpos, self.qpos])
        target = np.concatenate(
            [
                np.array([0.1, 1, -1, 0, 0, 0, 0.5]),
                np.array([0.31, 1, -1, 0, 0, 0, 0.5]),
            ]
        )[None, :]
        now = time.time()
        execution.queue_result(
            execution_result(target),
            np.concatenate([self.raw_state, self.raw_state]),
            qpos,
            protocol,
            {"cam_high": now, "cam_left_wrist": now, "cam_right_wrist": now},
            0.01,
        )
        self.assertFalse(
            execution.execute_next(
                np.concatenate([self.raw_state, self.raw_state]),
                qpos,
                protocol,
                feedback_captured_at=time.time(),
            )
        )
        self.assertIn("joint1 step", execution.blocked_reason)
        for piper in pipers.values():
            self.assertNotIn("JointCtrl", [call[0] for call in piper.calls])

    def test_bimanual_joint_action_maps_left_and_right_to_piper_units(self):
        protocol = validate_policy_metadata(BIMANUAL_JOINT_METADATA, "both", "bimanual")
        event_log = []
        pipers = {
            "left": FakePiper(side="left", event_log=event_log),
            "right": FakePiper(side="right", event_log=event_log),
        }
        execution = ExecutionController(
            pipers,
            execution_args(
                arm_mode="bimanual",
                arm_side="both",
                gripper_lowpass_alpha=1.0,
                gripper_confirm_steps=1,
            ),
        )
        execution.configure_protocol(protocol)
        execution.robot_enabled = {"left", "right"}

        qpos = np.concatenate([self.qpos, self.qpos])
        left_target = np.array([0.10, 1.10, -1.10, 0.05, -0.10, 0.20, 0.60])
        right_target = np.array([-0.10, 0.90, -0.90, -0.05, 0.10, -0.20, 0.40])
        target = np.concatenate([left_target, right_target])[None, :]
        raw_state = np.concatenate([self.raw_state, self.raw_state])
        now = time.time()
        self.assertEqual(
            execution.queue_result(
                execution_result(target),
                raw_state,
                qpos,
                protocol,
                {"cam_high": now, "cam_left_wrist": now, "cam_right_wrist": now},
                0.01,
            ),
            1,
        )
        self.assertTrue(
            execution.execute_next(
                raw_state,
                qpos,
                protocol,
                feedback_captured_at=time.time(),
            )
        )

        for side, side_target in (("left", left_target), ("right", right_target)):
            joint_call = next(call for call in pipers[side].calls if call[0] == "JointCtrl")
            gripper_call = next(call for call in pipers[side].calls if call[0] == "GripperCtrl")
            expected_joints = np.rint(side_target[:6] * RAD_FACTOR).astype(np.int64)
            expected_gripper = round(float(side_target[6]) * GRIPPER_MAX_M * 1_000_000.0)
            self.assertEqual(tuple(joint_call[1:]), tuple(map(int, expected_joints)))
            self.assertEqual(gripper_call[1], expected_gripper)

        self.assertEqual(
            set(execution.last_actuator_command["sides"]), {"left", "right"}
        )
        self.assertEqual(
            event_log,
            [
                ("left", "ModeCtrl"),
                ("right", "ModeCtrl"),
                ("left", "JointCtrl"),
                ("right", "JointCtrl"),
                ("left", "GripperCtrl"),
                ("right", "GripperCtrl"),
            ],
        )
        trace = execution.last_actuator_command
        for key in ("modectrl_skew_ms", "jointctrl_skew_ms", "gripperctrl_skew_ms"):
            self.assertIsNotNone(trace[key])
            self.assertGreaterEqual(trace[key], 0.0)
        for side in ("left", "right"):
            self.assertIn("joint_ctrl_at", trace["sides"][side])
            self.assertIn("joint_ctrl_monotonic", trace["sides"][side])


if __name__ == "__main__":
    unittest.main()
