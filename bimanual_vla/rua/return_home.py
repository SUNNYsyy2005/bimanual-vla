"""Manual return to the VLA saved right-arm pose through the guarded MOVE_J sender."""
from contextlib import ExitStack
import json
import math
import time

import numpy as np

from . import autonomy, motion_log, piper_path, rgbd, right_arm as arm
from .piper_servo import EpisodeWriter
from .return_monitor import monitor


def saved_target(path, identity):
    data = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(data, dict) or data.get("safe_to_return") is not True
            or data.get("arm_mode") != "single" or data.get("arm_side") != "right"
            or data.get("can") != identity[0]):
        raise ValueError("No safe saved home for this right CAN device.")
    target = np.asarray(data.get("qpos"), dtype=float)
    if target.shape != (7,) or not np.isfinite(target).all():
        raise ValueError("Invalid saved home")
    # File selection precedes driver connection. Validate angles against the
    # queried device in run(), before planning or any recovery command.
    if not 0 <= target[6] <= arm.GRIPPER_MAX_M:
        raise ValueError("Invalid saved gripper opening")
    return target


def _observe(identity, stream):
    if stream is not None:
        return autonomy.capture(stream, identity)
    if arm.binding() != identity:
        raise RuntimeError("Right arm binding changed")
    name = identity[1]
    tx = arm.tx_count(name)
    obs = arm.Observation(identity, time.monotonic(), tuple(arm.feedback(name)), tx)
    arm.verify(obs)
    return obs


def _joint_route(current, target, *, monitored=False):
    span = np.max(abs(target[:6] - current[:6]))
    if span > .003:
        # Short monitored legs bound the number of 1 mrad collision samples
        # per fresh depth pair. Keep the normal unmonitored trajectory intact.
        step = min(.010, .9 * arm.MAX_ANGLE) if monitored else .9 * arm.MAX_ANGLE
        steps = math.ceil(span / step)
        return np.linspace(current, np.r_[target[:6], current[6]], steps + 1)


def _check_command_cache(driver, connected_at):
    """Check for control traffic during SDK setup, before the raw monitor opens."""
    # The aggregate does not timestamp all three joint pairs independently.
    # A fresh packet is a veto, never evidence of a safe controller target.
    msg = driver.GetArmJointCtrl()
    stamp = float(msg.time_stamp)
    if not math.isfinite(stamp) or stamp < 0:
        raise RuntimeError("Invalid MOVE_J command timestamp")
    recent = stamp > 0 and stamp >= connected_at
    motion_log.record("return_command_cache", observed_since_connect=recent,
                      timestamp=stamp or None, controller_target_known=False)
    if recent:
        raise RuntimeError("Joint control traffic detected during manual return connection")


def _at_home(q, target):
    # The saved opening is float32. Compare in integer CAN micrometres.
    return (np.max(abs(np.asarray(q)[:6]-target[:6])) <= .003
            and abs(arm.jaw_units(q[6])-arm.jaw_units(target[6])) <= 500)


def _finish_without_motion(obs, target, stop):
    """Only report position. This path never authorizes a command or correction."""
    final = arm.confirm_arrival(obs, np.asarray(obs.q), stop)
    stop.check()
    if not _at_home(final, target):
        raise RuntimeError("Saved home tolerance lost during read-only review")
    limits = piper_path.joint_limits()
    if arm.outside_limits(final, limits):
        motion_log.record("return_position_only", actual=final, target=target, driver_limit=True)
        return "Home position within tolerance · driver limit warning · no motion sent"
    motion_log.record("return_verified", actual=final, no_motion=True)
    return f"Right arm home verified · no motion needed · gripper {final[6]*1000:.2f} mm"


def run(identity, target, live, cameras, stop, report, *, collision_check):
    with ExitStack() as stack:
        stack.enter_context(motion_log.session(stop))
        stop.check()
        if arm.binding() != identity or arm.competing_controller_processes():
            raise RuntimeError("Right arm binding changed or another controller is active.")
        stream = None
        if collision_check:
            stream = live
            if stream is None:
                stream = rgbd.Stream(*cameras).start()
                stack.callback(stream.close)
            if not isinstance(stream, rgbd.Stream) or stream.arm != identity[0] or stream.wrist is None:
                raise ValueError("Return requires calibrated RGB-D cameras for this arm.")
        stop.writer = EpisodeWriter(identity)
        stack.callback(stop.writer.close)
        connected_at = time.time()
        stop.writer.prepare_limits(stop)
        arm.check_limits(target, piper_path.joint_limits(), phase="Saved home")
        if collision_check:
            stop.return_monitor = stack.enter_context(monitor(piper_path.joint_limits(), stop))
            stack.callback(delattr, stop, "return_monitor")
        stop.check()
        obs = _observe(identity, stream)
        current = np.asarray(obs.q)
        motion_log.record("return_home", actual=current, target=target, depth=collision_check)
        if _at_home(current, target):
            return _finish_without_motion(obs, target, stop)
        if arm.outside_limits(current, piper_path.joint_limits()):
            if stop.writer.driver is not None:
                stop.writer.pool.submit(_check_command_cache, stop.writer.driver, connected_at).result()
            boundary = piper_path.zero_route(current, stop.check)[-1]
            preview = _joint_route(boundary, target, monitored=collision_check)
            if preview is not None:
                piper_path.preview(preview, stop.check)
            report("Checking right arm standstill, drive load and previous target before return…")
            recovered = arm.recover_zero(obs, stream, stop, collision_check=collision_check, manual=True)
            stop.check()
            obs = _observe(identity, stream)
            arm.verify_recovery(obs, recovered)
            current = np.asarray(obs.q)
        route = _joint_route(current, target, monitored=collision_check)
        if route is not None:
            report("Returning right arm to saved joints…")
            try:
                arm.execute_route(obs, route, stream, stop, gentle=True, collision_check=collision_check)
            except arm.RestoredStart as exc:
                # Raised only before the first command. Never retry a recovery,
                # partial segment, jaw operation or unmonitored return.
                if stream is None:
                    raise
                stop.check()
                fresh = _observe(identity, stream)
                if fresh.tx != exc.tx or fresh.taken <= obs.taken:
                    raise RuntimeError("Return binding or CAN changed after zero review")
                arm.check_limits(fresh.q, piper_path.joint_limits(), phase="Restored return")
                arm.check_pose(fresh.q, exc.actual, phase="Restored return",
                               joint_limit=.0003, grip_limit=.0001)
                arm.check_pose(fresh.q, route[0], phase="Return origin",
                               joint_limit=.0003, grip_limit=.0001)
                route = _joint_route(np.asarray(fresh.q), target, monitored=True)
                if route is None:
                    raise
                report("Joint feedback restored · checking a fresh return path…")
                arm.execute_route(fresh, route, stream, stop, gentle=True, collision_check=True)
            stop.check()
            obs = _observe(identity, stream)
        # Never start jaw motion after an interrupted or unverified joint return.
        arm.check_limits(obs.q, piper_path.joint_limits(), phase="Returned joints")
        arm.check_pose(obs.q, target, phase="Saved joints", grip_limit=arm.GRIPPER_MAX_M)
        stop.check()
        if not _at_home(obs.q, target):
            report(f"Restoring gripper to {target[6]*1000:.2f} mm…")
            route = piper_path.grip(np.asarray(obs.q), target[6] / arm.GRIPPER_MAX_M)
            arm.execute_route(obs, route, stream, stop, gentle=True, collision_check=collision_check)
            stop.check()
            obs = _observe(identity, stream)
        arm.check_limits(obs.q, piper_path.joint_limits(), phase="Saved home feedback")
        if not _at_home(obs.q, target):
            raise RuntimeError("Saved home joint or gripper tolerance not verified")
        stop.check()
        motion_log.record("return_verified", actual=obs.q)
        return f"Right arm home verified · gripper {obs.q[6]*1000:.2f} mm"
