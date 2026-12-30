"""Read driver limits and recover only cool, disabled, latched thermal faults."""
import logging
import re
import time

import numpy as np

# Deployment choice confirmed by the operator: assume V1.5-8+ units when
# firmware cannot be read. This decodes raw 300 as 3 rad/s; it does not set
# the commanded speed or write the driver's persistent configuration.
ASSUMED_JOINT_SPEED_UNIT = .01

# Exact fallback for offline calculations; live execution queries each driver.
NOMINAL_JOINT_LIMITS_RAD = np.deg2rad([
    [-150., 150.], [0., 180.], [-170., 0.], [-100., 100.], [-70., 70.], [-180., 180.],
])

# Piper feedback can sit a few degrees beyond the SDK's nominal zero-angle
# limits while the controller reports a healthy, non-limit status.  This is a
# feedback/calibration tolerance only: a writer may hold or start from that
# measured pose exactly, but it may not command farther out past it.  Shared by
# inference (deployment.client) and the VR writer (collection.quest.control).
IK_FEEDBACK_LIMIT_TOLERANCE_RAD = 0.06


def _firmware_text(firmware):
    """Return the printable firmware response without CAN NUL padding."""
    if isinstance(firmware, (bytes, bytearray)):
        text = bytes(firmware).decode("utf-8", errors="ignore")
    else:
        text = str(firmware).strip()
    return text.replace("\x00", "").strip()


def _is_truncated_v1_response(firmware):
    """The SDK can expose only the ``S-V1`` prefix from a short CAN reply."""
    return _firmware_text(firmware) == "S-V1"


def install_can_send_guard(piper, *, error_type=RuntimeError):
    """Latch SDK transmit failures instead of treating logged errors as success.

    This confirms host-side submission only, never motor execution. A failed
    connection is not retried automatically, including during cleanup.
    """
    bus = piper.GetCanBus()
    if getattr(piper, '_vla_guarded_can_bus', None) is bus:
        return
    original_send = bus.SendCanMessage
    success = bus.CAN_STATUS.SEND_MESSAGE_SUCCESS
    name = piper.GetCanName()
    piper._vla_can_send_fault = None

    def checked_send(arbitration_id, *args, **kwargs):
        if piper._vla_can_send_fault is not None:
            raise error_type(piper._vla_can_send_fault)
        try:
            result = original_send(arbitration_id, *args, **kwargs)
        except Exception as exc:
            piper._vla_can_send_fault = (
                f'{name} CAN transmit failed at 0x{arbitration_id:03x}: {exc}; connection latched')
            raise error_type(piper._vla_can_send_fault) from exc
        if result != success:
            piper._vla_can_send_fault = (
                f'{name} CAN transmit failed at 0x{arbitration_id:03x}: {result}; connection latched')
            raise error_type(piper._vla_can_send_fault)
        return result

    bus.SendCanMessage = checked_send
    piper._vla_guarded_can_bus = bus


def require_can_send_healthy(pipers, *, error_type=RuntimeError):
    for side, piper in pipers.items():
        fault = getattr(piper, '_vla_can_send_fault', None)
        if isinstance(fault, str) and fault:
            raise error_type(f'{side}: {fault}')


def joint_speed_unit(firmware):
    """0x473/0x474 changed units at firmware V1.5-8 (inclusive).

    SDK 0.6.1's docstrings omit this version distinction. Return None for
    unknown versions so the deployment assumption is logged explicitly.
    """
    match = re.fullmatch(r"(?:S-)?V(\d+)\.(\d+)-(\d+)", _firmware_text(firmware))
    if match is None:
        return None
    version = tuple(map(int, match.groups()))
    return .01 if version >= (1, 5, 8) else .001


def query_limits(piper, timeout=2.0):
    started = time.time()
    firmware_reader = getattr(piper, 'GetPiperFirmwareVersion', None)
    firmware_query = getattr(piper, 'SearchPiperFirmwareVersion', None)
    if callable(firmware_query):
        firmware_query()
    # Firmware text is returned over one or more 0x4AF frames. The SDK
    # exposes the first frame immediately, so a read may temporarily look
    # like ``S-V1\\x00...`` before the remaining version bytes arrive. Give
    # that response time to complete, then reissue the query if the frame
    # stream was lost. Reissuing too quickly would clear the SDK buffer while
    # a multi-frame response is still being assembled.
    next_firmware_query = time.monotonic() + .15
    piper.SearchAllMotorMaxAngleSpd()
    deadline = time.monotonic() + timeout
    previous = None
    diagnostic = 'no fresh complete reply'
    next_query = time.monotonic() + .2
    while time.monotonic() < deadline:
        msg = piper.GetAllMotorAngleLimitMaxSpd()
        motors = msg.all_motor_angle_limit_max_spd.motor
        # The SDK exposes a shared aggregate, updated one motor at a time.
        # Its timestamp and prefilled motor numbers do not prove all six
        # replies have arrived. Copy values and wait for stable valid data.
        rows = tuple(motors[i] for i in range(1, 7))
        snapshot = tuple((m.motor_num, m.min_angle_limit, m.max_angle_limit, m.max_joint_spd)
                         for m in rows)
        fresh = msg.time_stamp >= started
        if getattr(piper, "_vla_per_motor_timestamps", False) is True:
            fresh = fresh and all(getattr(m, "_vla_received_at", 0) >= started for m in rows)
        if fresh and all(row[0] == i for i, row in enumerate(snapshot, 1)):
            firmware = firmware_reader() if callable(firmware_reader) else None
            detected = getattr(piper, "_vla_detected_firmware", None)
            if isinstance(detected, str) and detected:
                if (joint_speed_unit(firmware) is not None
                        and _firmware_text(firmware).removeprefix("S-") != detected.removeprefix("S-")):
                    raise RuntimeError("Piper firmware changed during driver query")
                firmware = detected
            firmware_text = _firmware_text(firmware)
            unit = joint_speed_unit(firmware)
            if unit is None and callable(firmware_reader):
                now = time.monotonic()
                if now + .06 < deadline:
                    if callable(firmware_query) and now >= next_firmware_query:
                        firmware_query()
                        next_firmware_query = now + .15
                        time.sleep(.03)
                    else:
                        time.sleep(.02)
                    continue
            verified_unit = unit is not None
            if not verified_unit:
                unit = ASSUMED_JOINT_SPEED_UNIT
            limits = np.deg2rad([[row[1] / 10, row[2] / 10] for row in snapshot])
            raw_speeds = np.array([row[3] for row in snapshot])
            speeds = raw_speeds * unit
            invalid = (~np.isfinite(limits).all(axis=1) | (limits[:, 0] >= limits[:, 1])
                       | (np.abs(limits) > 2 * np.pi).any(axis=1) | ~np.isfinite(speeds)
                       | (speeds <= 0) | (speeds > 3.0))
            if invalid.any():
                diagnostic = (f'invalid driver joint limits: '
                              f'raw (joint,min,max,speed)={[snapshot[i] for i in np.flatnonzero(invalid)]}; '
                              f'firmware={firmware_text!r} unit={unit}')
                previous = None
            elif previous != snapshot:
                previous = snapshot
                diagnostic = 'driver joint limits not yet stable'
            else:
                if not verified_unit:
                    message = ('using operator-selected V1.5-8+ assumption: '
                               '0.01 rad/s/raw (300 = 3.0 rad/s); firmware unit is unverified.')
                    if _is_truncated_v1_response(firmware):
                        logging.info('Piper firmware response was truncated to %r; %s',
                                     firmware_text, message)
                    else:
                        logging.warning('Piper firmware version unavailable/unrecognized (%r); %s',
                                        firmware_text, message)
                piper._vla_joint_limits = limits
                piper._vla_joint_speeds = speeds
                piper._vla_speed_unit_verified = verified_unit
                piper._vla_firmware_version = firmware_text
                logging.info('Driver limits deg=%s configured speed rad/s=%s '
                             'raw=%s firmware=%r unit=%s verified=%s',
                             np.rad2deg(limits).tolist(), speeds.tolist(), raw_speeds.tolist(),
                             firmware_text, unit, verified_unit)
                return limits, speeds
        else:
            previous = None
        if time.monotonic() >= next_query:
            piper.SearchAllMotorMaxAngleSpd()
            next_query = time.monotonic() + .2
        time.sleep(.02)
    raise RuntimeError(f'driver joint limit query incomplete: {diagnostic}; refusing motion')


def effective_limits(piper, software):
    hardware = getattr(piper, '_vla_joint_limits', None)
    if hardware is None:
        return software.copy()
    # A validated driver is authoritative, including wider ranges than old
    # SDK defaults. Never round radians or intersect with stale constants.
    if (not isinstance(hardware, np.ndarray) or hardware.shape != (6, 2)
            or not np.isfinite(hardware).all()
            or np.any(hardware[:, 0] >= hardware[:, 1])):
        raise RuntimeError('invalid cached driver joint limits')
    return hardware.copy()


def effective_speed(pipers, requested, *, speed_pct=None):
    """Bound references by driver speed and the active MOVE_J percentage.

    Reserve 20% of the percentage-scaled ceiling for actuator tracking.
    Omitting speed_pct retains the configured-driver-limit-only API.
    """
    factor = 1.
    if speed_pct is not None:
        if not np.isfinite(speed_pct) or not 0 < speed_pct <= 100:
            raise ValueError('Firmware speed percentage must be within (0, 100]')
        factor = float(speed_pct) / 100 * .8
    limit = float(requested)
    for piper in pipers.values():
        speeds = getattr(piper, '_vla_joint_speeds', None)
        if isinstance(speeds, np.ndarray):
            limit = min(limit, float(np.min(speeds)) * factor)
    return limit


def recover_return_faults(pipers, status_reader):
    """One attempt per joint per request; caller first verifies standstill.

    45 C is a conservative recovery gate, not a motor rated temperature.
    Other faults (including unexplained driver errors) require intervention.
    """
    candidates = []
    for side, piper in pipers.items():
        status = status_reader(piper)
        if not status.get('faulted'):
            continue
        msg = piper.GetArmLowSpdInfoMsgs()
        for i, faults in enumerate(status.get('faults') or [], start=1):
            if not faults:
                continue
            m = getattr(msg, f'motor_{i}')
            raw = m.foc_status_code
            if (raw not in (0x02, 0x22) or m.foc_status.driver_enable_status
                    or not (0 <= m.motor_temp <= 45 and 0 <= m.foc_temp <= 45)
                    or not 0 <= time.time() - msg.time_stamp <= .2):
                raise RuntimeError(f'{side} joint{i}: fault is not eligible for automatic recovery; '
                                   f'raw={raw:#x}, motor={m.motor_temp}C driver={m.foc_temp}C')
            candidates.append((side, piper, i))
    for side, piper, i in candidates:
        logging.warning('Manual return: clearing cool latched fault once: %s joint%d', side, i)
        piper.JointConfig(joint_num=i, set_zero=0, acc_param_is_effective=0,
                          max_joint_acc=500, clear_err=0xAE)
    if candidates:
        # Observe fresh replies for a full second; never repeatedly clear.
        for _ in range(10):
            time.sleep(.1)
            for side, piper in pipers.items():
                status = status_reader(piper)
                if not status.get('healthy'):
                    raise RuntimeError(f'{side}: fault persisted/recurred after one clear; return aborted: {status}')
