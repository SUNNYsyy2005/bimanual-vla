"""Work around mutable receive buffers in piper_sdk 0.7.0a1."""
from copy import copy

from piper_sdk import C_PiperInterface_V2, C_PiperInterface_V3


class _MotorSnapshots:
    _vla_per_motor_timestamps = True

    # Both SDK interfaces reuse rx_msg, but their aggregates store its component by
    # reference. Detach it before the next frame can overwrite the same motor.
    def _UpdateAllCurrentMotorAngleLimitMaxVel(self, msg):
        if msg.type_ == self.ArmMsgType.PiperMsgFeedbackCurrentMotorAngleLimitMaxSpd:
            motor = msg.arm_feedback_current_motor_angle_limit_max_spd
            motor._vla_received_at = msg.time_stamp
            super()._UpdateAllCurrentMotorAngleLimitMaxVel(msg)
            msg.arm_feedback_current_motor_angle_limit_max_spd = copy(motor)

    def _UpdateAllCurrentMotorMaxAccLimit(self, msg):
        if msg.type_ == self.ArmMsgType.PiperMsgFeedbackCurrentMotorMaxAccLimit:
            super()._UpdateAllCurrentMotorMaxAccLimit(msg)
            msg.arm_feedback_current_motor_max_acc_limit = copy(msg.arm_feedback_current_motor_max_acc_limit)


class PiperV2(_MotorSnapshots, C_PiperInterface_V2):
    pass


class PiperV3(_MotorSnapshots, C_PiperInterface_V3):
    pass
