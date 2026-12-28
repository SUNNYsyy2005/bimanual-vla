"""Episode-local orientation memory following Fast-RUA Driver.goto semantics."""
from dataclasses import dataclass

import numpy as np
from rua_harness.geometry import wrap_deg
from rua_harness.motion import driver
from rua_harness.motion.pose import rotation_of

from .piper_path import scalar


@dataclass
class PoseMemory:
    asked: tuple | None = None
    aim: np.ndarray | None = None
    alias: tuple | None = None
    grip_goal: float | None = None

    def resolve(self, measured, pitch, yaw, roll):
        previous = self.asked or driver.display_angles(measured)
        want = tuple(a if v is None else scalar(v) for a, v in zip(previous, (pitch, yaw, roll)))
        notes = []
        if (self.alias is not None and yaw is not None and roll is None
                and self.grip_goal is not None and self.grip_goal <= .05
                and abs(want[0]) >= driver.FLIP_PITCH
                and abs(wrap_deg(want[1]-self.alias[0])) <= driver.ALIAS_DEG):
            heading = wrap_deg(self.alias[1] + want[1] - self.alias[0])
            notes.append(f"Kept equivalent finger heading {heading:.2f} after close. "
                         "Explicit roll requests the literal orientation.")
            want = (want[0], heading, want[2])
        if all(abs(wrap_deg(a-b)) <= driver.SAME_DEG for a, b in zip(want, previous)):
            rotation = measured if self.aim is None else self.aim
        else:
            rotation = rotation_of(*want)
        return want, rotation.copy(), notes

    def verified(self, want, plan):
        # Only commit after feedback. Rejected previews and stale scenes do not change the goal.
        self.aim = plan.goal[:3, :3].copy()
        self.asked = driver.display_angles(self.aim) if plan.flipped else want
        if plan.flipped:
            self.alias = (want[1], self.asked[1])
        elif self.alias is not None and abs(wrap_deg(want[1]-self.alias[0])) <= driver.ALIAS_DEG:
            self.alias = None
