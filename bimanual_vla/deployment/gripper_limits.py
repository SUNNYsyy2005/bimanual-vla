"""Physical execution limit for the currently calibrated Piper gripper.

The collector and policy contract use a 70 mm full-open range.  The former
91.9 mm value came from an older passive feedback measurement and must not be
used as an execution ceiling after the gripper was recalibrated.
"""

GRIPPER_MAX_M = 0.07
