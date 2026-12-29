"""Trusted definitions installed once inside the pinned, isolated Python worker."""

BOOTSTRAP = '''
class PiperRobot(type(robot)):
    def goto(self, arm, xyz=None, *, by=None, pitch=None, yaw=None, roll=None, grip=None,
             path="auto", dry_run=False, contact=False, gentle=False, speed=None):
        """Checked right TCP move. Optional pre-opening and TCP speed ceiling in m/s."""
        return self._call("goto", (arm, xyz), dict(by=by,pitch=pitch,yaw=yaw,roll=roll,
            grip=grip,path=path,dry_run=dry_run,contact=contact,gentle=gentle,speed=speed))

    def home(self, arm="right", *, dry_run=True):
        return self._call("home", (arm,), dict(dry_run=dry_run))

    def arc(self, center, angle, *, axis="z", speed=None, dry_run=True):
        return self._call("arc", ("right",center,angle), dict(axis=axis,speed=speed,dry_run=dry_run))

    def depth(self, cam="head"):
        return self._call("depth", (cam,), {})

    def instances(self, text, cam="head"):
        return self._call("instances", (text,cam), {})

    def refine_target(self, label, index, description):
        return self._call("refine_target", (label,index,description), {})

    def rim_pick(self, target, *, opening=.65, gap=.005, under=.006, inset=.003,
                 lift=.06, pitch=90, dry_run=True):
        return self._call("rim_pick", (target,), dict(opening=opening,gap=gap,under=under,
            inset=inset,lift=lift,pitch=pitch,dry_run=dry_run))

    def pickup_plan(self, target, xyz, angles, *, opening, gap, approach=.06, lift=.06):
        return self._call("pickup_plan", (target,xyz,angles),
                          dict(opening=opening,gap=gap,approach=approach,lift=lift))

    def pickup_status(self):
        return self._call("pickup_status", (), {})

    def pickup_step(self, plan_id):
        return self._call("pickup_step", (plan_id,), {})

    def pickup_verify(self, target_visible_lifted, note):
        return self._call("pickup_verify", (target_visible_lifted,note), {})

    def pickup_abort(self, reason):
        return self._call("pickup_abort", (reason,), {})

robot = PiperRobot(robot._call)
'''

GUIDE = """
Piper tools: robot.depth('head') gives aligned metres (NaN invalid). robot.instances(text,cam)
returns separate current measurements. For ambiguity use robot.refine_target(label,index,description)
with a zero-based head instance index and unique description. Keep original task intent. goto(...,grip='open') opens and
verifies BEFORE moving. No closing in transit. Optional speed=.05 is a TCP reference cap in m/s
(.01 to .25). robot.arc(center,angle,axis='z',dry_run=True) rotates TCP about a base axis
in degrees. robot.home('right',dry_run=False) explicitly returns to start only when empty.
For a wide bowl use p=robot.rim_pick('black bowl') to PLAN an observed wall pinch.
For other objects p=robot.pickup_plan(target,xyz,[pitch,yaw,roll],opening=.7,gap=.02)
where target is the exact pick label, opening is a fraction and gap is the intended final
pad separation in metres. Choose from measurements. Both plans return a dict, no motion.
Print robot.pickup_status(). Execute robot.pickup_step(p['id']) once per reply. Inspect
each result. At verify use robot.pickup_verify(True,'visible evidence') only after a
visible trial lift. robot.pickup_abort(reason) cancels without movement. Never infer
holding from resistance. Do not move a suspected dropped load or repeat a failed close.
After setting down, open separately then withdraw gently 15-40 mm and check pickup_status().
"""


def experience(instruction):
    text = instruction.lower()
    notes = []
    if any(w in text for w in ("bowl", "dish", "碗")):
        notes.append("Use rim_pick for a wide bowl. Approach above the rim, one finger on each side of one wall.")
    if any(w in text for w in ("stack", "place", "put", "放", "叠")):
        notes.append("Confirm the support height and carried object's bottom. Release while stationary and remeasure.")
    if any(w in text for w in ("drawer", "door", "门", "抽屉")):
        notes.append("Distinguish hinges from slides. Preview the axis and path. Never push through resistance.")
    return " ".join(notes)
