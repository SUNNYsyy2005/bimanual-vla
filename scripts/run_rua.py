"""Run a feedback demo or replay JSON tool calls against an offline Piper snapshot."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    from bimanual_vla.rua.preview import PiperPreview
except ModuleNotFoundError as exc:
    if exc.name == "rua_harness":
        raise SystemExit("Add Fast-RUA/harness/src to PYTHONPATH. See docs/deployment/RUA.md.") from exc
    raise


def demo():
    bases = np.stack([np.eye(4), np.eye(4)])
    bases[:, 0, 3] = [-0.3, 0.3]
    return PiperPreview([0, .25, .2, 1, 0, 0, 0, 1, 0, 1] * 2,
                        bases, np.stack([np.eye(4)] * 2),
                        instruction="Raise both tools by 3 cm, then close the left gripper.")


def raise_tools(robot):
    start = robot.state()
    for arm, status in start.arms.items():
        goal = status.at[2] + .03
        while True:
            remaining = goal - robot.state().arms[arm].at[2]
            if remaining < 1e-6:
                break
            robot.goto(arm, by=[0, 0, min(.01, remaining)])
    robot.gripper("left", "close")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", nargs="?", type=Path, help="JSON snapshot and calls")
    args = parser.parse_args()
    if args.scenario:
        data = json.loads(args.scenario.read_text(encoding="utf-8"))
        calls = data.pop("calls")
        preview = PiperPreview(**data)
        for call in calls:
            result = preview.dispatch(call["name"], call.get("args", []), call.get("kwargs", {}))
            print(result, file=sys.stderr)
    else:
        preview = demo()
        raise_tools(preview.robot)
    print(json.dumps(dict(mode="offline", trace=preview.trace, state20=preview.state20.tolist()),
                     allow_nan=False))


if __name__ == "__main__":
    main()
