"""Self-contained local report. It is never loaded by motion planning."""
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from . import wrist_capture, wrist_tracking as tracking


def write(directory, report=lambda text: None):
    samples = wrist_capture.load(directory)
    views, evidence = tracking.analyze(samples, report)
    frames = []
    for view, item in zip(views, evidence):
        buffer = io.BytesIO()
        Image.fromarray(view.sample.color).save(buffer, format="PNG")
        # Pixel, class, support in each frame, base and local coordinates (mm).
        points = np.column_stack((item.uv, item.label, item.follow, item.fixed,
                                  1000*item.xyz, 1000*item.local, *item.votes)).round(2)
        fx, fy, cx, cy = view.sample.intrinsics
        projection = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]) @ np.linalg.inv(view.sample.camera)[:3]
        frames.append(dict(image=base64.b64encode(buffer.getvalue()).decode("ascii"),
                           base=projection.tolist(), link=(projection @ view.pose).tolist(),
                           points=points.tolist(), counts=np.bincount(item.label, minlength=3).tolist(),
                           joints=np.degrees(view.sample.q[:6]).round(2).tolist()))
    result = dict(samples=len(samples), minimum=tracking.MIN_POSES, frames=frames)
    template = Path(__file__).with_name("wrist_report.html").read_text(encoding="utf-8")
    target = directory / "wrist-tracking.html"
    target.write_text(template.replace("/*DATA*/", json.dumps(result, allow_nan=False,
                                                               separators=(",", ":"))), encoding="utf-8")
    return target, len(views)
