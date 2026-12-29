"""Local numeric motion traces and paired grasp images. No I/O on the CAN loop."""
from contextlib import contextmanager
from contextvars import ContextVar
import io
import json
import os
from pathlib import Path
import tempfile
import time

from bimanual_vla.deployment.jitter import TrajectoryJitterMonitor

_active = ContextVar("rua_motion_log", default=None)


def record(stage, **numbers):
    state = _active.get()
    if state is not None:
        state[0].append((time.monotonic(), stage, numbers))


def pictures(views, phase):
    state = _active.get()
    if state is None:
        return
    images = state[1]
    if len(images) >= 128:
        record("image_limit")
        return
    for camera in ("Overhead", "Right wrist"):
        if camera in views:
            buf = io.BytesIO()
            views[camera].save(buf, format="JPEG", quality=90)
            record("image", camera=camera, phase=phase, index=len(images),
                   exposure=views.frames[camera].timestamp_s)
            images.append(buf.getvalue())


def replay(rows):
    """Recompute VLA jitter metrics, breaking continuity on holds and jaw motion."""
    jitter = TrajectoryJitterMonitor(100)
    segment = pauses = published = late = 0
    peak_torque = 0.
    for row in rows:
        stage = row["stage"]
        peak_torque = max(peak_torque, abs(row.get("torque_nm", 0)))
        if stage == "preflight":
            segment += 1
        if stage in ("hold", "late", "published"):
            pauses += stage == "hold"
            late += stage == "late"
            published += stage == "published"
            hold = stage != "published" or row.get("grip", False)
            jitter.observe(joints_rad=None if hold else row["reference"][:6],
                           generation=segment, queue_index=row.get("tick"),
                           command_at=row["t"], hold=hold)
    return dict(segments=segment, published=published, holds=pauses, late=late,
                peak_abs_torque_nm=peak_torque, jitter=jitter.summary())


def _save(events, images):
    base = Path(os.environ.get("XDG_STATE_HOME") or Path.home()/".local/state")
    folder = base / "bimanual-vla/rua"
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    outpath = folder / f"motion-{time.time_ns()}.jsonl"
    rows = [dict(t=t, stage=name, **fields) for t, name, fields in events]
    rows.append(dict(t=time.monotonic(), stage="summary", **replay(rows)))
    for i, data in enumerate(images):
        with open(outpath.with_suffix(f".{i}.jpg"), "xb", opener=_private) as out:
            out.write(data)
    with tempfile.NamedTemporaryFile(mode="w", dir=folder, delete=False) as out:
        for row in rows:
            out.write(json.dumps(row, default=lambda a: a.tolist(), allow_nan=False) + "\n")
    os.replace(out.name, outpath)
    for old in sorted(folder.glob("motion-*.jsonl"))[:-20]:
        for image in folder.glob(old.stem + ".*.jpg"):
            image.unlink(missing_ok=True)
        old.unlink(missing_ok=True)
    return str(outpath)


def _private(path, flags):
    return os.open(path, flags, 0o600)


@contextmanager
def session(stop):
    events, images = [], []
    token = _active.set((events, images))
    try:
        yield
    except Exception as exc:
        record("interrupted", error_type=type(exc).__name__)
        raise
    finally:
        failure = getattr(stop, "heartbeat_failure", None)
        if isinstance(failure, dict):
            record("ui_heartbeat_lost", **failure)
        _active.reset(token)
        if events:
            try:
                stop.motion_log = _save(events, images)
            except (OSError, ValueError, TypeError, AttributeError):
                stop.motion_log = "unavailable"


if __name__ == "__main__":
    import sys
    with Path(sys.argv[1]).open() as trace:
        print(json.dumps(replay(map(json.loads, trace)), indent=2))
