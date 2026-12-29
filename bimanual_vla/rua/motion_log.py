"""Numeric flight records only. File I/O happens after the episode stops."""
from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
import json
import os
from pathlib import Path
import tempfile
import time

_active = ContextVar("rua_motion_log", default=None)


def record(stage, **numbers):
    state = _active.get()
    if state is not None:
        events, ticks = state
        row = (time.monotonic(), stage, numbers)
        if stage in ("tick", "settle"):
            ticks.append(row)
        else:
            events.append(row)


@contextmanager
def session(stop):
    events, ticks = deque(maxlen=256), deque(maxlen=64)
    token = _active.set((events, ticks))
    try:
        yield
    except Exception as exc:
        # No free-form exceptions: they can include model output or credentials.
        record("interrupted", error_type=type(exc).__name__)
        raise
    finally:
        _active.reset(token)
        if events or ticks:
            try:
                base = Path(os.environ.get("XDG_STATE_HOME") or Path.home()/".local/state")
                folder = base / "bimanual-vla/rua"
                folder.mkdir(mode=0o700, parents=True, exist_ok=True)
                rows = sorted([*events, *ticks], key=lambda row: row[0])
                with tempfile.NamedTemporaryFile(mode="w", dir=folder, delete=False) as out:
                    for stamp, name, fields in rows:
                        out.write(json.dumps(dict(t=stamp, stage=name, **fields),
                                             default=lambda a: a.tolist(), allow_nan=False) + "\n")
                outpath = folder / f"motion-{time.time_ns()}.jsonl"
                os.replace(out.name, outpath)
                stop.motion_log = str(outpath)
                for old in sorted(folder.glob("motion-*.jsonl"))[:-20]:
                    old.unlink(missing_ok=True)
            except (OSError, ValueError, TypeError, AttributeError):
                stop.motion_log = "unavailable"
