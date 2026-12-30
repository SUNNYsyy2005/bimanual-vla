"""Single outstanding depth check for manual return. No camera or CAN handles."""
from contextlib import contextmanager
import multiprocessing
import time
from types import SimpleNamespace

import numpy as np

from . import planning, rgbd
from .piper_limits import DRIVER_LIMITS, validated_limits


def _serve(pipe, buffers, limits):
    seq = 0
    try:
        DRIVER_LIMITS.set(validated_limits(limits))
        planning.robot()
        planning.surfaces()
        pipe.send((seq, None))
        while (request := pipe.recv()) is not None:
            seq, matrices, shapes, start, goal = request
            frames = {}
            for key, shape in shapes.items():
                raw = np.frombuffer(buffers[key], np.float32, count=int(np.prod(shape)))
                frames[key] = SimpleNamespace(points_xyz_m=raw.reshape(shape))
            views = SimpleNamespace(frames=frames, matrices=matrices)
            rgbd.check_depth(views)
            cloud = np.concatenate([rgbd.Views.cloud(views, key) for key in matrices])
            planning.check_route([start, goal], cloud)
            pipe.send((seq, None))
    except EOFError:
        pass
    except Exception as exc:
        pipe.send((seq, f"{type(exc).__name__}: {exc}"))
    finally:
        pipe.close()


@contextmanager
def monitor(limits, stop):
    # Spawn avoids inheriting the live SDK sockets and camera threads.
    ctx = multiprocessing.get_context("spawn")
    buffers = {key: ctx.RawArray("f", 640*360*3) for key in rgbd.LABELS.values()}
    parent, child = ctx.Pipe()
    proc = ctx.Process(target=_serve, args=(child, buffers, limits), daemon=True)
    seq = 0

    def receive(timeout):
        deadline = time.monotonic() + timeout
        while not parent.poll(.01):
            stop.check()
            if not proc.is_alive() or time.monotonic() >= deadline:
                raise RuntimeError("Return depth worker unavailable or timed out")
        stop.check()
        result, error = parent.recv()
        if result != seq:
            raise RuntimeError("Stale return depth result")
        if error:
            raise RuntimeError(error)

    def check(views, start, goal):
        nonlocal seq
        stop.check()
        shapes = {}
        for key, buf in buffers.items():
            raw = views.frames[key].points_xyz_m
            if raw.ndim != 3 or raw.shape[-1] != 3 or raw.size > len(buf) or raw.dtype != np.float32:
                raise ValueError("Unexpected return depth format")
            np.copyto(np.frombuffer(buf, np.float32, count=raw.size).reshape(raw.shape), raw)
            shapes[key] = raw.shape
        seq += 1
        parent.send((seq, views.matrices, shapes, start, goal))
        receive(.6)

    proc.start()
    child.close()
    try:
        receive(10.)
        yield check
    finally:
        try:
            parent.send(None)
        except OSError:
            pass
        parent.close()
        proc.join(.3)
        if proc.is_alive():
            proc.terminate()
            proc.join()
        proc.close()
