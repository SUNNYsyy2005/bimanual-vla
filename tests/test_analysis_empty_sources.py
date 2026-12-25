"""Regression checks for interrupted runs and stale asynchronous load results."""
import tkinter as tk

import numpy as np
import pytest

from bimanual_vla.data import panel
from bimanual_vla.data.analysis import load_analysis_data


def run_folder(tmp_path, name, count):
    path = tmp_path / name
    path.mkdir()
    joints = np.zeros((count, 7 if count else 0))
    np.savez_compressed(path / "trajectory.npz", timestamp=np.arange(count, dtype=float),
                        qpos=joints, command_action=joints)
    return path


def test_header_status_and_empty_guard(tmp_path):
    empty = run_folder(tmp_path, "aborted", 0)
    assert panel._run_status(empty) == "Empty"
    assert panel._trajectory_problem(load_analysis_data(empty))
    one = run_folder(tmp_path, "short", 1)
    assert panel._run_status(one) == "1 point"
    assert panel._trajectory_problem(load_analysis_data(one)) is None
    damaged = tmp_path / "damaged"
    damaged.mkdir()
    (damaged / "trajectory.npz").write_bytes(b"broken")
    assert panel._run_status(damaged) == "Check"
    np.savez(damaged / "trajectory.npz", qpos=np.empty((0, 7)))
    assert panel._run_status(damaged) == "Check"


@pytest.mark.parametrize("stamps", [[], [0, np.nan], [2, 1]])
def test_unusable_episode_timeline(tmp_path, stamps):
    path = tmp_path / "ep_0001.npz"
    np.savez(path, timestamps=stamps, state=np.zeros((2, 7)))
    assert panel._trajectory_problem(load_analysis_data(path))


def test_empty_and_stale_load_do_not_replace_current_recording(tmp_path, monkeypatch):
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Needs a Tk display (e.g. xvfb-run)")
    monkeypatch.setattr(panel.DataProcessPanel, "refresh_sources", lambda self: None)
    app = panel.DataProcessPanel(root, lambda: [tmp_path])
    empty = run_folder(tmp_path, "empty", 0)
    one = run_folder(tmp_path, "one", 1)
    good = run_folder(tmp_path, "good", 12)
    broken = tmp_path / "ep_0002.npz"
    broken.write_bytes(b"broken")
    app.displayed_sources = [empty, one, good, broken]
    callbacks = []
    try:
        # Deliver load completions out of order without changing playback's own thread.
        with monkeypatch.context() as mock:
            mock.setattr(app, "after", lambda delay, callback: callbacks.append(callback))
            mock.setattr(panel.threading.Thread, "start", lambda thread: thread.run())
            app._load_source(empty)
            app._load_source(good)
            app._load_source(good)
            assert len(callbacks) == 2
        callbacks[1]()
        callbacks[0]()
        assert app.data.path == good and app.playback.data is app.data
        app._apply_loaded_source(load_analysis_data(empty))
        app.apply_range()
        assert app.data is None and app.playback.data is None
        assert not app.chart_series and not app.playback.images
        assert app.playback.play.instate(["disabled"])
        assert "No trajectory samples" in app.status_var.get()
        app._apply_loaded_source(load_analysis_data(one))
        assert app.data.sample_count == 1 and app.playback.play.instate(["disabled"])
        with monkeypatch.context() as mock:
            mock.setattr(app, "after", lambda delay, callback: callbacks.append(callback))
            mock.setattr(panel.threading.Thread, "start", lambda thread: thread.run())
            app._load_source(broken)
        callbacks[-1]()
        assert app.data is None and "Cannot read recording" in app.status_var.get()
        app._apply_loaded_source(load_analysis_data(good))
        assert app.data.path == good and app.playback.play.instate(["!disabled"])
    finally:
        root.destroy()
