"""Check the client UI without physical devices, ADB or user configuration."""
from pathlib import Path
import tkinter as tk

import pytest

from bimanual_vla.collection import gui
from bimanual_vla.hardware_config import empty_config, role_selector


def test_camera_binding_updates_serial_but_never_persists_video_nodes():
    config = gui._hardware_set_selector(empty_config(), "right_wrist", "serial:original")
    changed = gui._hardware_set_selector(config, "right_wrist", "serial:new")
    assert role_selector(changed, "right_wrist") == "serial:new"
    resolved = gui._hardware_set_selector(changed, "right_wrist", "/dev/video2")
    assert role_selector(resolved, "right_wrist") == "serial:new"


def test_shared_editor_and_automatic_arm_defaults(tmp_path: Path, monkeypatch):
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Needs a Tk display (e.g. xvfb-run)")
    load, save = gui.load_gui_preferences, gui.save_gui_preferences
    prefs = tmp_path / "gui.json"
    save({"dataset_root": str(tmp_path / "episodes_piper_v21"),
          "deployment_record_root": str(tmp_path / "runs")}, prefs)
    monkeypatch.setattr(gui, "load_gui_preferences", lambda: load(prefs))
    monkeypatch.setattr(gui, "save_gui_preferences", lambda values: save(values, prefs))
    monkeypatch.setenv("BIMANUAL_VLA_HARDWARE_CONFIG", str(tmp_path / "hardware.json"))
    monkeypatch.setattr(gui.DataProcessPanel, "refresh_sources", lambda self: None)
    monkeypatch.setattr(gui, "messagebox", type("NoDialogs", (), {
        "showerror": lambda *args, **kwargs: pytest.fail(str(args)),
    }))
    config = empty_config()
    for role in ("left", "right", "left_wrist", "right_wrist", "overhead"):
        config = gui._hardware_set_selector(config, role, "serial:" + role)
    gui.save_hardware_config(config)

    def start(window):
        window.after = lambda *args: None
        app = gui.CollectorGUI(window)
        window.update()
        return app

    try:
        app = start(root)
        app.open_device_settings()
        root.update()
        assert app.device_back.winfo_ismapped()
        app.device_pending["Right CAN"].set("serial:updated")
        app.set_app_mode("inference")
        app.open_device_settings()
        root.update()
        assert app.device_page.winfo_ismapped() and not app.device_back.winfo_ismapped()
        app._set_arm_mode_from_display("Single arm")
        app._set_arm_side_from_display("Right")
        assert app.mode_display_vars[2].get() == "right"
        assert load(prefs)["collection_arm_mode"] == gui.SINGLE_ARM
        assert load(prefs)["collection_arm_side"] == "right"
        assert app.can_var.get() == "serial:right"
        app.device_pending["Right wrist"].set("serial:updated_wrist")
        app.device_pending["Camera rate (Hz)"].set("15")
        app.device_pending["Collection rate (Hz)"].set("10")
        app._apply_devices()
        assert not app._device_dirty
        root.destroy()
        root = tk.Tk()
        app = start(root)
        assert (app.arm_mode, app.arm_side) == (gui.SINGLE_ARM, "right")
        assert (app.can_var.get(), app.wrist_var.get()) == ("serial:updated", "serial:updated_wrist")
        assert (app.capture_fps, app.camera_fps) == (10, 15)
        app._set_arm_mode_from_display("Bimanual")
        assert app.inference_mode_selectors[1].instate(["disabled"])
        app._set_arm_mode_from_display("Single arm")
        assert app.arm_side == "right"
        app._set_connection_config_enabled(False)
        assert all(widget.instate(["disabled"]) for widget in app.device_editors)
    finally:
        root.destroy()
