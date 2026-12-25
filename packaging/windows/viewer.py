"""Windows desktop entry point for offline NPZ playback."""
from argparse import Namespace
from pathlib import Path
import sys
import tempfile
import tkinter as tk
from tkinter import filedialog, messagebox

import cv2
import numpy as np
from PIL import Image, ImageTk

from bimanual_vla.data import viewer


def smoke_test():
    """Exercise file loading, native image extensions and Tcl/Tk in the frozen EXE."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "ep_0000.npz"
        frame = np.full((1, 24, 32, 3), (20, 150, 240), dtype=np.uint8)
        np.savez(path, timestamps=[0.0], images_cam_high=frame,
                 images_cam_left_wrist=frame, images_cam_right_wrist=frame,
                 joint_qpos=np.zeros((1, 14)))
        episode = viewer.load_episode(path)
        panel = viewer.make_panel(
            {name: frames[0] for name, frames in episode["cameras"].items()},
            episode["joint_qpos"][0], "Playback test", "Three cameras", 0, 1,
        )
        root = tk.Tk()
        root.withdraw()
        try:
            image = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(panel, cv2.COLOR_BGR2RGB)), master=root)
            if image.width() != viewer.PANEL_WIDTH or len(episode["cameras"]) != 3:
                raise RuntimeError("Episode rendering failed")
        finally:
            root.destroy()


def main(args):
    if args == ["--self-test"]:
        smoke_test()
        return 0
    if not args:
        root = tk.Tk()
        root.withdraw()
        try:
            path = filedialog.askopenfilename(
                parent=root, title="Open a Bimanual VLA episode", filetypes=[("Piper episode", "*.npz")]
            )
        finally:
            root.destroy()
        if not path:
            return 0
        args = [path]
    try:
        if len(args) != 1 or Path(args[0]).suffix.lower() != ".npz":
            raise ValueError("Choose one .npz episode.")
        viewer.run(Namespace(episode=args[0], save_video=None))
    except Exception as exc:
        messagebox.showerror("Bimanual VLA Viewer", str(exc))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
