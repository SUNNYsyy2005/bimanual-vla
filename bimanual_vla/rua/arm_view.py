"""Read-only CAN pose feed and interactive rig view for the calibration dialog."""
import threading
import time
import tkinter as tk

import numpy as np
from PIL import Image, ImageTk
from scipy.spatial.transform import Rotation

from . import mounts, right_arm, wrist


class ArmView:
    def __init__(self, parent, size, arm):
        self.size = size
        self.arm = arm
        self.canvas = tk.Canvas(parent, width=size[0], height=size[1], bg="#122231",
                                highlightthickness=0, cursor="fleur")
        self.canvas.pack(side="left", padx=(6, 0))
        self.angles = tk.StringVar(parent, "J1 – J6   ·   Waiting for feedback")
        self.coords = tk.StringVar(parent)
        self.can = tk.StringVar(parent, "CAN · Connecting")
        self.mount = self.fitted = self.board = None
        self.latest = None
        self.error = "Waiting for CAN"
        self.yaw, self.elevation, self.zoom = .25, .28, 1.
        self.last = None
        self.closed = threading.Event()
        self.canvas.bind("<ButtonPress-1>", self.drag_start)
        self.canvas.bind("<B1-Motion>", self.drag)
        self.canvas.bind("<Double-Button-1>", self.reset)
        for event in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.canvas.bind(event, self.scroll)
        self.canvas.bind("<Destroy>", lambda _: self.closed.set())
        threading.Thread(target=self.listen, daemon=True).start()
        self.canvas.after(60, self.update)

    def listen(self):
        while not self.closed.is_set():
            try:
                if not self.arm.startswith("serial:"):
                    raise ValueError("Bind right CAN in Devices")
                identity = right_arm.binding()
                if identity[0] != self.arm:
                    raise ValueError("Right CAN binding changed")
                mounts.meshes()
                check = time.monotonic()
                while not self.closed.is_set():
                    if time.monotonic() - check > 1:
                        if right_arm.binding() != identity:
                            raise ValueError("Right CAN changed")
                        check = time.monotonic()
                    q, eef = wrist.read_state(identity[1])
                    self.latest = (time.monotonic(), identity, q, eef, mounts.transforms(q))
                    self.closed.wait(.035)
            except Exception as exc:
                self.latest = None
                self.error = str(exc)
                self.closed.wait(.6)

    def sample(self, identity, frame_time, mount):
        state = self.latest
        if not state:
            raise ValueError(f"No CAN pose · {self.error}")
        if state[1] != identity:
            raise ValueError("CAN binding changed · restart calibration")
        lag = abs(state[0] - frame_time)
        if lag > .1:
            raise ValueError(f"Camera / CAN time difference {lag*1000:.0f} ms exceeds 100 ms")
        return state[4][mount] if mount else state[3]

    def update(self):
        if self.closed.is_set():
            return
        state = self.latest
        if state and time.monotonic() - state[0] < .3:
            _, identity, q, eef, transforms = state
            self.can.set(f"CAN · {identity[1]} · Live")
            self.angles.set("    ".join(f"J{i+1}  {x:+.1f}°" for i, x in enumerate(np.degrees(q[:6]))))
            t = transforms[self.mount] if self.mount else eef
            rpy = Rotation.from_matrix(t[:3, :3]).as_euler("xyz", degrees=True)
            self.coords.set(f"{self.mount or 'EEF'}    XYZ mm   " + "   ".join(f"{x:.1f}" for x in t[:3, 3]*1000)
                            + "     RPY °   " + "   ".join(f"{x:.1f}" for x in rpy))
            if self.last is None or not np.allclose(self.last, q, atol=.0003):
                self.draw(transforms)
                self.last = q
        else:
            self.can.set("CAN · Offline")
            self.last = None
            self.angles.set("J1 – J6   ·   No fresh data")
            self.coords.set("")
            self.canvas.delete("all")
            self.canvas.create_text(self.size[0]/2, self.size[1]/2, width=self.size[0]-32,
                                    text="CAN stale" if state else self.error, fill="#d8ebf8")
        self.canvas.after(85, self.update)

    def draw(self, transforms):
        image = mounts.render(transforms, self.mount, self.size, self.yaw, self.elevation, self.zoom,
                              self.fitted, self.board)
        self.photo = ImageTk.PhotoImage(Image.fromarray(image))
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.photo)
        self.canvas.create_text(12, 10, anchor="nw", text="RIGHT ARM   /   " + (self.mount or "EEF"),
                                fill="#c8deea")
        self.canvas.create_text(self.size[0]-12, self.size[1]-10, anchor="se", fill="#aac7d8",
                                text="Drag to orbit · Scroll to zoom")

    def drag_start(self, event):
        self.anchor = event.x, event.y

    def drag(self, event):
        x, y = getattr(self, "anchor", (event.x, event.y))
        self.yaw -= (event.x-x) * .012
        self.elevation = np.clip(self.elevation + (event.y-y) * .012, -1.52, 1.52)
        self.drag_start(event)
        self.last = None

    def scroll(self, event):
        self.zoom = np.clip(self.zoom * (1.12 if event.num == 4 or event.delta > 0 else 1/1.12), .6, 3.)
        self.last = None
        return "break"

    def reset(self, event=None):
        self.yaw, self.elevation, self.zoom = .25, .28, 1.
        self.last = None
