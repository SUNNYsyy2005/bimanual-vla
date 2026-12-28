"""Modal calibration workspace shared by Devices and Remote RUA."""
from collections import deque
import json
import os
import queue
import subprocess
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from . import mounts, right_arm, rgbd, wrist
from .arm_view import ArmView


class CalibrationWindow(tk.Toplevel):
    def __init__(self, parent, devices):
        super().__init__(parent)
        self.title("Camera calibration · Right Piper")
        if parent.winfo_viewable():
            self.transient(parent)
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.devices = dict(devices)
        self.worker = None
        self.closing = False
        self.stop = threading.Event()
        self.queue = queue.Queue(maxsize=1)
        self.samples = []
        self.solution = None
        self.mount_name = tk.StringVar(self, "Stationary board")
        self.coverage = tk.StringVar(self)
        self.hint = tk.StringVar(self)
        self.overhead = False
        self.current = None
        self.auto = tk.BooleanVar(self, False)
        self.sampler = wrist.AutoSampler()
        self.camera = tk.StringVar(self, "Right wrist")
        self.board = tk.StringVar(self, "3 × 3 grid")
        self.status = tk.StringVar(self)
        self.saved = tk.StringVar(self)
        self.progress = tk.StringVar(self)
        self.last_issue = tk.StringVar(self)
        self.frame_issue = ""
        self.instructions = tk.StringVar(self)
        body = ttk.Frame(self, padding=16)
        body.pack(fill="both", expand=True)
        header = ttk.Frame(body)
        header.pack(fill="x")
        self.switches = []
        for label, var, values in (("Camera", self.camera, ["Right wrist", "Overhead"]),
                                   ("Board", self.board, ["3 × 3 grid", "3 × 1 strip", "Single ID 0"]),
                                   ("Mount", self.mount_name, list(mounts.MOUNTS))):
            ttk.Label(header, text=label).pack(side="left", padx=(0, 6))
            menu = ttk.Combobox(header, state="readonly", textvariable=var, values=values, width=19)
            menu.pack(side="left", padx=(0, 18))
            menu.bind("<<ComboboxSelected>>", self.refresh)
            self.switches.append(menu)
        ttk.Button(header, text="Open print PDF", command=self.print_file).pack(side="right")
        self.binding_label = ttk.Label(body, foreground="#51687c")
        self.binding_label.pack(anchor="w", pady=(10, 2))
        ttk.Label(body, textvariable=self.saved, foreground="#04766a").pack(anchor="w")
        ttk.Label(body, textvariable=self.instructions, wraplength=740).pack(anchor="w", pady=8)
        panels = ttk.Frame(body)
        panels.pack(fill="x")
        width = max(510, min(760, int((self.winfo_screenwidth() - 94) * .60),
                             (self.winfo_screenheight()-415)*16//9))
        self.size = (width, width * 9 // 16)
        self.view = tk.Canvas(panels, width=width, height=self.size[1], bg="#102333", highlightthickness=0)
        self.view.pack(side="left")
        self.rig = ArmView(panels, (max(350, int(width*.67)), self.size[1]), self.devices["right"])
        row = ttk.Frame(body)
        row.pack(fill="x", pady=(8, 2))
        ttk.Label(row, textvariable=self.rig.can, foreground="#04766a").pack(side="left")
        ttk.Label(row, textvariable=self.rig.angles).pack(side="left", padx=18)
        ttk.Label(body, textvariable=self.rig.coords, foreground="#175d79").pack(anchor="w")
        ttk.Label(body, textvariable=self.hint, foreground="#905501").pack(anchor="w", pady=(4, 0))
        ttk.Label(body, textvariable=self.status, wraplength=810).pack(anchor="w", pady=6)
        ttk.Label(body, textvariable=self.coverage, foreground="#175d79").pack(anchor="w", pady=(0, 3))
        self.bar = ttk.Progressbar(body, maximum=wrist.TOTAL)
        self.bar.pack(fill="x")
        ttk.Label(body, textvariable=self.progress, foreground="#175d79", wraplength=730).pack(anchor="w", pady=6)
        ttk.Label(body, textvariable=self.last_issue, foreground="#a34315", wraplength=830).pack(
            anchor="w", pady=(0, 4))
        actions = ttk.Frame(body)
        actions.pack(fill="x")
        self.buttons = []
        for label, command in (("Start camera", self.start), ("Capture pose", self.add),
                               ("Undo", self.undo), ("Validate & save", self.save), ("Close", self.close)):
            btn = ttk.Button(actions, text=label, command=command)
            btn.pack(side="left", padx=(0, 8))
            self.buttons.append(btn)
        self.auto_button = ttk.Checkbutton(actions, text="Auto capture", variable=self.auto,
                                           command=self.toggle_auto)
        self.auto_button.pack(side="left", padx=(6, 0))
        self.reset_button = ttk.Button(actions, text="Reset session", command=self.reset_session)
        self.reset_button.pack(side="right")
        self.refresh()
        self.grab_set()
        self.focus_set()
        # Intercept Space before TButton can invoke a focused Undo/Close/Save button.
        self.bind("<KeyPress-space>", self.space)
        for widget in self.buttons:
            widget.bind("<KeyPress-space>", self.space)

    def toggle_auto(self):
        self.sampler.reset()
        self.controls()

    def space(self, event):
        if self.worker and not self.closing:
            self.add()
        return "break"

    def print_file(self):
        name = {"strip": "Piper-AprilStrip-3x1-A4.pdf", True: "Piper-AprilGrid-3x3-A4.pdf",
                False: "Piper-AprilTag-ID0-50mm-A4.pdf"}[self.grid_board]
        try:
            subprocess.Popen(["xdg-open", str(rgbd.DEFAULT.parent / name)], env={
                k: v for k, v in os.environ.items() if k != "LD_LIBRARY_PATH"})
        except OSError as exc:
            messagebox.showerror("Open PDF", str(exc), parent=self)

    def refresh(self, event=None):
        self.samples.clear()
        self.last_issue.set("")
        self.frame_issue = ""
        self.auto.set(False)
        self.sampler.reset()
        self.solution = None
        previous = self.overhead
        self.overhead = self.camera.get() == "Overhead"
        if previous != self.overhead:
            self.board.set("3 × 1 strip" if self.overhead else "3 × 3 grid")
            self.mount_name.set(next(iter(mounts.MOUNTS)) if self.overhead else "Stationary board")
        self.grid_board = {"3 × 3 grid": True, "3 × 1 strip": "strip", "Single ID 0": False}[self.board.get()]
        self.mount = mounts.MOUNTS[self.mount_name.get()] if self.overhead else None
        self.rig.mount = self.mount
        self.rig.reset()
        self.hint.set(mounts.GUIDES[self.mount][1] + " · Guide only, fit determines the offset"
                      if self.mount else "Fixed tabletop board · the right wrist camera moves with the arm")
        self.serial = self.devices["overhead" if self.overhead else "right_wrist"].removeprefix("serial:")
        self.arm = self.devices["right"]
        self.binding_label.configure(text=f"{self.camera.get()}  ·  {self.serial or 'Unbound'}     Right CAN  ·  {self.arm}")
        self.instructions.set(("Overhead: fix the board on the highlighted link only. Keep the camera stationary."
                               if self.overhead else "Right wrist: fix the board flat on the table. Keep it stationary.")
                              + "  Vary the arm angle about two axes. Hold still before each capture. Read-only.")
        self.view.delete("all")
        self.view.create_text(self.size[0]/2, self.size[1]/2, fill="#b8dce7",
                              text="Start camera to check tag visibility")
        self.status.set("At least 2 strip tags · 32 mm each · 40 mm pitch" if self.grid_board == "strip"
                        else "3 or more non-collinear tags · 40 mm each · 52 mm pitch" if self.grid_board
                        else "AprilTag 36h11 · ID 0 · 50 mm black edge")
        self.output = None
        try:
            self.output = rgbd.profile_path(self.camera.get(), self.serial, self.arm)
            self.saved.set("No calibration for this pairing")
            if self.output.exists():
                rgbd.calibration(self.output, self.serial, not self.overhead)
                info = json.loads(self.output.read_text())
                if info["right_can"] != self.arm:
                    raise ValueError("Saved CAN mismatch")
                self.saved.set("Saved · " + ("Imported from depth · verify mounting" if info.get("source")
                                           else "Validated · " + info.get("board", "") + " · " + info["frames"].get("mount", "EEF")))
        except (ValueError, OSError, KeyError) as exc:
            self.saved.set(str(exc))
        self.controls()

    def controls(self):
        active = self.worker is not None
        for menu in self.switches:
            menu.configure(state="disabled" if active or self.samples else "readonly")
        if not self.overhead:
            self.switches[2].configure(state="disabled")
        n = len(self.samples)
        self.solution = None
        first, second = wrist.coverage(self.samples, self.overhead)
        if n >= wrist.TOTAL:
            self.auto.set(False)
        self.auto_button.configure(state="normal" if n < wrist.TOTAL else "disabled")
        if n < 3:
            guidance = "Collect distinct orientations"
        elif second < .35:
            guidance = ("Vary J1 and J2 independently" if self.mount == "link2" else
                        "Vary J1 and shoulder or elbow pitch" if self.mount == "link3" else
                        "Tilt about another axis")
        else:
            guidance = "Rotation coverage OK"
        self.coverage.set(f"Rotation spread   {first:.2f} / {second:.2f}   ·   {guidance}")
        if n == wrist.TOTAL:
            try:
                hand, reference, metrics = wrist.fit(self.samples, self.overhead)
                self.solution = hand, reference
                mm, deg = metrics[wrist.TRAIN:].mean(0)
                self.coverage.set(f"Validation   {mm:.2f} mm / {deg:.2f}°   ·   Amber = predicted board outline")
            except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
                self.coverage.set(str(exc)[:120])
        self.rig.fitted = self.solution[1] if self.solution and self.overhead else None
        self.rig.board = self.grid_board
        self.rig.last = None
        self.bar.configure(value=n)
        self.show_progress("Auto capture armed · hold still" if self.auto.get() else "")
        for btn, enabled in zip(self.buttons, (self.output and not active, active and n < wrist.TOTAL,
                                               n > 0, self.solution is not None, True)):
            btn.configure(state="normal" if enabled else "disabled")

    def show_progress(self, detail):
        n = len(self.samples)
        phase = "Fit" if n < wrist.TRAIN else "Holdout" if n < wrist.TOTAL else "Complete"
        self.progress.set(f"{n} / {wrist.TOTAL} poses   ·   {phase}" + (f"   ·   {detail}" if detail else ""))

    def blocked(self, reason):
        self.show_progress("Not captured · " + reason)
        self.last_issue.set(f"Last interruption at pose {len(self.samples) + 1} · {reason}")

    def start(self):
        try:
            self.identity = right_arm.binding()
            if self.identity[0] != self.arm:
                raise ValueError("Apply the current right CAN binding in Devices first")
        except (ValueError, RuntimeError, OSError) as exc:
            self.status.set(str(exc))
            return
        self.current = None
        self.queue = queue.Queue(maxsize=1)
        self.status.set("Opening camera…")
        self.worker = threading.Thread(target=self.capture_loop, daemon=True)
        self.worker.start()
        self.controls()
        self.after(40, self.poll)

    def post(self, image, text, sample, stamp, residual, reason="", warming=False):
        if self.queue.empty():
            self.queue.put_nowait((image, text, sample, stamp, residual, reason, warming))

    def capture_loop(self):
        pipe = None
        try:
            import pyrealsense2 as rs
            history = deque(maxlen=10)
            config = rs.config()
            config.enable_device(self.serial)
            config.enable_stream(rs.stream.color, 1280, 720, rs.format.rgb8, 15)
            candidate = rs.pipeline()
            profile = candidate.start(config)
            pipe = candidate
            intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
            params = cv2.aruco.DetectorParameters()
            params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
            dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
            detector = cv2.aruco.ArucoDetector(dictionary, params)
            contour_params = cv2.aruco.DetectorParameters()
            contour_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_CONTOUR
            contour = cv2.aruco.ArucoDetector(dictionary, contour_params)
            while not self.stop.is_set():
                frame = pipe.wait_for_frames(1500).get_color_frame()
                stamp = time.monotonic()
                image = np.asarray(frame.get_data()).copy()
                gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
                corners, ids, _ = detector.detectMarkers(gray)
                sample = tag = prediction = None
                reason, warming = "", False
                residual = np.inf
                try:
                    arm = self.rig.sample(self.identity, stamp, self.mount)
                    solution = self.solution
                    if solution:
                        prediction = wrist.predict(arm, *solution, self.overhead)
                    if ids is None:
                        raise ValueError("No tag visible")
                    cv2.aruco.drawDetectedMarkers(image, corners, ids)
                    (tag, count, residual), info = wrist.estimate_frame(
                        gray, corners, ids, intr, self.grid_board, contour)
                    history.append((arm, tag))
                    text = f"{count} tags · {residual:.2f} px · "
                    if info.get("contour"):
                        text += "contour · "
                    if "raw_mean" in info:
                        text += f"edge corrected from {info['raw_mean']:.2f} px · "
                except (ValueError, RuntimeError, OSError, cv2.error) as exc:
                    history.clear()
                    text = reason = str(exc)
                else:
                    try:
                        sample = wrist.stable_sample(history)
                        if prediction is not None:
                            mm, deg = wrist.error(prediction, tag)
                            text += f"Live check   {mm:.2f} mm / {deg:.2f}°"
                        else:
                            text += "Stable"
                    except ValueError as exc:
                        reason = str(exc)
                        warming = len(history) < 8
                        text += reason
                mounts.overlay(image, intr, tag, prediction, self.grid_board)
                self.post(Image.fromarray(image).resize(self.size), text, sample, stamp, residual, reason, warming)
        except Exception as exc:
            self.failure = str(exc)
        finally:
            if pipe:
                pipe.stop()

    def poll(self):
        if not self.worker.is_alive():
            self.worker = self.current = None
            if self.closing:
                self.destroy()
                return
            if self.stop.is_set():
                self.stop.clear()
                self.refresh()
                return
            self.status.set(getattr(self, "failure", "Camera stopped"))
            self.auto.set(False)
            self.controls()
            self.blocked(self.status.get())
            return
        if not self.closing and not self.queue.empty():
            image, text, sample, stamp, residual, reason, warming = self.queue.get_nowait()
            self.frame_issue = reason
            self.current = (sample, stamp)
            self.photo = ImageTk.PhotoImage(image)
            self.view.delete("all")
            self.view.create_image(0, 0, image=self.photo, anchor="nw")
            self.status.set(text)
            if self.auto.get() and not self.stop.is_set():
                self.auto_frame(sample, stamp, residual, reason or text, warming)
        elif (self.auto.get() and self.current and time.monotonic() - self.current[1] > .3
              and not self.stop.is_set()):
            self.current = None
            self.sampler.reset()
            self.blocked("No fresh camera frame for 300 ms · check the camera")
        self.after(40, self.poll)

    def auto_frame(self, sample, stamp, residual, reason, warming):
        age = time.monotonic() - stamp
        if age > .3:
            self.sampler.reset()
            self.blocked(f"Frame is {age*1000:.0f} ms old · limit 300 ms")
        elif self.sampler.ready(sample, stamp, residual):
            self.add(automatic=True)
        elif sample is None:
            if warming:
                self.show_progress(reason)
            else:
                self.blocked(reason)
        elif self.sampler.reason:
            self.blocked(self.sampler.reason)
        elif not self.sampler.attempted:
            remaining = max(0., .30 - (stamp - self.sampler.since))
            self.show_progress(f"Stable · settling for {remaining:.2f} s")

    def add(self, automatic=False):
        if len(self.samples) >= wrist.TOTAL or self.closing or self.stop.is_set():
            return
        if not self.current or time.monotonic() - self.current[1] > .3:
            self.blocked("No fresh frame within 300 ms")
            return
        if self.current[0] is None:
            self.blocked(self.frame_issue or self.status.get())
            return
        sample = self.current[0]
        try:
            if right_arm.binding() != self.identity:
                raise ValueError("CAN binding changed. Restart calibration.")
        except (OSError, RuntimeError, ValueError) as exc:
            self.blocked(str(exc))
            self.sampler.reset()
            return
        issue = wrist.sample_issue(self.samples, sample, self.overhead, automatic)
        if issue:
            self.blocked(issue)
            return
        self.last_issue.set("")
        self.samples.append(sample)
        self.controls()
        if self.auto.get():
            self.show_progress(f"Captured pose {len(self.samples)} · change the viewpoint")

    def undo(self):
        self.last_issue.set("")
        self.auto.set(False)
        self.sampler.reset()
        if self.samples:
            self.samples.pop()
        self.controls()

    def save(self):
        try:
            if right_arm.binding() != self.identity:
                raise ValueError("CAN binding changed")
            if self.output.exists() and not messagebox.askyesno(
                    "Replace calibration?", f"Replace {self.camera.get()} profile for {self.serial}?",
                    default="no", parent=self):
                return
            score = wrist.save(self.samples, self.serial, self.identity, self.output, self.overhead, self.grid_board, self.mount or "eef")
            messagebox.showinfo("Saved", f"Validation mean: {score[0]:.2f} mm / {score[1]:.2f}°\n{self.output}", parent=self)
            self.close()
        except (OSError, ValueError, RuntimeError, cv2.error) as exc:
            messagebox.showerror("Calibration rejected", str(exc), parent=self)

    def reset_session(self):
        self.auto.set(False)
        if self.samples and not messagebox.askyesno("Reset session?", "Discard unsaved poses and stop the camera?",
                                                   default="no", parent=self):
            return
        self.current = self.solution = None
        if self.worker:
            self.stop.set()
            for btn in self.buttons[:-1]:
                btn.configure(state="disabled")
        else:
            self.refresh()

    def close(self):
        self.rig.closed.set()
        self.auto.set(False)
        self.closing = True
        self.stop.set()
        if not self.worker:
            self.destroy()
        else:
            self.status.set("Releasing camera…")
            for btn in self.buttons:
                btn.configure(state="disabled")
