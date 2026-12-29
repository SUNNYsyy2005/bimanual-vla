"""RUA preview, reviewed right-arm steps and explicitly started live tasks."""
from contextlib import nullcontext
import json
import queue
import tempfile
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText
from pathlib import Path

from PIL import Image, ImageTk

from . import client, credentials, segmentation, episode, rgbd

AUTONOMOUS_LABEL = "Start autonomous right arm…  ·  Fast-RUA + RGB-D"


class RuaPanel:
    def __init__(self, container, sidebar, cameras, on_busy, calibrate=None, *, prompt_path=None,
                 home_path=None):
        self.task = episode.Episode()
        self.cameras = cameras
        self.on_busy = on_busy
        self.busy = self.awaiting_frame = False
        self.observation = self.pending = self.stop_event = None
        self.right_mode = tk.BooleanVar()
        self.collision_check = tk.BooleanVar(value=True)
        self.token = self.model = ""
        self.live = self.timer = self.frame_key = None
        self.live_images = {}
        self.reference = {}
        self.sam = segmentation.LocalSAM()
        self.target = tk.StringVar()
        self.sam_mode = tk.StringVar(value="Auto")
        self.cached_targets = None
        self.follow = tk.BooleanVar()
        self.repeat_timer = None
        self.focus_view = None
        self.tiles = []
        self.images = {}
        self.display = ttk.Frame(container, padding=(8, 5))
        self.display.columnconfigure(0, weight=1)
        self.display.rowconfigure(0, weight=4)
        self.display.rowconfigure(2, weight=2)
        self.canvas = tk.Canvas(self.display, bg="#101e2b", highlightthickness=0, width=1, height=1)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", self._draw)
        self.canvas.bind("<Button-1>", self._select_view)
        bar = ttk.Frame(self.display)
        bar.grid(row=1, column=0, sticky="ew", pady=8)
        bar.columnconfigure(1, weight=1)
        modes = ttk.Frame(bar)
        modes.grid(row=0, column=0, sticky="w")
        ttk.Label(modes, text="SAM3").pack(side="left", padx=(0, 5))
        switches = []
        for mode in ("Auto", "Manual", "Off"):
            switch = ttk.Radiobutton(modes, text=mode, variable=self.sam_mode, value=mode)
            switch.pack(side="left", padx=3)
            switches.append(switch)
        target = self.target_entry = ttk.Entry(bar, textvariable=self.target, width=9)
        target.grid(row=0, column=1, sticky="ew", padx=6)
        target.grid_remove()
        self.legend = ttk.Frame(bar)
        self.legend.grid(row=1, column=0, columnspan=3, sticky="ew")
        self.sam_mode.trace_add("write", self._invalidate)
        self.next_button = ttk.Checkbutton(bar, text="Auto preview · 3 s", variable=self.follow, command=self._cancel_repeat,
                                           state="disabled")
        self.next_button.grid(row=0, column=2, padx=(6, 0))
        self.output = ScrolledText(self.display, height=4, width=1, wrap="word", relief="flat",
                                   bg="#eff5f8", fg="#142b40", padx=14, pady=12, state="disabled")
        self.output.grid(row=2, column=0, sticky="nsew")

        actions = self.actions = ttk.Frame(self.display)
        actions.grid(row=3, column=0, sticky="ew", pady=(8, 0))
        actions.columnconfigure(0, weight=1)
        self.review = ttk.Button(actions, text="Review right step…", command=self._review, state="disabled")
        self.review.grid(row=0, column=0, sticky="ew")
        self.stop = tk.Button(actions, text="STOP", bg="#ac2637", fg="white", padx=16,
                              state="disabled", command=self.cancel)
        self.stop.grid(row=0, column=1, padx=(8, 0))
        actions.grid_remove()
        self.side = ttk.Frame(sidebar)
        self.side.columnconfigure(0, weight=1)
        self.side.rowconfigure(3, weight=1)
        auth = ttk.LabelFrame(self.side, text="Fast-RUA Dashboard", padding=(8, 2))
        auth.grid(row=0, column=0, sticky="ew")
        auth.columnconfigure(1, weight=1)
        self.url = tk.StringVar(value=client.DEFAULT_URL)
        self.user = tk.StringVar(value="root1")
        self.secret = tk.StringVar()
        self.controls = []
        for row, (label, var) in enumerate((("Address", self.url), ("Username", self.user),
                                            ("Password / token", self.secret))):
            ttk.Label(auth, text=label).grid(row=row, column=0, sticky="w", padx=(0, 10))
            entry = ttk.Entry(auth, textvariable=var, show="*" if row == 2 else "")
            entry.grid(row=row, column=1, sticky="ew", pady=1)
            self.controls.append(entry)
        self.url.trace_add("write", self._forget)
        self.user.trace_add("write", self._forget)
        ttk.Label(auth, text="Blank secret: saved token or root1 SSH. API token: blank username.", foreground="#51687c").grid(
            row=3, column=0, columnspan=2, sticky="w", pady=1)
        login = ttk.Button(auth, text="Connect / check status", command=self._connect)
        login.grid(row=4, column=1, sticky="ew", pady=(2, 0))
        forget = ttk.Button(auth, text="Forget token", command=self._clear_token)
        forget.grid(row=4, column=0, sticky="ew", pady=(2, 0))
        self.controls.append(forget)
        self.status = tk.StringVar(value="Disconnected")
        ttk.Label(self.side, textvariable=self.status, foreground="#06675e", wraplength=465).grid(
            row=1, column=0, sticky="w", pady=4)
        source = ttk.LabelFrame(self.side, text="Observation", padding=8)
        source.grid(row=2, column=0, sticky="ew")
        source.columnconfigure((0, 1, 2), weight=1)
        files = ttk.Button(source, text="Open images…", command=self._open)
        self.live_button = ttk.Button(source, text="Start live", command=self._toggle_live)
        camera = self.snapshot_button = ttk.Button(source, text="Snapshot", command=self._snapshot)
        clear = ttk.Button(source, text="Clear", command=self._clear)
        for col, button in enumerate((self.live_button, camera, files, clear)):
            button.grid(row=0, column=col, sticky="ew", padx=2)
        if calibrate:
            self.calibrate_button = ttk.Button(source, text="Camera calibration…", command=calibrate)
            self.calibrate_button.grid(row=1, column=0, columnspan=4, sticky="ew", padx=2, pady=(5, 0))
            self.controls.append(self.calibrate_button)
        prompt = ttk.LabelFrame(self.side, text="Instruction", padding=8)
        prompt.grid(row=3, column=0, sticky="nsew", pady=5)
        self.instruction = ScrolledText(prompt, height=2, width=1, wrap="word", relief="flat",
                                        bg="#eff5f8", fg="#142b40", padx=10, pady=8)
        self.instruction.pack(fill="both", expand=True)
        self.tools = tk.BooleanVar()
        options = ttk.Frame(self.side)
        options.grid(row=4, column=0, sticky="ew")
        tools = self.tool_button = ttk.Checkbutton(options, text="Tool proposals", variable=self.tools)
        tools.pack(side="left")
        collision = self.collision_button = ttk.Checkbutton(options, text="Collision check",
                                                            variable=self.collision_check)
        collision.pack(side="left", padx=(8, 0))
        right = ttk.Checkbutton(options, text="Right arm · single step", variable=self.right_mode,
                                command=self._mode)
        right.pack(side="right")
        self.hint = ttk.Label(self.side, text="Preview only. Send uploads images.",
                              foreground="#51687c", wraplength=475)
        self.hint.grid(row=5, column=0, sticky="w", pady=6)
        self.selected = False
        self.prompt_path = prompt_path
        self.target.trace_add("write", self._invalidate)
        self.instruction.bind("<<Modified>>", self._edited)
        self.instruction.edit_modified(False)
        self.send = ttk.Button(self.side, text="Send preview", style="Accent.TButton", command=self._send,
                               state="disabled")
        self.send.grid(row=6, column=0, sticky="ew")
        self.autorun = ttk.Button(self.side, text=AUTONOMOUS_LABEL,
                                  command=self._autonomous, state="disabled")
        self.autorun.grid(row=7, column=0, sticky="ew", pady=(6, 0))
        self.controls.extend((login, files, camera, clear, self.instruction, tools, collision, right,
                              self.live_button, target, *switches))
        self.home_path = home_path
        if home_path is not None:
            self.home_button = ttk.Button(self.side, text="Return right arm to saved home…",
                                          command=self._return_home)
            self.home_button.grid(row=8, column=0, sticky="ew", pady=(6, 0))
            self.controls.append(self.home_button)
        self._load_prompts()

    def _cancel_repeat(self):
        if self.repeat_timer is not None:
            self.display.after_cancel(self.repeat_timer)
            self.repeat_timer = None

    def _repeat_preview(self):
        self.repeat_timer = None
        if self.follow.get() and self.live and not self.right_mode.get():
            self._send()

    def _legend(self, entries=()):
        for widget in self.legend.winfo_children():
            widget.destroy()
        for i, (color, text) in enumerate(entries):
            item = ttk.Frame(self.legend)
            item.grid(row=i // 3, column=i % 3, sticky="w", padx=(0, 10), pady=(4, 0))
            tk.Frame(item, background=color, width=11, height=11).pack(side="left")
            ttk.Label(item, text=text, wraplength=185).pack(side="left", padx=4)

    def _invalidate(self, *_):
        if self.stop_event is not None:
            self.cancel()
        self.task.reset()
        self.cached_targets = None
        self._legend()
        if self.sam_mode.get() == "Manual":
            self.target_entry.grid()
        else:
            self.target_entry.grid_remove()
        self._cancel_repeat()
        self.pending = None
        self.reference = {}
        self._draw()
        self._refresh()

    def _clear(self):
        self._stop_live()
        self._show({})
        self.sam.close()

    def _prompts(self):
        return {"instruction": self.instruction.get("1.0", "end-1c"), "target": self.target.get()}

    def _preferences(self):
        data = dict(self._prompts(), selected=self.selected, user=self.user.get(), sam_mode=self.sam_mode.get(),
                    tools=self.tools.get(), right_mode=self.right_mode.get(),
                    collision_check=self.collision_check.get())
        try:
            data["url"] = client.dashboard_url(self.url.get())
        except ValueError:
            pass  # Never persist embedded credentials or query strings.
        return data

    def _load_prompts(self):
        if self.prompt_path is None:
            return
        try:
            data = json.loads(self.prompt_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                for key in ("instruction", "target"):
                    if not isinstance(data.get(key), str) or "\x00" in data[key]:
                        data[key] = ""
                self.instruction.insert("1.0", data["instruction"])
                if data["target"]:
                    self.target.set(data["target"])
                self.selected = data.get("selected") is True
                if isinstance(data.get("url"), str):
                    self.url.set(client.dashboard_url(data["url"]))
                if isinstance(data.get("user"), str) and "\x00" not in data["user"]:
                    self.user.set(data["user"])
                if data.get("sam_mode") in ("Auto", "Manual", "Off"):
                    self.sam_mode.set(data["sam_mode"])
                self.collision_check.set(data.get("collision_check") is not False)
                self.tools.set(data.get("tools") is True)
                if data.get("right_mode") is True:
                    self.right_mode.set(True)
                    self._mode()
        except (OSError, ValueError):
            pass
        self.saved_prompts = self._preferences()

    def _save_prompts(self):
        if self.prompt_path is None:
            return
        data = self._preferences()
        if data == self.saved_prompts:
            return
        folder = self.prompt_path.parent
        temp = None
        try:
            folder.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=folder, delete=False) as f:
                temp = Path(f.name)
                json.dump(data, f, ensure_ascii=False)
            temp.replace(self.prompt_path)
            self.saved_prompts = data
        except OSError as exc:
            if temp is not None:
                temp.unlink(missing_ok=True)
            messagebox.showwarning("Remote RUA", f"Could not save settings: {exc}", parent=self.side)

    def leave(self):
        self._stop_live()
        self._show({})
        self.sam.close()
        self._save_prompts()

    def _stop_live(self):
        if self.stop_event is not None:
            self.cancel()
        self.task.reset()
        self._cancel_repeat()
        self.follow.set(False)
        if self.timer is not None:
            self.display.after_cancel(self.timer)
            self.timer = None
        live, self.live = self.live, None
        self.live_images = {}
        self.frame_key = None
        self.live_button.configure(text="Start live")
        if live:
            live.close()
            self._show({})

    def _toggle_live(self):
        if self.live:
            self._stop_live()
            return
        from .live import LiveCamera
        self._show({})
        selectors, fps = self.cameras()

        def opened(stream):
            self.live = stream
            self.live_button.configure(text="Stop live")
            kind = "RGB-D · right base" if isinstance(stream, rgbd.Stream) else "RGB only"
            self._write(f"{kind} · Send takes a new frame. Manual accepts comma-separated names.")
            self._tick()

        def start():
            stream = rgbd.Stream if rgbd.configured(selectors) else LiveCamera
            return stream(selectors, fps).start()
        self._run("Opening cameras…", start, opened)

    def _tick(self):
        self.timer = None
        if not self.live:
            return
        try:
            self.frame_key, images = self.live.preview(self.frame_key)
        except RuntimeError as exc:
            if hasattr(self.stop_event, "reason") and not self.stop_event.reason:
                self.stop_event.reason = f"Camera interrupted · {exc}"
            self.cancel()
            self._stop_live()
            self._write(str(exc))
            return
        if images:
            self.live_images = images
            self._draw()
        self.timer = self.display.after(25, self._tick)

    def _mode(self):
        self.task.reset()
        self._cancel_repeat()
        self.follow.set(False)
        self._show({})
        if self.right_mode.get():
            self.actions.grid()
            self.tools.set(True)
            self.hint.configure(text="Live or snapshot · 5 mm max · confirm each step", foreground="#9d301f")
            self.send.configure(text="Request right arm proposal")
        else:
            self.actions.grid_remove()
            self.tools.set(False)
            self.hint.configure(text="Preview only. Send uploads images.", foreground="#51687c")
            self.send.configure(text="Send preview")

    def disarm(self):
        if self.right_mode.get():
            self.right_mode.set(False)
            self._mode()

    def _edited(self, event):
        if self.instruction.edit_modified():
            self.instruction.edit_modified(False)
            self._invalidate()

    def visible(self, show):
        self.selected = show
        if show:
            self.display.grid(row=0, column=0, sticky="nsew")
            self.side.grid(row=1, column=0, rowspan=2, sticky="nsew")
        else:
            self.leave()
            self.display.grid_remove()
            self.side.grid_remove()

    def _forget(self, *_):
        if self.stop_event is not None:
            self.cancel()
        self.task.reset()
        self._cancel_repeat()
        self.follow.set(False)
        self.cached_targets = None
        self.pending = self.observation = None
        self.review.configure(state="disabled")
        self.secret.set("")
        self.token = self.model = ""
        self.status.set("Disconnected")
        self.send.configure(state="disabled")

    def _select_view(self, event):
        if len(self.tiles) != 3:
            return
        for x, y, width, height, label in self.tiles:
            if x <= event.x < x + width and y <= event.y < y + height:
                self.focus_view = label if self.focus_view != label else None
                self._draw()
                break

    def _draw(self, event=None):
        phase = getattr(self.stop_event, "ui_phase", None)
        with phase("draw") if phase else nullcontext():
            self._draw_views()

    def _draw_views(self):
        canvas = self.canvas
        canvas.delete("all")
        w, h = canvas.winfo_width(), canvas.winfo_height()
        self.photos = []
        previous = getattr(self, "_photo_cache", {})
        self._photo_cache = {}
        self.tiles = []
        views = ({f"Live · {key}": img for key, img in self.live_images.items()}
                 if self.live else dict(self.images))
        views.update(self.reference)
        if self.live and len(self.live_images) == 2 and not self.reference and self.awaiting_frame:
            source = next(iter(self.live_images))
            views[("SAM3 · " if self.sam_mode.get() != "Off" else "Sent · ") + source] = None
        if not views:
            canvas.create_text(w/2, h/2, text="Start live cameras, take a snapshot or open images",
                               fill="#d2e6ef", width=max(1, w-24), justify="center")
            return
        labels = list(views)
        if self.focus_view in views:
            labels.remove(self.focus_view)
            labels.insert(0, self.focus_view)
        gap = 6
        if len(labels) == 3 and w >= h:
            split = (w - gap) * 2 // 3
            half = (h - gap) // 2
            boxes = [(0, 0, split, h), (split + gap, 0, w - split - gap, half),
                     (split + gap, half + gap, w - split - gap, h - half - gap)]
        else:
            cols = 1 if len(labels) == 1 or (len(labels) == 2 and w < h) else 2
            rows = (len(labels) + cols - 1) // cols
            cw, ch = (w + gap) // cols, (h + gap) // rows
            boxes = [(i % cols * cw, i // cols * ch, cw - gap, ch - gap) for i in range(len(labels))]
        canvas.configure(cursor="hand2" if len(labels) == 3 else "")
        for label, (x, y, width, height) in zip(labels, boxes):
            image = views[label]
            if image is None:
                canvas.create_text(x + width / 2, y + height / 2, text=f"{label} …", fill="#aec4d4")
                self.tiles.append((x, y, width, height, label))
                continue
            scale = min(width / image.width, height / image.height)
            size = (max(1, int(image.width * scale)), max(1, int(image.height * scale)))
            cached = previous.get(label) if label in self.reference else None
            if cached and cached[0] is image and cached[1] == size:
                photo = cached[2]
            else:
                photo = ImageTk.PhotoImage(image.resize(size, Image.Resampling.BILINEAR))
            if label in self.reference:
                self._photo_cache[label] = image, size, photo
            self.photos.append(photo)
            left, top = x + (width - size[0]) // 2, y + (height - size[1]) // 2
            canvas.create_image(left, top, image=photo, anchor="nw")
            self.tiles.append((x, y, width, height, label))
            tag = canvas.create_text(left + 27, top + 19, anchor="w", text=label, fill="white")
            _, _, right, _ = canvas.bbox(tag)
            badge = canvas.create_rectangle(left + 7, top + 7, right + 9, top + 31,
                                            fill="#102333", outline="")
            canvas.tag_lower(badge, tag)
            color = "#46e1bb" if label.startswith("Live ·") else "#ffce4d"
            canvas.create_oval(left + 14, top + 16, left + 20, top + 22, fill=color, outline="")

    def _write(self, value):
        self.output.configure(state="normal")
        self.output.delete("1.0", "end")
        self.output.insert("1.0", value)
        self.output.configure(state="disabled")

    def _show(self, images, observation=None):
        self.cached_targets = None
        self._legend()
        self.reference = {}
        self.observation = observation
        self.pending = None
        self.images = images
        self._draw()
        self._write("")
        self._refresh()

    def _refresh(self):
        enabled = (self.live or self.images) and self.model and not self.busy
        auto = self.live and self.model and (not self.busy or self.follow.get())
        self.next_button.configure(text="Auto propose next" if self.right_mode.get() else "Auto preview · 3 s")
        self.next_button.configure(state="normal" if auto else "disabled")
        self.snapshot_button.configure(state="disabled" if self.busy or self.live else "normal")
        if self.right_mode.get() and not self.live:
            enabled = enabled and self.observation is not None
        self.send.configure(state="normal" if enabled else "disabled")
        ready = (enabled and isinstance(self.live, rgbd.Stream) and self.live.wrist is not None
                 and self.sam_mode.get() == "Auto" and not self.right_mode.get())
        self.autorun.configure(state="normal" if ready else "disabled")
        self.review.configure(state="normal" if self.pending and not self.busy else "disabled")
        self.tool_button.configure(state="disabled" if self.busy or self.right_mode.get() else "normal")

    def _run(self, message, work, done, progress=None, *, guard=None, operation="Autonomous task"):
        if self.busy:
            return
        self.busy = True
        self.awaiting_frame = progress is not None
        self.on_busy()
        self._refresh()
        for widget in self.controls:
            widget.configure(state="disabled")
        self._write(message)
        results = queue.Queue()

        def worker():
            try:
                value = work(lambda item: results.put((False, item, None))) if progress else work()
                results.put((True, value, None))
            except Exception as exc:
                results.put((True, None, str(exc) or type(exc).__name__))

        heartbeat_timer = None

        def heartbeat():
            nonlocal heartbeat_timer
            heartbeat_timer = None
            if self.stop_event is guard:
                guard.heartbeat()
                if not guard.is_set():
                    heartbeat_timer = self.side.after(60, heartbeat)

        def poll():
            try:
                finished, value, error = results.get_nowait()
            except queue.Empty:
                self.side.after(60, poll)
                return
            if not finished:
                try:
                    with guard.ui_phase("progress") if guard is not None else nullcontext():
                        progress(value)
                except Exception as exc:
                    if guard is None:
                        raise
                    guard.reason = guard.reason or f"Progress display failed · {exc}"
                    guard.set()
                self.side.after(60, poll)
                return
            if heartbeat_timer is not None:
                self.side.after_cancel(heartbeat_timer)
            event = self.stop_event
            executing = event is not None
            if guard is not None:
                if not self.right_mode.get():
                    self.actions.grid_remove()
                self.review.grid()
                self.stop.grid_configure(column=1, columnspan=1)
                self.autorun.configure(text=AUTONOMOUS_LABEL)
                if self.right_mode.get():
                    self.hint.configure(text="Live or snapshot · 5 mm max · confirm each step", foreground="#9d301f")
                else:
                    self.hint.configure(text="Preview only. Send uploads images.", foreground="#51687c")
                self.task.reset()
                if event.is_set() or error:
                    details = list(dict.fromkeys(filter(None, (event.reason, error, guard.last_error))))
                    error = operation + " stopped · " + "\n\n".join(details)
                    if getattr(guard, "motion_log", ""):
                        error += "\nMotion log: " + guard.motion_log
                elif guard.last_error:
                    value += "\n\nEarlier error · " + guard.last_error
            self.busy = False
            self.awaiting_frame = False
            self.stop_event = None
            self.stop.configure(state="disabled")
            for widget in self.controls:
                widget.configure(state="normal")
            if error:
                if executing and guard is None:
                    self.task.record("execution interrupted, state unknown", error)
                self._draw()
                self.follow.set(False)
                self._write(error)
            else:
                done(value)
            self._refresh()
            self.on_busy()

        if guard is not None:
            heartbeat()
        threading.Thread(target=worker, daemon=True).start()
        self.side.after(60, poll)

    def _clear_token(self):
        url, user = self.url.get(), self.user.get()
        self._forget()
        self._run("Clearing token…", lambda: credentials.forget(url, user), self._write)

    def _connect(self):
        url, user, secret = self.url.get(), self.user.get(), self.secret.get()
        session_token = self.token
        self._forget()

        def connected(result):
            self.token, status, note = result
            ready = status["state"] == "ready"
            self.model = status.get("model") if ready else ""
            self.status.set(f"{status['state'].title()} · {status.get('model') or 'Fast-RUA'} · {note}")
            self._write("" if self.model else "Start Fast-RUA in Dashboard → Policy, then check status again.")

        self._run("Checking Dashboard…", lambda: credentials.connect(url, user, secret, session_token), connected)

    def _open(self):
        paths = filedialog.askopenfilenames(parent=self.side, title="Choose up to three images",
                                            filetypes=[("Images", "*.jpg *.jpeg *.png *.JPG *.JPEG *.PNG")])
        if paths:
            self._stop_live()
            self._show({})
            self.disarm()
            self._run("Reading images…", lambda: client.load_images(paths), self._show)

    def _snapshot(self):
        self._show({})
        selectors, fps = self.cameras()
        if self.right_mode.get():
            from . import right_arm
            self._run("Checking right arm and cameras…", lambda: right_arm.capture(selectors, fps),
                      lambda pair: self._show(*pair))
            return
        self._run("Reading cameras…", lambda: client.snapshot(selectors, fps), self._show)

    def _send(self):
        if self.busy or not self.model or not (self.live or self.images):
            return
        self._cancel_repeat()
        live, images, obs = self.live, self.images, self.observation
        right = self.right_mode.get()
        if right and not live and obs is None:
            return
        instruction = self.instruction.get("1.0", "end-1c").strip()
        if not instruction:
            self._write("Enter an instruction first.")
            return
        self.observation = self.pending = None
        self.reference = {}
        self._draw()
        self._legend()
        mode, manual, tools = self.sam_mode.get(), self.target.get().strip(), self.tools.get()
        cached = self.cached_targets if live else None
        args = self.url.get(), self.token, self.model, instruction
        selectors, fps = self.cameras()

        try:
            history = self.task.begin()
        except ValueError as exc:
            self.follow.set(False)
            self._write(str(exc))
            return

        def show_mask(result):
            if live and self.live is not live:
                return
            self.reference, detection, selected = result
            if live and mode == "Auto" and not detection.issues:
                self.cached_targets = selected
            self._legend(detection.legend)
            self._draw()
            if detection.issues:
                self.cached_targets = None
                self.follow.set(False)
            self._write(detection.hint + "\n\nWaiting for Fast-RUA…")

        collision_check = self.collision_check.get()

        def propose(report):
            frames, state = images, obs
            selected = ()
            if mode == "Auto":
                selected = cached or client.extract_targets(*args, live.fresh() if live else frames)
                if not selected:
                    raise ValueError("No task objects identified. Choose Manual or Off to continue.")
            elif mode == "Manual":
                selected = client.targets([{"text": word.strip(), "role": "object"}
                                           for word in manual.replace("，", ",").split(",") if word.strip()])
                if not selected:
                    raise ValueError("Enter target names separated by commas.")
            if selected:
                self.sam.start()
            if right:
                from . import right_arm
                if live:
                    frames, state = right_arm.capture(selectors, fps, live=live)
                right_arm.verify(state)
            elif live:
                frames = live.fresh()
            reference, options, prefix = {}, {}, ""
            if selected:
                detection = segmentation.locate(frames, selected)
                reference["SAM3 · " + next(iter(frames))] = detection.overlay
                report((reference, detection, selected))
                if detection.issues:
                    return ("Paused · " + "; ".join(detection.issues) +
                            "\nUse more specific targets or check the view.\n\n" + detection.hint, None, reference)
                options.update(visual_hint=detection.hint, overlay=detection.overlay)
                prefix = detection.hint + "\n\n"
            elif live:
                reference["Sent · " + next(iter(frames))] = next(iter(frames.values()))
            if history:
                options["context"] = history
            if not right:
                return prefix + client.preview(*args, frames, tools, **options), None, reference
            right_arm.verify(state)
            pose = right_arm.eef(state.q)
            options["context"] = (history + "\nCurrent right EEF in base (m): " +
                                  str(pose[:3, 3].round(5).tolist()) +
                                  ". Surface medians are approximate, not grasp poses. "
                                  "Use finish only with visual evidence.")
            text, calls = client.preview(*args, frames, tools,
                                         right_opening=state.q[6] / right_arm.GRIPPER_MAX_M, **options)
            try:
                right_arm.verify(state)
                evidence = episode.finish(calls)
                if evidence:
                    return f"Model reports completion · verify visually\n{evidence}", None, reference
                step = right_arm.plan(state, calls, collision_check=collision_check)
            except Exception as exc:
                return f"Blocked · {exc}\n\n{prefix}{text}", None, reference
            return f"{step.summary}\n\n{prefix}{text}", step, reference

        def display(result):
            if live and self.live is not live:
                self._write("Camera interrupted. Request discarded.")
                return
            text, self.pending, self.reference = result
            if right and self.pending is None:
                self.follow.set(False)
                self.task.ended = text.startswith("Model reports completion")
            self.task.record("proposed only" if self.pending else "no execution", text)
            self._draw()
            self._write(text)
            if live and not right and self.follow.get():
                self.repeat_timer = self.display.after(3000, self._repeat_preview)

        message = "Waiting for Fast-RUA…" if mode == "Off" else "Preparing SAM3…"
        if mode == "Auto" and not cached:
            message = "Identifying task objects with Fast-RUA, then running SAM3…"
        self._run(message, propose, display, show_mask)

    def _prepare_geometry(self):
        # The first Pinocchio mesh load can hold the GIL for ~1 s. Finish it
        # before confirmation, when no controller or heartbeat is active.
        from . import planning
        previous = self.status.get()
        self.status.set("Preparing right arm geometry…")
        try:
            self.side.update_idletasks()
            planning.robot()
        finally:
            self.status.set(previous)

    def _start_motion(self, label):
        from . import autonomy
        self._cancel_repeat()
        self.follow.set(False)
        self.task.reset()
        self._show({})
        self.actions.grid()
        self.review.grid_remove()
        self.stop.grid_configure(column=0, columnspan=2, sticky="ew")
        self.stop.configure(state="normal")
        self.autorun.configure(text=label)
        self.hint.configure(text="LIVE MOTION · STOP cancels further commands", foreground="#ac2637")
        self.stop_event = autonomy.RunGuard()
        return self.stop_event

    def _return_home(self):
        from . import return_home, right_arm
        if self.busy or self.home_path is None:
            return
        self._cancel_repeat()
        self.follow.set(False)
        live, depth = self.live, self.collision_check.get()
        try:
            path = self.home_path()
            identity = right_arm.binding()
            target = return_home.saved_target(path, identity)
            self._prepare_geometry()
            cameras = self.cameras()
            note = ("Live depth will be checked per segment." if depth else
                    "WARNING · Live depth collision check is OFF.")
            if not messagebox.askyesno(
                    "Return right arm to saved home?",
                    f"{identity[0]} · {identity[1]}\n{note}\n\n"
                    f"Move the right arm, then set the gripper to {target[6]*1000:.2f} mm. "
                    "Confirm the gripper is empty, the path is clear and the emergency stop is ready. "
                    "STOP cancels further commands. Return now?", parent=self.side, default="no"):
                return
            if (self.busy or self.live is not live or depth != self.collision_check.get()
                    or self.home_path() != path or self.cameras() != cameras):
                return
        except Exception as exc:
            self._write(f"Cannot return · {exc}")
            return
        event = self._start_motion("Returning right arm…")
        self._run("Checking saved home and right arm…",
                  lambda report: return_home.run(identity, target, live, cameras, event, report,
                                                 collision_check=depth),
                  self._write, self._write, guard=event, operation="Return")

    def _autonomous(self):
        from . import autonomy, right_arm
        live = self.live
        if (self.busy or not self.model or self.right_mode.get() or not isinstance(live, rgbd.Stream)
                or live.wrist is None or self.sam_mode.get() != "Auto"):
            return
        instruction = self.instruction.get("1.0", "end-1c").strip()
        if not instruction:
            self._write("Enter an instruction first.")
            return
        self._cancel_repeat()
        self.follow.set(False)
        try:
            identity = right_arm.binding()
            if identity[0] != live.arm:
                raise ValueError("Camera and arm bindings differ. Restart live.")
            self._prepare_geometry()
        except Exception as exc:
            self._write(str(exc))
            return
        args = self.url.get(), self.token, self.model, instruction
        collision_check = self.collision_check.get()
        collision_note = ("\nLive depth is checked per segment. Motion may stop partway." if collision_check
                          else "\nWARNING: Live depth collision check is DISABLED.")
        if not messagebox.askyesno(
                "Start autonomous right arm?",
                f"{identity[0]} · {identity[1]}\n{instruction}\n\n"
                f"Real motion without step review. Up to {autonomy.MAX_STEPS} steps, "
                f"{autonomy.MAX_SECONDS // 60} minutes. Fast-RUA Python tools. TCP goals up to 200 mm and 45 degrees. Gripper can travel its full range.{collision_note}\n"
                "Auto may use a curved joint path. A preview checks geometry only. "
                "Check the workspace and keep the physical emergency stop within reach. "
                "STOP only cancels further commands. Start now?",
                parent=self.side, default="no"):
            return
        if (self.live is not live or self.busy or self.right_mode.get() or self.sam_mode.get() != "Auto"
                or args != (self.url.get(), self.token, self.model, self.instruction.get("1.0", "end-1c").strip())):
            return
        event = self._start_motion("Autonomous task running")

        def progress(item):
            if event.is_set():
                return
            text, detection = item
            if detection is not None:
                self.reference = {"SAM3 · Overhead": detection.overlay}
                self._legend(detection.legend)
                self._draw()
            self._write(text)

        self._run("Fast-RUA · preparing official session and RGB-D…",
                  lambda report: autonomy.run(args, live, identity, self.sam, event, report,
                                              collision_check=collision_check),
                  self._write, progress, guard=event)

    def _finished(self, text):
        self.task.record("verified execution", text)
        self._write(text)
        if self.live and self.follow.get() and self.right_mode.get():
            self._send()

    def cancel(self):
        self._cancel_repeat()
        self.follow.set(False)
        if self.stop_event is not None:
            self.stop_event.set()
            self._write("Stopping target updates… Check the arm.")

    def _review(self):
        if self.busy or not self.pending or not self.right_mode.get():
            return
        from . import right_arm
        live = self.live
        step, self.pending = self.pending, None
        self._refresh()
        try:
            right_arm.fresh(step.observation)
        except ValueError as exc:
            self._write(str(exc))
            return
        serial, name, _ = step.observation.binding
        collision_check = self.collision_check.get()
        collision_note = "" if collision_check else "\nWARNING: Collision check is DISABLED."
        if not messagebox.askyesno(
            "Move right arm once?", f"{name} · {serial}\n\n{step.summary}{collision_note}\n\n"
            "Check the path and pinch zone are clear. Keep the physical emergency stop ready.\n"
            "Hidden obstacles may be missed. STOP only cancels further targets.\n\nExecute once?",
            default="no", parent=self.side):
            self.follow.set(False)
            self.task.record("cancelled", "No command sent")
            self._write("Cancelled. Capture again to request another step.")
            return
        # Tk continues processing timer callbacks during the modal confirmation.
        if live:
            if self.live is not live:
                self._write("Camera interrupted. Capture again.")
                return
            try:
                live.preview(self.frame_key)
            except RuntimeError as exc:
                self._stop_live()
                self._write(str(exc))
                return
        event = self.stop_event = threading.Event()
        self.stop.configure(state="normal")
        def execute():
            if step.observation.scene is not None:
                from dataclasses import replace
                views = live.fresh() if live else client.snapshot(selectors, fps)
                if not isinstance(views, rgbd.Views):
                    raise ValueError("Depth view unavailable. Capture again.")
                views.bind_wrist(step.observation.binding, right_arm.eef(step.observation.q))
                updated = replace(step.observation, scene=views)
                right_arm.verify(updated)
                if collision_check:
                    right_arm.check_motion(updated.q, step.target, views)
                return right_arm.execute(replace(step, observation=updated), event,
                                         collision_check=collision_check)
            return right_arm.execute(step, event, collision_check=collision_check)

        selectors, fps = self.cameras()
        selectors = {k: selectors[k] for k in rgbd.LABELS if k in selectors}
        self._run("Rechecking path and executing one right arm step…", execute, self._finished)
