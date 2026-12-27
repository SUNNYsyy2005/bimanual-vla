"""One-shot RUA previews and explicitly confirmed right-arm steps."""
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

from PIL import Image, ImageTk

from . import client


class RuaPanel:
    def __init__(self, container, sidebar, cameras, on_busy):
        self.cameras = cameras
        self.on_busy = on_busy
        self.busy = False
        self.observation = self.pending = self.stop_event = None
        self.right_mode = tk.BooleanVar()
        self.token = self.model = ""
        self.images = {}
        self.display = ttk.Frame(container, padding=(8, 5))
        self.display.columnconfigure(0, weight=1)
        self.display.rowconfigure(0, weight=3)
        self.display.rowconfigure(2, weight=2)
        self.canvas = tk.Canvas(self.display, bg="#142b40", highlightthickness=0, width=1, height=1)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", self._draw)
        ttk.Label(self.display, text="Model response", foreground="#06675e").grid(
            row=1, column=0, sticky="w", pady=(16, 8))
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
        ttk.Label(auth, text="For an API token, leave Username blank.", foreground="#51687c").grid(
            row=3, column=0, columnspan=2, sticky="w", pady=1)
        login = ttk.Button(auth, text="Connect / check status", command=self._connect)
        login.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(2, 0))
        self.status = tk.StringVar(value="Disconnected")
        ttk.Label(self.side, textvariable=self.status, foreground="#06675e", wraplength=465).grid(
            row=1, column=0, sticky="w", pady=4)
        source = ttk.LabelFrame(self.side, text="Observation", padding=8)
        source.grid(row=2, column=0, sticky="ew")
        source.columnconfigure((0, 1), weight=1)
        files = ttk.Button(source, text="Open images…", command=self._open)
        camera = ttk.Button(source, text="Camera snapshot", command=self._snapshot)
        clear = ttk.Button(source, text="Clear", command=lambda: self._show({}))
        for col, button in enumerate((files, camera, clear)):
            button.grid(row=0, column=col, sticky="ew", padx=2)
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
        right = ttk.Checkbutton(options, text="Right arm · single step", variable=self.right_mode,
                                command=self._mode)
        right.pack(side="right")
        self.hint = ttk.Label(self.side, text="Preview only. Send uploads images.",
                              foreground="#51687c", wraplength=475)
        self.hint.grid(row=5, column=0, sticky="w", pady=6)
        self.instruction.bind("<<Modified>>", self._edited)
        self.instruction.edit_modified(False)
        self.send = ttk.Button(self.side, text="Send preview", style="Accent.TButton", command=self._send,
                               state="disabled")
        self.send.grid(row=6, column=0, sticky="ew")
        self.controls.extend((login, files, camera, clear, self.instruction, tools, right))

    def _mode(self):
        self._show({})
        if self.right_mode.get():
            self.actions.grid()
            self.tools.set(True)
            self.hint.configure(text="Fresh snapshot only · 5 mm max · confirm each step", foreground="#9d301f")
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
            self.pending = None
            self._refresh()

    def visible(self, show):
        if show:
            self.display.grid(row=0, column=0, sticky="nsew")
            self.side.grid(row=1, column=0, rowspan=2, sticky="nsew")
        else:
            self.disarm()
            self.display.grid_remove()
            self.side.grid_remove()

    def _forget(self, *_):
        self.pending = self.observation = None
        self.review.configure(state="disabled")
        self.secret.set("")
        self.token = self.model = ""
        self.status.set("Disconnected")
        self.send.configure(state="disabled")

    def _draw(self, event=None):
        canvas = self.canvas
        canvas.delete("all")
        w, h = canvas.winfo_width(), canvas.winfo_height()
        self.photos = []
        if not self.images:
            canvas.create_text(w/2, h/2, text="Open 1–3 images or capture a camera snapshot",
                               fill="#d2e6ef", width=max(1, w-24), justify="center")
            return
        cell = w / len(self.images)
        for i, (label, image) in enumerate(self.images.items()):
            scale = max(0, min((cell-12)/image.width, (h-48)/image.height))
            size = (max(1, int(image.width*scale)), max(1, int(image.height*scale)))
            photo = ImageTk.PhotoImage(image.resize(size, Image.Resampling.BILINEAR))
            self.photos.append(photo)
            canvas.create_image(cell*(i+.5), h/2-12, image=photo)
            canvas.create_text(cell*(i+.5), h-16, text=label, fill="white")

    def _write(self, value):
        self.output.configure(state="normal")
        self.output.delete("1.0", "end")
        self.output.insert("1.0", value)
        self.output.configure(state="disabled")

    def _show(self, images, observation=None):
        self.observation = observation
        self.pending = None
        self.images = images
        self._draw()
        self._write("")
        self._refresh()

    def _refresh(self):
        enabled = self.images and self.model and not self.busy
        if self.right_mode.get():
            enabled = enabled and self.observation is not None
        self.send.configure(state="normal" if enabled else "disabled")
        self.review.configure(state="normal" if self.pending and not self.busy else "disabled")
        self.tool_button.configure(state="disabled" if self.busy or self.right_mode.get() else "normal")

    def _run(self, message, work, done):
        if self.busy:
            return
        self.busy = True
        self.on_busy()
        self._refresh()
        for widget in self.controls:
            widget.configure(state="disabled")
        self._write(message)
        results = queue.Queue()

        def worker():
            try:
                results.put((work(), None))
            except Exception as exc:
                results.put((None, str(exc) or type(exc).__name__))

        def poll():
            try:
                value, error = results.get_nowait()
            except queue.Empty:
                self.side.after(60, poll)
                return
            self.busy = False
            self.stop_event = None
            self.stop.configure(state="disabled")
            for widget in self.controls:
                widget.configure(state="normal")
            if error:
                self._write(error)
            else:
                done(value)
            self._refresh()
            self.on_busy()

        threading.Thread(target=worker, daemon=True).start()
        self.side.after(60, poll)

    def _connect(self):
        url, user, secret = self.url.get(), self.user.get(), self.secret.get()
        if not secret and self.token:
            user, secret = "", self.token
        self._forget()

        def connected(result):
            self.token, status = result
            ready = status["state"] == "ready"
            self.model = status.get("model") if ready else ""
            self.status.set(f"{status['state'].title()}   ·   {status.get('model') or 'Fast-RUA'}")
            self._write("" if self.model else "Start Fast-RUA in Dashboard → Policy, then check status again.")

        self._run("Checking Dashboard…", lambda: client.connect(url, user, secret), connected)

    def _open(self):
        paths = filedialog.askopenfilenames(parent=self.side, title="Choose up to three images",
                                            filetypes=[("Images", "*.jpg *.jpeg *.png *.JPG *.JPEG *.PNG")])
        if paths:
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
        if self.busy or not self.model or not self.images:
            return
        args = (self.url.get(), self.token, self.model, self.instruction.get("1.0", "end-1c"),
                self.images, self.tools.get())
        if not self.right_mode.get():
            self._run("Waiting for Fast-RUA…", lambda: client.preview(*args), self._write)
            return
        if self.observation is None:
            return
        from . import right_arm
        obs, self.observation = self.observation, None
        self.pending = None

        def propose():
            right_arm.verify(obs)
            text, calls = client.preview(*args, right_opening=obs.q[6] / right_arm.GRIPPER_MAX_M)
            try:
                right_arm.verify(obs)
                step = right_arm.plan(obs, calls)
            except Exception as exc:
                return f"Blocked · {exc}\n\n{text}", None
            return f"{step.summary}\n\n{text}", step

        def display(result):
            text, self.pending = result
            self._write(text)

        self._run("Waiting for right arm proposal…", propose, display)

    def cancel(self):
        if self.stop_event is not None:
            self.stop_event.set()
            self._write("Stopping target updates… Check the arm.")

    def _review(self):
        if self.busy or not self.pending or not self.right_mode.get():
            return
        from . import right_arm
        step, self.pending = self.pending, None
        self._refresh()
        try:
            right_arm.fresh(step.observation)
        except ValueError as exc:
            self._write(str(exc))
            return
        serial, name, _ = step.observation.binding
        if not messagebox.askyesno(
            "Move right arm once?", f"{name} · {serial}\n\n{step.summary}\n\n"
            "Check the path and pinch zone are clear. Keep the physical emergency stop ready.\n"
            "No collision detection. STOP only cancels further targets.\n\nExecute once?",
            default="no", parent=self.side):
            self._write("Cancelled. Capture again to request another step.")
            return
        event = self.stop_event = threading.Event()
        self.stop.configure(state="normal")
        self._run("Executing one right arm step…", lambda: right_arm.execute(step, event), self._write)
