"""Tk view for one-shot observations. No access to robot controls."""
import queue
import threading
import tkinter as tk
from tkinter import filedialog, ttk
from tkinter.scrolledtext import ScrolledText

from PIL import Image, ImageTk

from . import client


class RuaPanel:
    def __init__(self, container, sidebar, cameras, on_busy):
        self.cameras = cameras
        self.on_busy = on_busy
        self.busy = False
        self.token = self.model = ""
        self.images = {}
        self.display = ttk.Frame(container, padding=(8, 5))
        self.display.columnconfigure(0, weight=1)
        self.display.rowconfigure(0, weight=3)
        self.display.rowconfigure(2, weight=2)
        self.canvas = tk.Canvas(self.display, bg="#142b40", highlightthickness=0, width=1, height=1)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", self._draw)
        ttk.Label(self.display, text="Model response   /   Preview only", foreground="#06675e").grid(
            row=1, column=0, sticky="w", pady=(16, 8))
        self.output = ScrolledText(self.display, height=4, width=1, wrap="word", relief="flat",
                                   bg="#eff5f8", fg="#142b40", padx=14, pady=12, state="disabled")
        self.output.grid(row=2, column=0, sticky="nsew")

        self.side = ttk.Frame(sidebar)
        self.side.columnconfigure(0, weight=1)
        self.side.rowconfigure(3, weight=1)
        auth = ttk.LabelFrame(self.side, text="Fast-RUA Dashboard", padding=10)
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
            entry.grid(row=row, column=1, sticky="ew", pady=3)
            self.controls.append(entry)
        self.url.trace_add("write", self._forget)
        self.user.trace_add("write", self._forget)
        ttk.Label(auth, text="For an API token, leave Username blank.", foreground="#51687c").grid(
            row=3, column=0, columnspan=2, sticky="w", pady=4)
        login = ttk.Button(auth, text="Connect / check status", command=self._connect)
        login.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        self.status = tk.StringVar(value="Disconnected")
        ttk.Label(self.side, textvariable=self.status, foreground="#06675e", wraplength=465).grid(
            row=1, column=0, sticky="w", pady=10)
        source = ttk.LabelFrame(self.side, text="Observation", padding=8)
        source.grid(row=2, column=0, sticky="ew")
        source.columnconfigure((0, 1), weight=1)
        files = ttk.Button(source, text="Open images…", command=self._open)
        camera = ttk.Button(source, text="Camera snapshot", command=self._snapshot)
        clear = ttk.Button(source, text="Clear", command=lambda: self._show({}))
        for col, button in enumerate((files, camera, clear)):
            button.grid(row=0, column=col, sticky="ew", padx=2)
        prompt = ttk.LabelFrame(self.side, text="Instruction", padding=8)
        prompt.grid(row=3, column=0, sticky="nsew", pady=12)
        self.instruction = ScrolledText(prompt, height=2, width=1, wrap="word", relief="flat",
                                        bg="#eff5f8", fg="#142b40", padx=10, pady=8)
        self.instruction.pack(fill="both", expand=True)
        self.tools = tk.BooleanVar()
        tools = ttk.Checkbutton(self.side, text="Request tool proposals (preview only)", variable=self.tools)
        tools.grid(row=4, column=0, sticky="w")
        ttk.Label(self.side, text="Only Send uploads images. Robot commands are disabled.",
                  foreground="#51687c", wraplength=475).grid(row=5, column=0, sticky="w", pady=8)
        self.send = ttk.Button(self.side, text="Send preview", style="Accent.TButton", command=self._send,
                               state="disabled")
        self.send.grid(row=6, column=0, sticky="ew")
        self.controls.extend((login, files, camera, clear, self.instruction, tools))

    def visible(self, show):
        if show:
            self.display.grid(row=0, column=0, sticky="nsew")
            self.side.grid(row=1, column=0, rowspan=2, sticky="nsew")
        else:
            self.display.grid_remove()
            self.side.grid_remove()

    def _forget(self, *_):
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

    def _show(self, images):
        self.images = images
        self._draw()
        self._write("")
        self._refresh()

    def _refresh(self):
        enabled = self.images and self.model and not self.busy
        self.send.configure(state="normal" if enabled else "disabled")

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
            self._run("Reading images…", lambda: client.load_images(paths), self._show)

    def _snapshot(self):
        self._show({})
        selectors, fps = self.cameras()
        self._run("Reading cameras…", lambda: client.snapshot(selectors, fps), self._show)

    def _send(self):
        if self.busy or not self.model or not self.images:
            return
        args = (self.url.get(), self.token, self.model, self.instruction.get("1.0", "end-1c"),
                self.images, self.tools.get())
        self._run("Waiting for Fast-RUA…", lambda: client.preview(*args), self._write)
