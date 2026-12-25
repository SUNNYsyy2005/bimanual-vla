"""Timestamp-based, bounded-memory camera playback for analysis."""
from contextlib import ExitStack
import json
import logging
import math
import queue
import threading
import time
import tkinter as tk
from tkinter import ttk
import zipfile

import numpy as np


def nearest(times, target):
    right = int(np.searchsorted(times, target))
    if right == 0:
        return 0
    if right == len(times) or target - times[right - 1] <= times[right] - target:
        return right - 1
    return right


class Recordings(ExitStack):
    """Opened and consumed only on the decoder thread."""

    def __init__(self, data):
        super().__init__()
        self.data = data
        self.tracks = {}
        self.videos = {}
        self.latest = {}

    def load(self):
        if self.data.kind == "episode":
            self._episode()
        else:
            self._deployment()

    def _episode(self):
        archive = self.enter_context(zipfile.ZipFile(self.data.path))
        aliases = {"image": "cam_high", "wrist_image": "cam_wrist",
                   "left_wrist_image": "cam_left_wrist", "right_wrist_image": "cam_right_wrist"}
        for name in archive.namelist():
            if not name.endswith(".npy"):
                continue
            field = name[:-4]
            key = aliases.get(field, field.removeprefix("images_").removeprefix("observation.images."))
            if not key.startswith("cam_") or key in self.tracks:
                continue
            stream = self.enter_context(archive.open(name))
            fmt = np.lib.format
            version = fmt.read_magic(stream)
            header = fmt.read_array_header_1_0 if version == (1, 0) else fmt.read_array_header_2_0
            shape, fortran, dtype = header(stream)
            if fortran or dtype != np.uint8 or len(shape) != 4 or 3 not in (shape[-1], shape[1]) or not shape[0]:
                continue
            offset = stream.tell()
            size = math.prod(shape[1:])
            if not 0 < size <= 64_000_000 or offset + size * shape[0] > archive.getinfo(name).file_size:
                continue
            clock = f"image_timestamps_{key}.npy"
            times = None
            if clock in archive.namelist():
                with archive.open(clock) as source:
                    stamps = np.load(source, allow_pickle=False).reshape(-1)
                if len(stamps) == shape[0] and np.isfinite(stamps).all() and np.all(np.diff(stamps) >= 0):
                    times = stamps
            self.tracks[key] = (times, stream, offset, size, shape)

    def _deployment(self):
        path = self.data.path / "videos/timestamps.jsonl"
        if not path.is_file():
            return
        records = {}
        with path.open() as source:
            for line in source:
                try:
                    row = json.loads(line)
                    # Express both clocks in the robot's wall-clock domain.
                    stamp = float(row["timestamp"])
                    if "monotonic_timestamp" in row and len(self.data.monotonic_timestamps):
                        stamp = (float(row["monotonic_timestamp"]) - self.data.monotonic_timestamps[0]
                                 + self.data.timestamps[0])
                    if np.isfinite(stamp):
                        records.setdefault(row["camera"], []).append((stamp, row["storage"], int(row["frame_index"])))
                except (KeyError, ValueError, TypeError):
                    continue
        for key, rows in records.items():
            rows.sort()
            self.tracks[key] = (np.asarray([r[0] for r in rows]), rows)

    def frame(self, key, sample):
        times, *track = self.tracks[key]
        index = sample if times is None else nearest(times, self.data.timestamps[sample])
        if key in self.latest and self.latest[key][0] == index:
            return self.latest[key][1]
        frame = self._read(track, index)
        self.latest[key] = index, frame
        return frame

    def _read(self, track, index):
        if self.data.kind == "episode":
            stream, offset, size, shape = track
            if index >= shape[0]:
                return None
            stream.seek(offset + index * size)
            frame = np.frombuffer(stream.read(size), np.uint8).reshape(shape[1:])
            return frame if shape[-1] == 3 else frame.transpose(1, 2, 0)
        import cv2

        _, relative, number = track[0][index]
        path = (self.data.path / relative).resolve()
        if not path.is_relative_to(self.data.path.resolve()):
            return None
        if path.suffix.lower() == ".mp4":
            if path not in self.videos:
                video = self.videos[path] = cv2.VideoCapture(str(path))
                self.callback(video.release)
            video = self.videos[path]
            if int(video.get(cv2.CAP_PROP_POS_FRAMES)) != number:
                video.set(cv2.CAP_PROP_POS_FRAMES, number)
            _, frame = video.read()
        else:
            frame = cv2.imread(str(path))
        return None if frame is None else cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def decode(data, requests, results):
    with Recordings(data) as source:
        try:
            source.load()
        except Exception:
            logging.exception("Cannot open camera tracks")
        while (index := requests.get()) is not None:
            images = {}
            for key in list(source.tracks)[:3]:
                try:
                    images[key] = source.frame(key, index)
                except Exception:
                    logging.exception("Cannot read camera %s", key)
                    images[key] = None
            results.put((index, images))


class Playback(ttk.Frame):
    """At most one in-flight decode and one pending seek, with no Tk calls in workers."""

    def __init__(self, parent, cursor):
        super().__init__(parent)
        self.cursor = cursor
        self.data = self.requests = self.timer = self.seconds = None
        self.playing = False
        self.tiles = []
        self.images = {}
        self.strip = ttk.Frame(self, height=150)
        self.strip.pack(fill="x")
        self.strip.grid_propagate(False)
        self.strip.rowconfigure(0, weight=1)
        for column in range(3):
            canvas = tk.Canvas(self.strip, width=1, height=1, highlightthickness=0, bg="#102132")
            self.tiles.append(canvas)
            canvas.bind("<Configure>", lambda event: self.render())
        bar = ttk.Frame(self)
        bar.pack(fill="x", pady=8)
        self.play = ttk.Button(bar, text="Play", width=6, command=self.toggle)
        self.play.pack(side="left")
        for delta, text in ((-1, "−1"), (1, "+1")):
            ttk.Button(bar, text=text, width=3, command=lambda d=delta: self.seek(self.target + d)).pack(
                side="left", padx=(4, 0))
        self.position = tk.DoubleVar()
        self.scale = ttk.Scale(bar, variable=self.position, command=lambda v: self.seek(round(float(v))))
        self.scale.pack(side="left", fill="x", expand=True, padx=12)
        self.controls = bar.winfo_children()
        self.clock = ttk.Label(bar, text="No recording", anchor="e")
        self.clock.pack(side="right")
        self.bind("<Destroy>", lambda _: self.reset())
        self.bind("<Unmap>", lambda _: self.pause())
        self.target = 0
        self.layout()

    def layout(self):
        count = len(self.images) or 3
        for i, tile in enumerate(self.tiles):
            self.strip.columnconfigure(i, weight=int(i < count), uniform="camera" if i < count else "")
            if i < count:
                tile.grid(row=0, column=i, sticky="nsew", padx=2)
            else:
                tile.grid_remove()
        self.render()

    def render(self):
        from PIL import Image, ImageTk
        for tile, (key, frame) in zip(self.tiles, self.images.items() or
                                      dict.fromkeys(("cam_high", "cam_left_wrist", "cam_right_wrist")).items()):
            w, h = tile.winfo_width(), tile.winfo_height()
            tile.delete("all")
            tile.photo = None
            if frame is not None:
                image = Image.fromarray(frame)
                ratio = min(w / image.width, h / image.height)
                tile.photo = ImageTk.PhotoImage(image.resize((max(1, round(image.width * ratio)),
                                                             max(1, round(image.height * ratio)))))
                tile.create_image(w / 2, h / 2, image=tile.photo)
            else:
                tile.create_text(w / 2, h / 2, fill="#a8bdcf", text="No video" if self.data else "Select a recording")
            title = key.removeprefix("cam_").replace("_", " ").title()
            title = "Overhead" if title == "High" else title
            item = tile.create_text(10, 8, anchor="nw", fill="white", text=title)
            tile.tag_lower(tile.create_rectangle(tile.bbox(item), fill="#102132", outline="#102132", width=5), item)

    def pause(self):
        self.playing = False
        self.play.configure(text="Play")

    def reset(self):
        if self.timer:
            self.after_cancel(self.timer)
        if self.requests:
            self.requests.put(None)
        self.requests = self.timer = self.seconds = self.data = None

    def select(self, data, start=0, end=0):
        self.pause()
        for control in self.controls:
            control.configure(state="normal" if data is not None and end > start else "disabled")
        if data is None or self.data is not data:
            self.reset()
            self.images = {}
            self.position.set(0)
            self.clock.configure(text="No recording")
            if data is None or not data.sample_count:
                self.layout()
                return
            self.data = data
            self.layout()
            self.requests, self.results = queue.Queue(), queue.Queue()
            # On window close reset() signals the worker. Let OpenCV release its
            # codec before interpreter shutdown, even during a pending seek.
            threading.Thread(target=decode, args=(data, self.requests, self.results),
                             name="analysis-playback", daemon=False).start()
            self.busy = False
            self.timer = self.after(20, self.tick)
        self.start, self.end = start, end
        self.scale.configure(from_=start, to=end)
        self.seek(start)

    def seek(self, sample, manual=True):
        if self.data is None:
            return
        if manual:
            self.pause()
        self.target = min(self.end, max(self.start, sample))
        self.position.set(self.target)
        if not self.busy:
            self.requests.put(self.target)
            self.busy = True

    def toggle(self):
        if self.data is None or self.playing:
            self.pause()
            return
        if self.target == self.end:
            self.seek(self.start)
        self.origin = time.monotonic() - self.data.timestamps[self.target]
        self.playing = True
        self.play.configure(text="Pause")

    def tick(self):
        times = self.data.timestamps
        if self.busy and not self.results.empty():
            sample, images = self.results.get()
            self.busy = False
            if sample == self.target or self.playing:
                self.seconds = times[sample] - times[0]
                self.clock.configure(text=f"{self.seconds:.2f} / {times[self.end] - times[0]:.2f} s")
                changed = list(images) != list(self.images)
                self.images = images
                if changed:
                    self.layout()
                else:
                    self.render()
                self.cursor()
            if sample != self.target:
                self.seek(self.target, manual=False)
        if self.playing:
            index = nearest(times, time.monotonic() - self.origin)
            if index != self.target:
                self.seek(index, manual=False)
            if self.target == self.end:
                self.pause()
        self.timer = self.after(25, self.tick)
