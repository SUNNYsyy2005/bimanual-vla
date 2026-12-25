"""One-way, lossy RGB preview from the inference bridge to its parent."""
import queue
import socket
import threading

import cv2

ENV_KEY = "BIMANUAL_VLA_PREVIEW_FD"


class Publisher:
    def __init__(self, fd):
        self.socket = socket.socket(fileno=fd)
        self.socket.setblocking(False)
        self.pending = queue.Queue(maxsize=1)
        self.closed = threading.Event()
        threading.Thread(target=self._publish, daemon=True, name="preview").start()

    def submit(self, images):
        try:
            self.pending.put_nowait(images)
        except queue.Full:
            pass

    def _publish(self):
        while not self.closed.is_set():
            images = self.pending.get()
            if images is None:
                return
            for key, frame in images.items():
                try:
                    h, w = frame.shape[:2]
                    scale = min(640 / w, 480 / h, 1)
                    if scale < 1:
                        frame = cv2.resize(frame, None, fx=scale, fy=scale)
                    ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR),
                                           [cv2.IMWRITE_JPEG_QUALITY, 76])
                    if ok:
                        self.socket.send(key.encode() + bytes(1) + jpg.tobytes())
                except (BlockingIOError, cv2.error):
                    continue
                except OSError:
                    return

    def close(self):
        self.closed.set()
        self.submit(None)
        self.socket.close()


def receive(channel):
    import numpy as np

    latest = {}
    for _ in range(12):
        try:
            packet = channel.recv(256 * 1024)
        except BlockingIOError:
            break
        key, _, jpg = packet.partition(bytes(1))
        if jpg:
            latest[key.decode()] = jpg
    frames = {}
    for key, jpg in latest.items():
        frame = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        if frame is not None:
            frames[key] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return frames
