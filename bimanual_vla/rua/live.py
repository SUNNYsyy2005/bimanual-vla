"""One camera owner. Preview drops old frames; requests wait for a new complete set."""
import time

from PIL import Image

from bimanual_vla.collection.camera import CameraCapture

VIEWS = {"cam_high": "Overhead", "cam_right_wrist": "Right wrist"}
MAX_AGE = .5


class LiveCamera:
    def __init__(self, selectors, fps):
        self.ids = {key: selectors[key] for key in VIEWS
                    if selectors.get(key) and selectors[key].lower() != "auto"}
        if not self.ids:
            raise ValueError("Configure overhead or right wrist in Devices.")
        self.latest = None
        self.camera = CameraCapture(cam_ids=self.ids, fps=min(30, fps), image_hw=(240, 424),
                                    parallel_reads=True, strict_selectors=True, resize_mode="pad")

    def start(self):
        try:
            self.camera.open()
            self.camera.start_background_capture(self._publish)
            self.fresh()
            return self
        except BaseException:
            self.close()
            raise

    def _publish(self, images, timestamps, completed):
        self.latest = completed, images

    def _convert(self, images):
        if images.keys() != self.ids.keys():
            raise RuntimeError("Incomplete live camera set.")
        return {VIEWS[key]: Image.fromarray(images[key].transpose(1, 2, 0)) for key in self.ids}

    def preview(self, previous):
        frame = self.latest
        if frame is None or time.monotonic() - frame[0] > MAX_AGE:
            raise RuntimeError("Live camera stalled. Check Devices and restart Live.")
        if previous == frame[0]:
            return previous, None
        return frame[0], self._convert(frame[1])

    def fresh(self):
        started = time.monotonic()
        frame = self.camera.read_next(dict.fromkeys(self.ids, time.time()), timeout_s=2)
        stamps = frame.monotonic_timestamps
        if (stamps.keys() != self.ids.keys() or min(stamps.values()) < started
                or time.monotonic() - min(stamps.values()) > MAX_AGE
                or max(stamps.values()) - min(stamps.values()) > .1):
            raise RuntimeError("Stale or unsynchronized camera frames. Retry.")
        return self._convert(frame.images)

    def close(self):
        self.camera.close()
        self.latest = None
