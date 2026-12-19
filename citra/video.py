"""Baca video dan jaga agar inferensi kamera selalu memakai frame terbaru."""

from collections import deque
from contextlib import contextmanager
from math import isfinite
from pathlib import Path
import sys
from threading import Event, Thread
from time import perf_counter

import cv2


@contextmanager
def open_capture(source: int | Path):
    camera = isinstance(source, int)
    backends = (cv2.CAP_DSHOW, cv2.CAP_MSMF) if camera and sys.platform == "win32" else (cv2.CAP_ANY,)
    for backend in backends:
        capture = cv2.VideoCapture(source if camera else str(source), backend)
        try:
            if not capture.isOpened():
                continue
            if camera:
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            ok, first = capture.read()
            if ok:
                yield capture, first
                return
        finally:
            capture.release()
    if camera:
        raise OSError(f"Webcam {source} tidak bisa dibuka. Periksa izin kamera atau coba nomor kamera lain.")
    raise OSError(f"Video tidak dapat dibaca: {source.name}")


class VideoStream:
    def __init__(self, source: int | Path):
        self.source = source
        self.is_camera = isinstance(source, int)
        self.stop_requested = Event()
        self.finished = Event()
        self.error = None
        self._playback = Event()
        self._latest = deque(maxlen=1)
        self._thread = Thread(target=self._read, name="video-capture", daemon=True)
        self._thread.start()

    def take(self):
        try:
            return self._latest.popleft()
        except IndexError:
            return None

    def stop(self):
        self.stop_requested.set()
        self._playback.set()

    def play(self):
        self._playback.set()

    def _read(self):
        try:
            with open_capture(self.source) as (capture, frame):
                fps = capture.get(cv2.CAP_PROP_FPS)
                interval = 1 / (fps if isfinite(fps) and fps > 0 else 30)
                target = None
                while not self.stop_requested.is_set():
                    self._latest.append(frame)
                    if not self.is_camera:
                        if target is None:
                            self._playback.wait()
                            target = perf_counter()
                        target += interval
                        if self.stop_requested.wait(max(0, target - perf_counter())):
                            break
                    ok, frame = capture.read()
                    if not ok:
                        if self.is_camera and not self.stop_requested.is_set():
                            raise OSError("Aliran webcam terputus.")
                        break
        except (OSError, cv2.error) as error:
            self.error = str(error)
        finally:
            self.finished.set()
