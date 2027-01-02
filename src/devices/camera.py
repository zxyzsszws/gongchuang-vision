"""USB camera sources and fail-fast camera assembly."""
import os
import threading
import time
from collections import deque

import cv2


class CameraError(RuntimeError):
    """Raised when a required camera cannot be opened or read."""


class USBCamera:
    """Live cameras keep the latest frame in a background capture thread.

    The main request loop then reads that latest frame without waiting for a
    queued/stale buffer from the camera. File-backed sources (local mp4 replay)
    stay synchronous so every read advances exactly one frame.
    """

    FIRST_FRAME_TIMEOUT_S = 2.0
    FPS_WINDOW_S = 1.0

    def __init__(self, index, width, height, fps=30.0):
        self._index = index
        self._cap = cv2.VideoCapture(int(index) if str(index).isdigit() else index)
        if not self._cap.isOpened():
            self._cap.release()
            raise CameraError(f"camera {index} could not be opened")
        self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
        self._cap.set(cv2.CAP_PROP_FPS, float(fps))

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._frame = None
        self._error = None
        self._capture_fps = 0.0
        self._thread = None
        if not self._is_file_source(index):
            self._thread = threading.Thread(
                target=self._capture_loop, name="camera-%s" % index, daemon=True)
            self._thread.start()

    @staticmethod
    def _is_file_source(index):
        try:
            return os.path.isfile(str(index))
        except (TypeError, ValueError):
            return False

    def _capture_loop(self):
        times = deque()
        while not self._stop.is_set():
            try:
                ok, frame = self._cap.read()
            except Exception as exc:
                with self._lock:
                    self._error = f"camera {self._index} read failed: {exc}"
                self._ready.set()
                return
            if not ok or frame is None:
                with self._lock:
                    self._error = f"camera {self._index} stopped returning frames"
                self._ready.set()
                return
            now = time.monotonic()
            times.append(now)
            while len(times) > 2 and now - times[0] > self.FPS_WINDOW_S:
                times.popleft()
            span = times[-1] - times[0]
            fps = ((len(times) - 1) / span
                   if len(times) >= 2 and span > 0.0 else 0.0)
            with self._lock:
                self._frame = frame
                self._capture_fps = fps
            self._ready.set()

    def capture_fps(self, source=None):
        """Measured frame rate of the background capture thread.

        ``None`` for synchronous file sources, which have no capture thread.
        """
        if self._thread is None:
            return None
        with self._lock:
            return float(self._capture_fps)

    def read(self):
        if self._thread is None:
            try:
                ok, frame = self._cap.read()
            except Exception as exc:
                raise CameraError(
                    f"camera {self._index} read failed: {exc}") from exc
            if not ok or frame is None:
                raise CameraError(f"camera {self._index} stopped returning frames")
            return ok, frame

        if not self._ready.is_set():
            self._ready.wait(timeout=self.FIRST_FRAME_TIMEOUT_S)
        with self._lock:
            error = self._error
            frame = self._frame
        if error is not None:
            raise CameraError(error)
        if frame is None:
            raise CameraError(f"camera {self._index} returned no frame")
        return True, frame

    def release(self):
        self._stop.set()
        thread, self._thread = self._thread, None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.0)
        self._cap.release()


class MultiCamera:
    """Main camera for vision; optional second camera for QR decoding."""

    def __init__(self, main, qr=None):
        self._main = main
        self._qr = qr

    def read(self):
        return self._main.read()

    def qr_read(self):
        if self._qr is None:
            return self._main.read()
        return self._qr.read()

    def capture_fps(self, source="main"):
        if source == "qr" and self._qr is not None:
            return self._qr.capture_fps(source)
        return self._main.capture_fps(source)

    def release(self):
        self._main.release()
        if self._qr is not None:
            self._qr.release()


class CameraFactory:
    """Build the main/QR camera pair from typed config."""

    def __init__(self, config):
        self._config = config

    def create(self):
        cam = self._config.camera
        main = USBCamera(cam.main_index, cam.width, cam.height, cam.fps)
        if cam.qr_index is None or cam.qr_index == cam.main_index:
            return main
        try:
            qr = USBCamera(cam.qr_index, cam.width, cam.height, cam.fps)
        except Exception:
            main.release()
            raise
        return MultiCamera(main, qr)
