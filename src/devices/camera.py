"""USB camera sources and fail-fast camera assembly."""
import cv2


class CameraError(RuntimeError):
    """Raised when a required camera cannot be opened or read."""


class USBCamera:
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

    def read(self):
        ok, frame = self._cap.read()
        if not ok or frame is None:
            raise CameraError(f"camera {self._index} stopped returning frames")
        return ok, frame

    def release(self):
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
