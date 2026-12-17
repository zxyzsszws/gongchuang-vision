"""WeChatQRCode detector wrapper (object per Vision instance)."""
import os

import cv2
import numpy as np

_MODEL_FILES = ("detect.prototxt", "detect.caffemodel",
                "sr.prototxt", "sr.caffemodel")


class QrDetector:
    """Lazy WeChatQRCode detector; no module-level global state."""

    def __init__(self, model_dir=""):
        self.model_dir = model_dir or ""
        self._det = None
        self.source = None

    def _model_paths(self):
        if not self.model_dir:
            return None
        paths = [os.path.join(self.model_dir, name) for name in _MODEL_FILES]
        return paths if all(os.path.isfile(p) for p in paths) else None

    def _ensure(self):
        if self._det is not None:
            return
        paths = self._model_paths()
        if paths:
            self._det = cv2.wechat_qrcode_WeChatQRCode(*paths)
            self.source = "files"
        else:
            self._det = cv2.wechat_qrcode_WeChatQRCode()
            self.source = "default"

    def detect(self, img):
        """Return [{'text': str, 'points': ndarray(N,2)}, ...] for one frame."""
        self._ensure()
        try:
            texts, points = self._det.detectAndDecode(img)
        except cv2.error:
            return []
        texts = list(texts or ())
        points = list(points) if points is not None else []
        found = []
        for i in range(max(len(texts), len(points))):
            text = texts[i] if i < len(texts) else ""
            try:
                pts = np.asarray(points[i], dtype=float).reshape(-1, 2)
            except (TypeError, IndexError, ValueError):
                pts = None
            if pts is None or len(pts) < 3:
                found.append({"text": text, "points": None})
            else:
                found.append({"text": text, "points": pts})
        return found

    def decode(self, img):
        """Return (first decoded text or None, detections from same frame)."""
        found = self.detect(img)
        text = next((item["text"] for item in found if item["text"]), None)
        return text, found
