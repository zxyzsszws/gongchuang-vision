"""Vision perception: camera frames -> measurements for the three protocol tasks.

The perception layer only answers on demand; it never publishes anything by itself:

| task | request             | entry point    |
|------|---------------------|----------------|
| 1    | QR code             | ``qr()``       |
| 2    | turntable 3 regions | ``turntable()``|
| 3    | three-circle pose   | ``targets()``  |

``preview()`` hands already computed frames/detections to the debug view. It never
draws on the source frame; the frontend draws markers on top of a copy, and the
offline overlay helpers also work on copies.
"""
import math
import time

import cv2
import numpy as np

from ..algorithms.color_detect import measure_regions, region_specs
from ..algorithms.qr_decode import QrDetector
from ..algorithms.ring_detect import detect_targets, pick_main
from .camera import CameraError
from .preview import QrPreviewData

# Overlay-only displacement threshold (pixels) for "still" display.
OVERLAY_STILL_PX = 1.0


class VisionPerceive:
    """Frame access, detection caches and task-facing measurement methods."""

    def __init__(self, cam, config):
        self._cam = cam
        self._config = config
        self._qr_detector = QrDetector(config.camera.qr_model_dir)
        self._target_cfg = config.target
        self._hsv_table = config.color.hsv_table
        self._regions = region_specs(config.turntable.regions)
        self._motion_roi = config.turntable.motion_roi

        self._frame = None
        self._frame_new = False
        self._targets_cache = None
        self._prev_small = None
        self._last_motion = 0.0

        # Display-only state (never part of task decisions).
        self.last_readings = ()
        self.last_qr_text = None
        self.last_qr_boxes = ()
        self.last_qr_found = 0
        self.overlay_shift = {}
        self.overlay_still_s = {}
        self._ov_prev_readings = None
        self._ov_still_since = {}

    # ---------- frames and detections ----------

    def _read(self):
        ok, img = self._cam.read()
        if not ok or img is None:
            raise CameraError("camera returned no frame")
        self._frame_new = img is not self._frame
        self._frame = img
        self._targets_cache = None
        return self._frame

    def _read_qr(self):
        reader = getattr(self._cam, "qr_read", None)
        ok, img = reader() if reader is not None else self._cam.read()
        if not ok or img is None:
            raise CameraError("QR camera returned no frame")
        return img

    @property
    def has_qr_camera(self) -> bool:
        return getattr(self._cam, "qr_read", None) is not None

    @property
    def qr_from_main(self) -> bool:
        return bool(getattr(self._cam, "qr_from_main", False))

    @property
    def qr_model_dir(self) -> str:
        return self._config.camera.qr_model_dir

    @property
    def qr_detector_source(self):
        return self._qr_detector.source

    @property
    def qr_boxes(self):
        return self.last_qr_boxes

    @property
    def regions(self):
        return self._regions

    @property
    def focal_px(self):
        value = self._config.circle.focal_px
        if value is None:
            return None
        value = float(value)
        if not math.isfinite(value) or value <= 0.0:
            return None
        return value

    def frame_size(self):
        img = self._read()
        return (int(img.shape[1]), int(img.shape[0]))

    def targets(self):
        img = self._read()
        if self._targets_cache is None:
            self._targets_cache = detect_targets(img, self._target_cfg)
        return list(self._targets_cache)

    def ring(self):
        obs = self.targets()
        if not obs:
            return None
        w, h = self.frame_size()
        return pick_main(obs, (w / 2.0, h / 2.0),
                         min_rings=int(self._target_cfg.get("min_rings", 3)))

    # ---------- FSM task entries ----------

    def qr(self):
        img = self._read_qr()
        text, found = self._qr_detector.decode(img)
        boxes = []
        for item in found:
            pts = item.get("points")
            if pts is not None:
                boxes.append((item.get("text", ""), pts))
            elif item.get("text"):
                boxes.append((item["text"], None))
        self.last_qr_found = len(found)
        self.last_qr_boxes = tuple(boxes)
        self.last_qr_text = text
        return text

    def turntable(self):
        img = self._read()
        readings = measure_regions(img, self._regions, self._hsv_table)
        self.last_readings = readings
        return readings, self._motion(img)

    def _motion(self, img):
        if not self._frame_new:
            return self._last_motion
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        roi = self._motion_roi
        if roi:
            x1, y1, x2, y2 = (int(v) for v in roi)
            gray = gray[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
        if gray.size == 0:
            return self._last_motion
        small = cv2.resize(gray, (400, 325), interpolation=cv2.INTER_AREA)
        if self._prev_small is None or self._prev_small.shape != small.shape:
            self._prev_small = small
            self._last_motion = 0.0
            return 0.0
        diff = float(cv2.absdiff(small, self._prev_small).mean())
        self._prev_small = small
        self._last_motion = diff
        return diff

    # ---------- display-only region motion ----------

    def _track_overlay_motion(self, readings):
        now = time.monotonic()
        prev = self._ov_prev_readings or {}
        self._ov_prev_readings = {r.index: r for r in readings}
        shift, still = {}, {}
        for r in readings:
            p = prev.get(r.index)
            d = None
            if (p is not None and r.color > 0 and p.color == r.color
                    and r.inside_ratio > 0 and p.inside_ratio > 0):
                d = (float(r.blob_center[0] - p.blob_center[0]),
                     float(r.blob_center[1] - p.blob_center[1]))
            shift[r.index] = d
            if d is None:
                still[r.index] = None
                self._ov_still_since.pop(r.index, None)
                continue
            if float(np.hypot(d[0], d[1])) >= OVERLAY_STILL_PX:
                self._ov_still_since[r.index] = now
            else:
                self._ov_still_since.setdefault(r.index, now)
            still[r.index] = now - self._ov_still_since[r.index]
        self.overlay_shift, self.overlay_still_s = shift, still

    # ---------- debug preview ----------

    def scan_preview(self):
        """Read one QR-camera frame for the debug pane and return QrPreviewData.

        Decoding errors are reported via ``note`` instead of propagating, so a
        broken QR frame never breaks the web debug stream.
        """
        img = self._read_qr()
        try:
            text, found = self._qr_detector.decode(img)
        except Exception as exc:
            return QrPreviewData(image=img, note="QR decode error: %s" % (exc,))
        boxes = []
        for item in found:
            pts = item.get("points")
            if pts is not None:
                boxes.append((item.get("text", ""), pts))
            elif item.get("text"):
                boxes.append((item["text"], None))
        return QrPreviewData(image=img, text=text, boxes=tuple(boxes),
                             from_main=bool(self.qr_from_main))

    def preview(self):
        """Read one main-camera frame and return ``(frame, targets)``.

        Uses the same cache as the task entries so a frame is detected once.
        Always reads a fresh frame because the debug view shows "now".
        """
        img = self._read()
        if self._targets_cache is None:
            self._targets_cache = detect_targets(img, self._target_cfg)
        self.last_readings = measure_regions(img, self._regions, self._hsv_table)
        self._track_overlay_motion(self.last_readings)
        return img, list(self._targets_cache)
