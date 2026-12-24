"""Vision perception: camera frames -> measurements for the three protocol tasks.

The perception layer only answers on demand; it never reads a camera or
publishes anything by itself:

| task | request             | entry point    |
|------|---------------------|----------------|
| 1    | QR code             | ``qr_solve()`` |
| 2    | turntable 3 regions | ``main_solve()``|
| 3    | three-circle pose   | ``main_solve()``|

Each call reads one frame and solves all measurements needed for that request
exactly once. The returned ``SolvedFrame`` is shared by the task decision and
the debug stream, so the same image is never decoded/measured a second time.
"""
from dataclasses import dataclass, field
import math
import time

import cv2
import numpy as np

from ..algorithms.color_detect import measure_regions, region_specs
from ..algorithms.qr_decode import QrDetector
from ..algorithms.ring_detect import detect_targets
from .camera import CameraError

# Overlay-only displacement threshold (pixels) for "still" display.
OVERLAY_STILL_PX = 1.0


@dataclass
class SolvedFrame:
    """One camera frame plus every measurement computed from it."""

    source: str
    frame: object
    frame_size: tuple
    task: int | None = None
    targets: tuple = ()
    readings: tuple = ()
    motion: float | None = None
    regions: tuple = ()
    focal_px: float | None = None
    qr_text: str | None = None
    qr_boxes: tuple = ()
    region_shift: dict = field(default_factory=dict)
    region_still_s: dict = field(default_factory=dict)
    note: str | None = None


class VisionPerceive:
    """Frame access and task-facing single-pass measurement methods."""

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
        self._prev_small = None
        self._last_motion = 0.0

        # Display/context state (never part of task decisions).
        self.last_readings = ()
        self.last_qr_text = None
        self.last_qr_boxes = ()
        self.last_qr_found = 0
        self.overlay_shift = {}
        self.overlay_still_s = {}
        self._ov_prev_readings = None
        self._ov_still_since = {}

    # ---------- frames ----------

    def _read(self):
        ok, img = self._cam.read()
        if not ok or img is None:
            raise CameraError("camera returned no frame")
        self._frame_new = img is not self._frame
        self._frame = img
        return self._frame

    def _read_qr(self):
        reader = getattr(self._cam, "qr_read", None)
        ok, img = reader() if reader is not None else self._cam.read()
        if not ok or img is None:
            raise CameraError("QR camera returned no frame")
        return img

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

    # ---------- one-frame solves shared by task and debug ----------

    def qr_solve(self):
        """Read/decode one QR-camera frame, returning this frame's result."""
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
        h, w = img.shape[:2]
        return SolvedFrame(
            source="qr", frame=img, frame_size=(int(w), int(h)),
            focal_px=self.focal_px, qr_text=text,
            qr_boxes=self.last_qr_boxes,
        )

    def main_solve(self):
        """Read one main-camera frame and solve all measurements once.

        The returned frame, targets and region readings are the exact objects
        the task decision uses and the debug stream publishes.
        """
        img = self._read()
        targets = tuple(detect_targets(img, self._target_cfg))
        readings = measure_regions(img, self._regions, self._hsv_table)
        motion = self._motion(img)
        self.last_readings = readings
        self._track_overlay_motion(readings)
        h, w = img.shape[:2]
        return SolvedFrame(
            source="main", frame=img, frame_size=(int(w), int(h)),
            targets=targets, readings=readings, motion=motion,
            regions=tuple(self._regions), focal_px=self.focal_px,
            qr_text=self.last_qr_text, qr_boxes=self.last_qr_boxes,
            region_shift=dict(self.overlay_shift),
            region_still_s=dict(self.overlay_still_s),
        )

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
