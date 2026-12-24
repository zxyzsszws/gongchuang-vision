"""Vision perception: camera frames -> measurements for the three protocol tasks.

The perception layer only answers on demand; it never reads a camera or
publishes anything by itself:

| task | request             | entry point          |
|------|---------------------|----------------------|
| 1    | QR code             | ``qr_solve()``       |
| 2    | turntable 3 regions | ``turntable_solve()``|
| 3    | three-circle pose   | ``main_solve()``     |

Each call reads one frame and solves only the measurements needed for that
request exactly once. Task 2 skips concentric-ring target detection (``targets``
is empty); task 3 still runs it. The returned ``SolvedFrame`` is shared by the
task decision and the debug stream, so the same image is never decoded or
measured a second time.
"""
from dataclasses import dataclass, field
import math
import time

import cv2
import numpy as np

from ..algorithms.color_detect import color_mask, measure_regions, region_specs
from ..algorithms.qr_decode import QrDetector
from ..algorithms.ring_detect import detect_targets
from .camera import CameraError

# Overlay-only displacement threshold (pixels) for "still" display.
OVERLAY_STILL_PX = 1.0

# 任务 2 的 motion 用一张缩小后的三区域主色块色号图来算。
MOTION_SMALL_SIZE = (400, 325)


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
        self._motion_missing = False
        self._motion_prev_colors = None
        self._motion_region_shape = None
        self._motion_region_area = 0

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
        """Read one main-camera frame for task 3: targets + regions + motion."""
        return self._solve_main(with_targets=True)

    def turntable_solve(self):
        """Read one main-camera frame for task 2: regions + motion only.

        Task 2 does not need concentric-ring targets, so skip the expensive
        ``detect_targets`` pass; ``targets`` in the returned frame stays empty.
        """
        return self._solve_main(with_targets=False)

    def _solve_main(self, with_targets):
        """Read one main-camera frame and solve the measurements once."""
        img = self._read()
        targets = (tuple(detect_targets(img, self._target_cfg))
                   if with_targets else ())
        readings = measure_regions(img, self._regions, self._hsv_table)
        motion = self._motion(img, readings)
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

    def _motion(self, img, readings):
        """三区域主色块色号掩膜相对上一帧的变化百分比（0~100）。

        small 是缩小后的色号图：每个区域圆内当前主色块（主导色像素）置为该
        色号（1~6），其他位置为 0。motion = small 与 prev_small 色号或有无
        不同的像素数 / 三个区域圆的总像素数 * 100，范围 0~100，与原来的
        motion_on=2.0 / motion_off=1.0 门限量级一致。像素置色号而不只是 1，
        所以物料更换、主导色变化时即使占满同一个圆也会被算作变化。
        三个区域都认不出主色时没有可比较的色块，保留上一帧 motion 与
        prev_small，避免把「没看到色块」误判成「停住」；重新看到主色块时，
        若色号已与冻结前不同，则不能只按旧掩膜形状相减（旧掩膜可能只剩
        很小的边缘），按整区变化计，避免新物料刚进入时 motion 突然掉下去。
        """
        if not self._frame_new:
            return self._last_motion
        mask = self._region_color_mask(img, readings)
        if mask is None:
            self._motion_missing = True
            return self._last_motion
        small = cv2.resize(mask, MOTION_SMALL_SIZE, interpolation=cv2.INTER_NEAREST)
        colors = self._region_colors(readings)
        if self._prev_small is None or self._prev_small.shape != small.shape:
            self._prev_small = small
            self._motion_prev_colors = colors
            self._motion_missing = False
            self._last_motion = 0.0
            return 0.0
        changed = int(cv2.countNonZero(cv2.absdiff(small, self._prev_small)))
        area = self._region_area(img.shape[:2])
        if self._motion_missing and colors != self._motion_prev_colors:
            changed = area
        self._motion_missing = False
        diff = (changed * 100.0 / area) if area > 0 else 0.0
        self._prev_small = small
        self._motion_prev_colors = colors
        self._last_motion = diff
        return diff

    def _region_colors(self, readings):
        """按区域顺序给出这一帧认出的色号（认不出记 0），用来判断重新识别时是否换了颜色。"""
        by_index = {r.index: int(r.color) for r in readings if r.color > 0}
        return tuple(by_index.get(region.index, 0) for region in self._regions)

    def _region_color_mask(self, img, readings):
        """三个区域里各自主色块置为当前色号、其他位置置 0；一个主色块都看不到时返回 None。"""
        h, w = img.shape[:2]
        mask = np.zeros((h, w), np.uint8)
        by_index = {r.index: r for r in readings}
        for region in self._regions:
            reading = by_index.get(region.index)
            if reading is None or reading.color <= 0:
                continue
            entry = self._hsv_table.get(reading.color)
            if not entry:
                continue
            cx, cy = region.center
            rad = max(1, int(round(region.radius)))
            x0, x1 = max(0, int(round(cx)) - rad - 1), min(w, int(round(cx)) + rad + 2)
            y0, y1 = max(0, int(round(cy)) - rad - 1), min(h, int(round(cy)) + rad + 2)
            if x1 <= x0 or y1 <= y0:
                continue
            hsv = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
            m = color_mask(hsv, entry)
            if m is None:
                continue
            circle = np.zeros((y1 - y0, x1 - x0), np.uint8)
            cv2.circle(circle, (int(round(cx)) - x0, int(round(cy)) - y0),
                       rad, 255, -1)
            m = cv2.bitwise_and(m, circle)
            if cv2.countNonZero(m) == 0:
                continue
            sub = mask[y0:y1, x0:x1]
            sub[m > 0] = int(reading.color)
        if self._motion_roi:
            self._clip_roi(mask)
        return mask if cv2.countNonZero(mask) > 0 else None

    def _clip_roi(self, mask):
        """配置了 turntable.motion_roi 时，只保留矩形内的像素。"""
        try:
            x1, y1, x2, y2 = (int(v) for v in self._motion_roi)
        except (TypeError, ValueError):
            return
        h, w = mask.shape[:2]
        x1, x2 = max(0, min(w, x1)), max(0, min(w, x2))
        y1, y2 = max(0, min(h, y1)), max(0, min(h, y2))
        if x2 <= x1 or y2 <= y1:
            mask[:] = 0
            return
        if y1 > 0:
            mask[:y1, :] = 0
        if y2 < h:
            mask[y2:, :] = 0
        if x1 > 0:
            mask[:, :x1] = 0
        if x2 < w:
            mask[:, x2:] = 0

    def _region_area(self, shape):
        """三个区域圆在 small 图上的总像素数（预计算并缓存）。"""
        if self._motion_region_shape != shape or self._motion_region_area <= 0:
            full = np.zeros(shape, np.uint8)
            for region in self._regions:
                cx, cy = region.center
                rad = max(1, int(round(region.radius)))
                cv2.circle(full, (int(round(cx)), int(round(cy))), rad, 1, -1)
            if self._motion_roi:
                self._clip_roi(full)
            small = cv2.resize(full, MOTION_SMALL_SIZE,
                               interpolation=cv2.INTER_NEAREST)
            self._motion_region_shape = shape
            self._motion_region_area = int(cv2.countNonZero(small))
        return self._motion_region_area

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
