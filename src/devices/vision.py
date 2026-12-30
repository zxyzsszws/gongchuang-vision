"""Vision perception: camera frames -> measurements for the three protocol tasks.

The perception layer only answers on demand; it never reads a camera or
publishes anything by itself:

| task | request             | entry point          |
|------|---------------------|----------------------|
| 1    | QR code             | ``qr_solve()``       |
| 2    | turntable 3 regions | ``turntable_solve()``|
| 3    | three-circle pose   | ``pose_solve()``     |

Each call reads one frame and solves only the measurements needed for that
request exactly once. Task 2 skips concentric-ring target detection (``targets``
is empty); task 3 skips turntable region measurement and motion (``regions`` and
``readings`` are empty, ``motion`` is None). The returned ``SolvedFrame`` is
shared by the task decision and the debug stream, so the same image is never
decoded or measured a second time.
"""
from dataclasses import dataclass
import math

import cv2
import numpy as np

from ..algorithms.color_detect import color_mask, measure_regions, region_specs
from ..algorithms.qr_decode import QrDetector
from ..algorithms.ring_detect import detect_targets
from .camera import CameraError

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
    motion_regions: tuple = ()
    regions: tuple = ()
    focal_px: float | None = None
    qr_text: str | None = None
    qr_boxes: tuple = ()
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
        tt = config.turntable
        self._min_fraction = float(tt.min_fraction)
        self._max_runner_up = float(tt.max_runner_up)
        self._min_inside_ratio = float(tt.min_inside_ratio)
        self._presence = str(tt.presence or "fraction")

        self._frame = None
        self._frame_new = False
        self._prev_small = None
        self._last_motion = 0.0
        self._last_motion_regions = ()
        self._motion_missing = False
        self._motion_prev_colors = None

        # Display/context state (never part of task decisions).
        self.last_qr_text = None
        self.last_qr_boxes = ()
        self.last_qr_found = 0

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
        """Combined main-camera solve kept for compatibility/debug only.

        Task 3 requests use ``pose_solve()`` and task 2 requests use
        ``turntable_solve()``; neither goes through this combined path.
        """
        return self._solve_main(with_targets=True, with_regions=True)

    def pose_solve(self):
        """Read one main-camera frame for task 3: concentric-ring targets only.

        Task 3 only needs ``targets`` and ``frame_size``; skip task 2's region
        color measurement and motion (``regions`` / ``readings`` stay empty and
        ``motion`` is None).
        """
        return self._solve_main(with_targets=True, with_regions=False)

    def turntable_solve(self):
        """Read one main-camera frame for task 2: regions + motion only.

        Task 2 does not need concentric-ring targets, so skip the expensive
        ``detect_targets`` pass; ``targets`` in the returned frame stays empty.
        """
        return self._solve_main(with_targets=False, with_regions=True)

    def _solve_main(self, with_targets, with_regions):
        """Read one main-camera frame and solve only the requested measurements."""
        img = self._read()
        targets = (tuple(detect_targets(img, self._target_cfg))
                   if with_targets else ())
        if with_regions:
            readings = measure_regions(img, self._regions, self._hsv_table)
            motion, motion_regions = self._motion(img, readings)
            regions = tuple(self._regions)
        else:
            readings = ()
            motion = None
            motion_regions = ()
            regions = ()
        h, w = img.shape[:2]
        return SolvedFrame(
            source="main", frame=img, frame_size=(int(w), int(h)),
            targets=targets, readings=readings, motion=motion,
            motion_regions=motion_regions,
            regions=regions, focal_px=self.focal_px,
            qr_text=self.last_qr_text, qr_boxes=self.last_qr_boxes,
        )

    def _motion(self, img, readings):
        """三区域主色块色号掩膜相对上一帧的变化百分比（0~100）。

        small 是缩小后的色号图：每个区域圆内当前主色块（主导色像素）置为该
        色号（1~6），其他位置为 0。motion = small 与 prev_small 色号或有无
        不同的像素数 /（当前或上一帧存在物料的各区域面积之和）* 100，等半径
        时就是「存在物料的区域个数 × 单个区域面积」，范围 0~100。单个区域面积
        直接用配置半径按 small 图比例换算：π·(radius·scale_x)·(radius·scale_y)，
        不再逐像素统计；分母按占用区域归一化，避免空区域把变化百分比冲淡；
        像素置色号而不只是 1，所以物料更换、主导色变化时即使占满同一个圆也会
        被算作变化。
        三个区域都认不出主色时没有可比较的色块，保留上一帧 motion 与
        prev_small，避免把「没看到色块」误判成「停住」；重新看到主色块时，
        若色号已与冻结前不同，则不能只按旧掩膜形状相减（旧掩膜可能只剩
        很小的边缘），按整区变化计，避免新物料刚进入时 motion 突然掉下去。
        """
        if not self._frame_new:
            return self._last_motion, self._last_motion_regions
        mask, active_regions = self._region_color_mask(img, readings)
        if mask is None:
            self._motion_missing = True
            self._last_motion_regions = ()
            return self._last_motion, ()
        small = cv2.resize(mask, MOTION_SMALL_SIZE, interpolation=cv2.INTER_NEAREST)
        colors = self._region_colors(readings)
        if self._prev_small is None or self._prev_small.shape != small.shape:
            self._prev_small = small
            self._motion_prev_colors = colors
            self._motion_missing = False
            self._last_motion = 0.0
            self._last_motion_regions = active_regions
            return 0.0, active_regions
        changed = int(cv2.countNonZero(cv2.absdiff(small, self._prev_small)))
        prev_colors = self._motion_prev_colors or tuple(0 for _ in colors)
        region_areas = self._region_areas(img.shape[:2])
        area = float(sum(
            region_area
            for now, before, region_area in zip(colors, prev_colors, region_areas)
            if now > 0 or before > 0))
        if self._motion_missing and colors != self._motion_prev_colors:
            changed = area
        self._motion_missing = False
        diff = min(100.0, changed * 100.0 / area) if area > 0 else 0.0
        self._prev_small = small
        self._motion_prev_colors = colors
        self._last_motion = diff
        self._last_motion_regions = active_regions
        return diff, active_regions

    def _region_colors(self, readings):
        """按区域顺序给出这一帧通过到位判据的色号（未通过/认不出记 0）。"""
        by_index = {r.index: int(r.color) for r in readings
                    if self._region_color_ok(r)}
        return tuple(by_index.get(region.index, 0) for region in self._regions)

    def _region_color_ok(self, reading):
        """主色是否同时满足 ``turntable`` 的到位判据（占比 / 第二名 / 完整度）。

        不满足判据的杂色（例如只占 0.138 的边缘红色块）不能进入 motion 掩膜，
        否则转盘停稳时颜色的轻微抖动也会被算成运动，拖慢或漏判停稳。
        """
        if reading is None or reading.color <= 0:
            return False
        presence = self._presence
        if presence == "containment":
            return float(reading.inside_ratio) >= self._min_inside_ratio
        if presence == "centroid":
            return True
        return (float(reading.fraction) >= self._min_fraction
                and float(reading.runner_up_fraction) <= self._max_runner_up)

    def _region_color_mask(self, img, readings):
        """生成当前帧参与 motion 的色号掩膜，并返回这些区域的区域号。"""
        h, w = img.shape[:2]
        mask = np.zeros((h, w), np.uint8)
        active = []
        by_index = {r.index: r for r in readings}
        for region in self._regions:
            reading = by_index.get(region.index)
            if reading is None or not self._region_color_ok(reading):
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
            active.append(int(region.index))
        if self._motion_roi:
            self._clip_roi(mask)
        if cv2.countNonZero(mask) == 0:
            return None, ()
        return mask, tuple(active)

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

    def _region_areas(self, shape):
        """每个区域在 small 图上的面积：π·(radius·scale_x)·(radius·scale_y)。"""
        h, w = shape[:2]
        if w <= 0 or h <= 0:
            return tuple(0.0 for _ in self._regions)
        sx = MOTION_SMALL_SIZE[0] / float(w)
        sy = MOTION_SMALL_SIZE[1] / float(h)
        return tuple(
            math.pi * (float(region.radius) * sx) * (float(region.radius) * sy)
            for region in self._regions)

    def _region_area(self, shape):
        """三个区域在 small 图上的总面积。"""
        return sum(self._region_areas(shape))
