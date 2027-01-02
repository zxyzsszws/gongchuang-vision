"""任务 3 逐帧分步可视化：读取视频，对每一帧跑同心圆检测 + 三圆位姿解算。

检测与解算参数全部读取 ``config/default.yaml``（与线上任务 3 同一套配置与
同一条 ``build_pipeline`` 步骤链）。每一帧按步骤取流水线中间结果，拼成一张
4x4 分步面板：

    01 原图 + ROI          02 ROI 裁剪          03 灰度
    04 高斯模糊            05 自适应阈值        06 开运算
    07 短弧提取            08 圆心投票热力图    09 峰值选择
    10 圆心精修            11 径向暗占比曲线    12 环检测（曲线标记）
    13 认环叠加            14 目标筛选          15 全图映射
    16 任务 3 位姿解算

用法：

    python tools/debug_pose_video.py "meta/circle location4.mp4"

    # 只看一段/每隔几帧，或不开窗口批量导出图片
    python tools/debug_pose_video.py video.mp4 --start 225 --end 405 --step 5
    python tools/debug_pose_video.py video.mp4 --no-window --out debug_frames

    # 可选：模拟任务 3 请求载荷里的 l、h（缺省 0,0；其余参数仍来自配置）
    python tools/debug_pose_video.py video.mp4 --l 0 --height 0

窗口播放时的按键：
    space   暂停 / 继续
    a / d   暂停时上一帧 / 下一帧
    s       保存当前分步面板（有 --out 时存到该目录，否则存当前目录）
    q       退出（Esc 同效）

``--out DIR`` 会把处理到的每一帧分步面板保存为 ``frame_000225.png``。
``--jsonl FILE`` 可选保存每帧关键中间量，便于事后统计。
"""
import argparse
import json
import math
import os
import sys
from dataclasses import dataclass

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.algorithms.circle_pose import solve_circle_pose  # noqa: E402
from src.algorithms.circle_pose.model import GRADE_BAD, CirclePose  # noqa: E402
from src.algorithms.ring_detect import (  # noqa: E402
    Context, build_pipeline, resolve_roi_rect)
from src.config import Config  # noqa: E402
from src.core.protocol import ST_NOT_READY, STATUS_NAMES  # noqa: E402

CONFIG_PATH = os.path.join(ROOT, "config", "default.yaml")
WINDOW_NAME = "task3-pose-steps"

# BGR
BG = (20, 20, 20)
PANEL_BG = (16, 16, 16)
WHITE = (240, 240, 240)
DIM = (160, 160, 160)
GRID = (55, 55, 55)
GREEN = (80, 220, 80)
RED = (60, 70, 240)
YELLOW = (60, 220, 240)
ORANGE = (40, 160, 255)
CYAN = (230, 200, 60)
MAGENTA = (230, 70, 230)

FONT = cv2.FONT_HERSHEY_SIMPLEX
PALETTE = (CYAN, YELLOW, GREEN, ORANGE, MAGENTA, (255, 160, 160),
           (160, 255, 255), (160, 160, 255), (200, 220, 120))
STATUS_ASCII = {0: "OK", 1: "NOT_READY", 2: "UNSOLVABLE", 3: "BAD_REQUEST"}


@dataclass
class FrameResult:
    idx: int
    frame: np.ndarray
    ctx: Context
    profiles_sampled: list
    pose: CirclePose
    roi: tuple
    cam_h_mm: float
    l_mm: int
    h_mm: int


# ---------- 单帧执行（完全复用线上流水线步骤，逐步读 ctx） ----------

def run_task3_frame(idx, frame, cfg, steps, l_mm, h_mm):
    """对一帧依次执行检测流水线每一步，并解算任务 3 位姿。"""
    ctx = Context(src=frame)
    profiles_sampled = None
    for step in steps:
        step.invoke(ctx)
        if step.name == "sample_profiles":
            profiles_sampled = [{
                "center": tuple(row["center"]),
                "radii": row["radii"].copy(),
                "prof": row["prof"].copy(),
                "rings": [],
            } for row in ctx.profiles]
    if profiles_sampled is None:
        profiles_sampled = [{
            "center": tuple(row["center"]),
            "radii": row["radii"].copy(),
            "prof": row["prof"].copy(),
            "rings": [],
        } for row in ctx.profiles]

    x0, y0 = ctx.offset
    if ctx.img is not None:
        rh, rw = ctx.img.shape[:2]
    else:
        rh, rw = frame.shape[:2]
        x0, y0 = 0, 0
    roi = (int(x0), int(y0), int(rw), int(rh))

    circle = cfg.circle
    diff = circle.diff
    cam_h = float(h_mm) + diff[2]
    focal_raw = circle.focal_px
    focal_ok = (isinstance(focal_raw, (int, float))
                and not isinstance(focal_raw, bool)
                and float(focal_raw) > 0.0)
    height_known = cam_h > 0.0
    if height_known and not focal_ok:
        pose = CirclePose(
            status=ST_NOT_READY, grade=GRADE_BAD,
            detail={"why": "配置里没有 focal_px，认不出那三个圆"})
    else:
        focal_for_solver = float(focal_raw) if focal_ok else 0.0
        pose = solve_circle_pose(
            list(ctx.targets_full), (int(frame.shape[1]), int(frame.shape[0])),
            r_mm=circle.r_mm, spacing_mm=circle.spacing_mm,
            focal_px=focal_for_solver, camera_height_mm=cam_h,
            arm_l_mm=float(l_mm), diff=diff,
            radius_tol=circle.radius_tol,
            spacing_tol=circle.spacing_tol,
            collinear_tol_px=circle.collinear_tol_px,
            scale_tol=circle.scale_tol,
            fallback_radius_range=cfg.target.get("search_radius"))
    return FrameResult(idx=idx, frame=frame, ctx=ctx,
                       profiles_sampled=profiles_sampled, pose=pose,
                       roi=roi, cam_h_mm=cam_h, l_mm=int(l_mm),
                       h_mm=int(h_mm))


# ---------- 基础绘图工具 ----------

def as_bgr(img):
    if img is None:
        return None
    arr = np.asarray(img)
    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    if arr.ndim == 3 and arr.shape[2] == 1:
        return cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2BGR)
    if arr.ndim == 3 and arr.shape[2] == 4:
        return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
    return arr


def clip_text(text, max_w, scale=0.4, thickness=1):
    text = str(text)
    if max_w <= 8:
        return ""
    if cv2.getTextSize(text, FONT, scale, thickness)[0][0] <= max_w:
        return text
    suffix = "..."
    out = text
    while out and cv2.getTextSize(out + suffix, FONT, scale,
                                  thickness)[0][0] > max_w:
        out = out[:-1]
    return out + suffix if out else ""


def tag(canvas, text, x, y, color, scale=0.38):
    h, w = canvas.shape[:2]
    text = clip_text(text, max(20, w - 4), scale)
    if not text:
        return
    (tw, th), _base = cv2.getTextSize(text, FONT, scale, 1)
    tx = int(max(2, min(w - tw - 4, x)))
    ty = int(max(th + 3, min(h - 2, y)))
    cv2.rectangle(canvas, (tx - 2, ty - th - 2), (tx + tw + 2, ty + 2),
                  (0, 0, 0), -1)
    cv2.putText(canvas, text, (tx, ty), FONT, scale, color, 1, cv2.LINE_AA)


class View:
    """把源图坐标等比适配进一个固定大小的面板。"""

    def __init__(self, src_w, src_h, view_w, view_h):
        self.sw = max(1, int(src_w))
        self.sh = max(1, int(src_h))
        self.vw = int(view_w)
        self.vh = int(view_h)
        self.k = min(self.vw / float(self.sw), self.vh / float(self.sh))
        self.dw = max(1, int(round(self.sw * self.k)))
        self.dh = max(1, int(round(self.sh * self.k)))
        self.dx = (self.vw - self.dw) // 2
        self.dy = (self.vh - self.dh) // 2

    def blank(self):
        return np.full((self.vh, self.vw, 3), PANEL_BG, np.uint8)

    def paste(self, img, alpha=1.0):
        canvas = self.blank()
        bgr = as_bgr(img)
        if bgr is None or bgr.size == 0:
            return canvas
        interp = cv2.INTER_AREA if self.k < 1.0 else cv2.INTER_LINEAR
        small = cv2.resize(bgr, (self.dw, self.dh), interpolation=interp)
        if alpha != 1.0:
            small = np.clip(small.astype(np.float32) * alpha, 0, 255).astype(np.uint8)
        canvas[self.dy:self.dy + self.dh, self.dx:self.dx + self.dw] = small
        return canvas

    def pt(self, x, y):
        return (int(round(self.dx + float(x) * self.k)),
                int(round(self.dy + float(y) * self.k)))

    def ln(self, value):
        return max(1, int(round(float(value) * self.k)))


def empty_tile(w, h, message="none"):
    canvas = np.full((h, w, 3), PANEL_BG, np.uint8)
    cv2.putText(canvas, message, (10, h // 2), FONT, 0.45, DIM, 1,
                cv2.LINE_AA)
    return canvas


def draw_polyline(canvas, view, cnt, color, closed=False, thickness=1):
    pts = np.asarray(cnt, np.int32).reshape(-1, 2)
    if len(pts) < 2:
        return
    poly = np.array([view.pt(x, y) for x, y in pts], np.int32).reshape(-1, 1, 2)
    cv2.polylines(canvas, [poly], closed, color, thickness, cv2.LINE_AA)


def vote_heat(ctx):
    acc = ctx.acc
    if acc is None or not getattr(acc, "size", 0):
        return None, 0.0
    arr = np.asarray(acc, dtype=np.float32)
    peak = float(arr.max())
    if peak <= 0.0:
        return None, peak
    norm = np.log1p(np.maximum(arr, 0.0)) / math.log1p(peak)
    u8 = np.clip(norm * 255.0, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(u8, cv2.COLORMAP_JET), peak


def fmt_pt(pt, digits=0):
    if pt is None:
        return "-"
    if digits <= 0:
        return "(%.0f,%.0f)" % (pt[0], pt[1])
    return "(%.*f,%.*f)" % (digits, pt[0], digits, pt[1])


# ---------- 16 个步骤面板 ----------

def _panel_input(res, w, h):
    fh, fw = res.frame.shape[:2]
    view = View(fw, fh, w, h)
    canvas = view.paste(res.frame)
    x0, y0, rw, rh = res.roi
    p1 = view.pt(x0, y0)
    p2 = view.pt(x0 + rw, y0 + rh)
    cv2.rectangle(canvas, p1, p2, ORANGE, 2, cv2.LINE_AA)
    tag(canvas, "ROI", p1[0] + 4, p1[1] + 15, ORANGE)
    return canvas


def _panel_crop(res, w, h):
    ctx = res.ctx
    if ctx.img is None:
        return empty_tile(w, h, "no crop")
    view = View(ctx.img.shape[1], ctx.img.shape[0], w, h)
    canvas = view.paste(ctx.img)
    tag(canvas, "offset=(%d,%d)" % ctx.offset, 4, 15, DIM)
    return canvas


def _panel_gray(res, w, h):
    gray = res.ctx.gray
    if gray is None:
        return empty_tile(w, h, "no gray")
    view = View(gray.shape[1], gray.shape[0], w, h)
    return view.paste(gray)


def _panel_blur(res, w, h):
    blurred = res.ctx.blurred
    if blurred is None:
        return empty_tile(w, h, "no blur")
    view = View(blurred.shape[1], blurred.shape[0], w, h)
    return view.paste(blurred)


def _panel_binary(res, w, h, which):
    ctx = res.ctx
    img = getattr(ctx, which, None)
    if img is None:
        return empty_tile(w, h, "no " + which)
    view = View(img.shape[1], img.shape[0], w, h)
    return view.paste(img)


def _panel_arcs(res, w, h):
    ctx = res.ctx
    if ctx.img is None:
        return empty_tile(w, h, "no ROI")
    view = View(ctx.img.shape[1], ctx.img.shape[0], w, h)
    canvas = view.paste(ctx.img, alpha=0.55)
    for arc in ctx.arcs:
        draw_polyline(canvas, view, arc["cnt"], GREEN, thickness=1)
        p = view.pt(*arc["c"])
        cv2.circle(canvas, p, 2, YELLOW, -1)
    tag(canvas, "arcs=%d" % len(ctx.arcs), 4, canvas.shape[0] - 5, GREEN)
    return canvas


def _panel_vote(res, w, h):
    ctx = res.ctx
    heat, peak = vote_heat(ctx)
    if heat is None:
        return empty_tile(w, h, "no votes (max=0)")
    view = View(heat.shape[1], heat.shape[0], w, h)
    canvas = view.paste(heat)
    tag(canvas, "max=%.2f" % peak, 4, 15, WHITE)
    return canvas


def _panel_peaks(res, w, h):
    ctx = res.ctx
    heat, _peak = vote_heat(ctx)
    sw = ctx.binary.shape[1] if ctx.binary is not None else 1
    sh = ctx.binary.shape[0] if ctx.binary is not None else 1
    if heat is None:
        view = View(sw, sh, w, h)
        canvas = view.blank()
    else:
        view = View(heat.shape[1], heat.shape[0], w, h)
        canvas = view.paste(heat)
    for i, (x, y, value) in enumerate(ctx.peaks):
        p = view.pt(x, y)
        cv2.circle(canvas, p, 5, GREEN, 1, cv2.LINE_AA)
        cv2.circle(canvas, p, 1, WHITE, -1)
        tag(canvas, "#%d" % i, p[0] + 5, p[1] - 5, WHITE, scale=0.32)
    if not ctx.peaks:
        tag(canvas, "no peaks", 4, 15, DIM)
    return canvas


def _panel_centers(res, w, h):
    ctx = res.ctx
    if ctx.img is None:
        return empty_tile(w, h, "no ROI")
    view = View(ctx.img.shape[1], ctx.img.shape[0], w, h)
    canvas = view.paste(ctx.img, alpha=0.55)
    for i, item in enumerate(ctx.centers):
        sx, sy = view.pt(*item["seed"])
        cx, cy = view.pt(*item["center"])
        cv2.circle(canvas, (sx, sy), 3, YELLOW, 1, cv2.LINE_AA)
        if math.hypot(cx - sx, cy - sy) >= 1:
            cv2.arrowedLine(canvas, (sx, sy), (cx, cy), GREEN, 1,
                            cv2.LINE_AA, tipLength=0.25)
        cv2.drawMarker(canvas, (cx, cy), GREEN, cv2.MARKER_CROSS,
                       9, 1, cv2.LINE_AA)
        tag(canvas, str(i), cx + 4, cy - 4, WHITE, scale=0.32)
    tag(canvas, "seed(yellow)->center(green)", 4,
        canvas.shape[0] - 5, YELLOW, scale=0.34)
    return canvas


def _panel_profiles(res, w, h, rings_mode, cfg):
    rows = res.ctx.profiles if rings_mode else res.profiles_sampled
    if not rows:
        return empty_tile(w, h, "no profiles")
    canvas = np.full((h, w, 3), PANEL_BG, np.uint8)
    left, right, top, bottom = 34, 8, 10, 20
    pw = max(10, w - left - right)
    ph = max(10, h - top - bottom)

    radii = np.asarray(rows[0]["radii"], dtype=np.float32)
    rmin, rmax = float(radii[0]), float(radii[-1])
    if rmax <= rmin:
        rmax = rmin + 1.0

    def x_of(r):
        return int(round(left + (float(r) - rmin) / (rmax - rmin) * pw))

    def y_of(v):
        v = max(0.0, min(1.0, float(v)))
        return int(round(top + (1.0 - v) * ph))

    # 网格与坐标
    for v in (0.0, 0.5, 1.0):
        y = y_of(v)
        cv2.line(canvas, (left, y), (left + pw, y), GRID, 1)
        cv2.putText(canvas, "%.1f" % v, (2, y + 4), FONT, 0.3, DIM, 1,
                    cv2.LINE_AA)
    for r in (rmin, (rmin + rmax) / 2.0, rmax):
        x = x_of(r)
        cv2.line(canvas, (x, top), (x, top + ph), GRID, 1)
        cv2.putText(canvas, "%.0f" % r, (x - 7, h - 5), FONT, 0.3, DIM, 1,
                    cv2.LINE_AA)
    cv2.rectangle(canvas, (left, top), (left + pw, top + ph), DIM, 1)

    min_dark = float(cfg.target.get("min_dark", 0.55))
    y_dark = y_of(min_dark)
    cv2.line(canvas, (left, y_dark), (left + pw, y_dark), ORANGE, 1)
    tag(canvas, "min_dark=%.2f" % min_dark, left + 4,
        max(14, y_dark - 3), ORANGE, scale=0.3)

    for i, row in enumerate(rows):
        color = PALETTE[i % len(PALETTE)]
        prof = np.asarray(row["prof"], dtype=np.float32)
        rr = np.asarray(row["radii"], dtype=np.float32)
        pts = np.array([[x_of(r), y_of(p)] for r, p in zip(rr, prof)],
                       np.int32).reshape(-1, 1, 2)
        cv2.polylines(canvas, [pts], False, color, 1, cv2.LINE_AA)
        if rings_mode:
            for radius, darkness in row.get("rings", ()):
                cv2.circle(canvas, (x_of(radius), y_of(darkness)), 4, color,
                           1, cv2.LINE_AA)
    tag(canvas, "r=[%.0f,%.0f] dark" % (rmin, rmax), 4, 13, DIM, scale=0.3)
    return canvas


def _panel_rings_overlay(res, w, h):
    ctx = res.ctx
    if ctx.img is None:
        return empty_tile(w, h, "no ROI")
    view = View(ctx.img.shape[1], ctx.img.shape[0], w, h)
    canvas = view.paste(ctx.img, alpha=0.55)
    for i, row in enumerate(ctx.profiles):
        p = view.pt(*row["center"])
        rings = row.get("rings") or []
        color = GREEN if rings else RED
        if rings:
            for radius, _dark in rings:
                cv2.circle(canvas, p, max(2, view.ln(radius)), color, 1,
                           cv2.LINE_AA)
            cv2.drawMarker(canvas, p, YELLOW, cv2.MARKER_CROSS, 8, 1)
            tag(canvas, "c%d n=%d r=%.0f" % (i, len(rings),
                                              rings[0][0]),
                p[0] + 4, p[1] - 4, color, scale=0.32)
        else:
            cv2.drawMarker(canvas, p, RED, cv2.MARKER_TILTED_CROSS,
                           8, 1, cv2.LINE_AA)
            tag(canvas, "c%d n=0" % i, p[0] + 4, p[1] - 4, RED, scale=0.3)
    return canvas


def _is_accepted_target(row, targets):
    cx, cy = row["center"]
    for t in targets:
        if math.hypot(cx - t.center[0], cy - t.center[1]) < 1.0:
            return True
    return False


def _panel_targets(res, w, h):
    ctx = res.ctx
    if ctx.img is None:
        return empty_tile(w, h, "no ROI")
    view = View(ctx.img.shape[1], ctx.img.shape[0], w, h)
    canvas = view.paste(ctx.img, alpha=0.55)
    for t in ctx.targets:
        p = view.pt(*t.center)
        cv2.circle(canvas, p, max(2, view.ln(t.radius_px)), GREEN, 2,
                   cv2.LINE_AA)
        cv2.drawMarker(canvas, p, GREEN, cv2.MARKER_CROSS, 9, 1, cv2.LINE_AA)
        tag(canvas, "T r=%.0f n=%d" % (t.radius_px, t.ring_count),
            p[0] + 4, p[1] - 4, GREEN)
    for i, row in enumerate(ctx.profiles):
        if _is_accepted_target(row, ctx.targets):
            continue
        p = view.pt(*row["center"])
        cv2.drawMarker(canvas, p, ORANGE, cv2.MARKER_TILTED_CROSS,
                       8, 1, cv2.LINE_AA)
        tag(canvas, "drop c%d" % i, p[0] + 4, p[1] - 4, ORANGE, scale=0.3)
    return canvas


def _panel_full_targets(res, w, h):
    ctx = res.ctx
    fh, fw = res.frame.shape[:2]
    view = View(fw, fh, w, h)
    canvas = view.paste(res.frame)
    x0, y0, rw, rh = res.roi
    cv2.rectangle(canvas, view.pt(x0, y0), view.pt(x0 + rw, y0 + rh),
                  ORANGE, 1, cv2.LINE_AA)
    for t in ctx.targets_full:
        p = view.pt(*t.center)
        cv2.circle(canvas, p, max(2, view.ln(t.radius_px)), CYAN, 2,
                   cv2.LINE_AA)
        cv2.drawMarker(canvas, p, YELLOW, cv2.MARKER_CROSS, 9, 1, cv2.LINE_AA)
        tag(canvas, "T r=%.0f n=%d" % (t.radius_px, t.ring_count),
            p[0] + 4, p[1] - 4, CYAN)
    return canvas


def _panel_pose(res, w, h):
    pose = res.pose
    fh, fw = res.frame.shape[:2]
    view = View(fw, fh, w, h)
    canvas = view.paste(res.frame)
    x0, y0, rw, rh = res.roi
    cv2.rectangle(canvas, view.pt(x0, y0), view.pt(x0 + rw, y0 + rh),
                  ORANGE, 1, cv2.LINE_AA)
    for i, (target, kept, _why) in enumerate(pose.judged):
        color = GREEN if kept else RED
        p = view.pt(*target.center)
        cv2.circle(canvas, p, max(2, view.ln(target.radius_px)), color, 2,
                   cv2.LINE_AA)
        cv2.drawMarker(canvas, p, color, cv2.MARKER_CROSS, 9, 1, cv2.LINE_AA)
        tag(canvas, "%s%d r=%.0f n=%d" % ("K" if kept else "X", i,
                                           target.radius_px, target.ring_count),
            p[0] + 4, p[1] - 4, color, scale=0.33)

    if pose.ok:
        ox, oy = pose.origin_px
        po = view.pt(ox, oy)
        th = math.radians(pose.yaw_deg)
        axis_len = max(24.0, min(fw, fh) * 0.12)
        for ux, uy, name in ((-math.cos(th), math.sin(th), "X"),
                             (math.sin(th), math.cos(th), "Y")):
            tp = view.pt(ox + ux * axis_len, oy + uy * axis_len)
            cv2.arrowedLine(canvas, po, tp, MAGENTA, 2, cv2.LINE_AA,
                            tipLength=0.25)
            tag(canvas, name, tp[0] + 3, tp[1] - 3, MAGENTA)
        cv2.circle(canvas, po, 5, YELLOW, 2, cv2.LINE_AA)
        tag(canvas, "origin", po[0] + 6, po[1] + 14, YELLOW, scale=0.32)
        if pose.body_px is not None:
            bp = view.pt(*pose.body_px)
            cv2.drawMarker(canvas, bp, YELLOW, cv2.MARKER_CROSS, 14, 2,
                           cv2.LINE_AA)
            tag(canvas, "BODY", bp[0] + 6, bp[1] - 6, YELLOW, scale=0.34)
    else:
        tag(canvas, "pose status=%d %s" % (
            pose.status, STATUS_ASCII.get(pose.status, "?")),
            4, 16, RED)
    return canvas


# ---------- 每帧面板组装 ----------

def _rings_counts_text(ctx):
    return " ".join("c%d:%d" % (i, len(row.get("rings") or ()))
                    for i, row in enumerate(ctx.profiles))


def _centers_text(items, limit=3):
    parts = []
    for i, item in enumerate(items[:limit]):
        parts.append("#%d%s->%s" % (i, fmt_pt(item["seed"]),
                                    fmt_pt(item["center"], 1)))
    if len(items) > limit:
        parts.append("+%d" % (len(items) - limit))
    return " ".join(parts) if parts else "-"


def _targets_text(targets, limit=3):
    parts = []
    for t in targets[:limit]:
        parts.append("%sr=%.0f/n%d" % (fmt_pt(t.center), t.radius_px,
                                       t.ring_count))
    if len(targets) > limit:
        parts.append("+%d" % (len(targets) - limit))
    return " ".join(parts) if parts else "-"


def _pose_detail_text(res):
    pose = res.pose
    detail = pose.detail or {}
    parts = []
    if pose.ok:
        parts.append("mm/px=%.4f grade=%d" % (pose.mm_per_px, pose.grade))
        if detail.get("rpx_mean") is not None:
            parts.append("rpx_mean=%.1f" % detail["rpx_mean"])
        if detail.get("spacing_px") is not None:
            parts.append("spacing=%.1f" % detail["spacing_px"])
    else:
        if detail.get("rpx_pred") is not None:
            parts.append("rpx=%.1f[%.1f,%.1f]" % (
                detail["rpx_pred"], detail.get("rpx_lo", 0.0),
                detail.get("rpx_hi", 0.0)))
        if detail.get("seen") is not None:
            parts.append("seen=%d" % detail["seen"])
        if detail.get("scale_err") is not None:
            parts.append("scale_err=%.3f" % detail["scale_err"])
        if detail.get("spacing_px") is not None:
            parts.append("spacing=%.1f" % detail["spacing_px"])
        if detail.get("candidates") is not None:
            parts.append("cand=%d" % detail["candidates"])
        if not parts:
            parts.append("see terminal for why")
    parts.append("kept=%d/%d" % (
        sum(1 for _t, kept, _w in pose.judged if kept), len(pose.judged)))
    return " ".join(parts)


def build_panels(res, cfg, cell_w, img_h):
    ctx = res.ctx
    target = cfg.target
    x0, y0, rw, rh = res.roi
    fh, fw = res.frame.shape[:2]
    gray = ctx.gray
    gray_stats = ("min=%d max=%d mean=%.1f" % (
        int(gray.min()), int(gray.max()), float(gray.mean()))
        if gray is not None and gray.size else "-")
    raw_white = (float(np.count_nonzero(ctx.binary_raw)) * 100.0
                 / ctx.binary_raw.size
                 if ctx.binary_raw is not None and ctx.binary_raw.size else 0.0)
    bin_white = (float(np.count_nonzero(ctx.binary)) * 100.0
                 / ctx.binary.size
                 if ctx.binary is not None and ctx.binary.size else 0.0)
    peaks = ctx.peaks or []
    top_peaks = " ".join("#%d%s=%.2f" % (i, fmt_pt((p[0], p[1])), p[2])
                         for i, p in enumerate(peaks[:2])) or "-"
    moves = [math.hypot(item["center"][0] - item["seed"][0],
                        item["center"][1] - item["seed"][1])
             for item in ctx.centers]
    rings_total = sum(len(row.get("rings") or ()) for row in ctx.profiles)
    ring_centers = sum(1 for row in ctx.profiles if row.get("rings"))
    sr = target.get("search_radius") or [10, 120]
    bands = target.get("profile_bands", [-1.5, 0.0, 1.5])
    detail = res.pose.detail or {}
    pose_line1 = "status=%d(%s) x=%.1f y=%.1f yaw=%.2f" % (
        res.pose.status, STATUS_ASCII.get(res.pose.status, "?"),
        res.pose.x_mm, res.pose.y_mm, res.pose.yaw_deg)
    pose_line2 = "h=%d cam_h=%.1f l=%d | %s" % (
        res.h_mm, res.cam_h_mm, res.l_mm, _pose_detail_text(res))

    panels = [
        ("[01] input + ROI",
         ["full %dx%d  ROI (%d,%d) %dx%d" % (fw, fh, x0, y0, rw, rh),
          "config target.roi=%r" % (target.get("roi"),)],
         _panel_input(res, cell_w, img_h)),
        ("[02] crop_roi",
         ["offset=(%d,%d) size=%dx%d" % (x0, y0, rw, rh),
          "full %dx%d -> ROI" % (fw, fh)],
         _panel_crop(res, cell_w, img_h)),
        ("[03] gray",
         ["BGR -> GRAY  %dx%d" % (rw, rh), gray_stats],
         _panel_gray(res, cell_w, img_h)),
        ("[04] gaussian_blur",
         ["ksize=%s sigma=%s" % (target.get("gaussian_ksize"),
                                  target.get("gaussian_sigma")),
          "blurred before adaptive threshold"],
         _panel_blur(res, cell_w, img_h)),
        ("[05] adaptive_threshold",
         ["block=%s c=%s MEAN_C BINARY_INV" % (
             target.get("threshold_block"), target.get("threshold_c")),
          "white=%.1f%%" % raw_white],
         _panel_binary(res, cell_w, img_h, "binary_raw")),
        ("[06] morph_open",
         ["ksize=%s iter=%s ellipse" % (target.get("open_ksize"),
                                        target.get("open_iter")),
          "white=%.1f%%" % bin_white],
         _panel_binary(res, cell_w, img_h, "binary")),
        ("[07] extract_short_arcs",
         ["arcs=%d  r_max=%.0f" % (len(ctx.arcs), float(sr[1]) + 10.0),
          "area %s..%s aspect>=%s len<=%s" % (
              target.get("arc_min_area"), target.get("arc_max_area"),
              target.get("arc_min_aspect"), target.get("arc_max_len"))],
         _panel_arcs(res, cell_w, img_h)),
        ("[08] vote_centers",
         ["acc max=%.2f  blur=%s" % (float(ctx.vote_peak or 0.0),
                                     target.get("vote_blur")),
          "normal voting (log color scale)"],
         _panel_vote(res, cell_w, img_h)),
        ("[09] select_peaks",
         ["peaks=%d rel=%s sep=%s top=%s" % (
             len(peaks), target.get("peak_rel"),
             target.get("seed_sep_px"), target.get("seed_top")),
          "top: " + top_peaks],
         _panel_peaks(res, cell_w, img_h)),
        ("[10] refine_centers",
         ["centers=%d step=%s rounds=%s top_k=%s" % (
             len(ctx.centers), target.get("refine_step"),
             target.get("refine_rounds"), target.get("refine_top_k")),
          "max_move=%.1fpx  %s" % (
              max(moves) if moves else 0.0,
              _centers_text(ctx.centers, limit=2))],
         _panel_centers(res, cell_w, img_h)),
        ("[11] sample_profiles",
         ["profiles=%d r=[%s,%s] angle=%s" % (
             len(res.profiles_sampled), sr[0], sr[1],
             target.get("profile_angle")),
          "bands=%s dark ratio vs radius" % (list(bands),)],
         _panel_profiles(res, cell_w, img_h, False, cfg)),
        ("[12] detect_rings",
         ["min_dark=%s min_drop=%s merge=%s" % (
             target.get("min_dark"), target.get("min_drop"),
             target.get("ring_merge_px")),
          "rings/center: %s (total=%d)" % (_rings_counts_text(ctx),
                                           rings_total)],
         _panel_profiles(res, cell_w, img_h, True, cfg)),
        ("[13] rings overlay",
         ["centers with rings=%d/%d total=%d" % (
             ring_centers, len(ctx.profiles), rings_total),
          "green=rings  red=no ring  yellow=center"],
         _panel_rings_overlay(res, cell_w, img_h)),
        ("[14] build_targets",
         ["min_rings=%s -> targets=%d" % (target.get("min_rings"),
                                          len(ctx.targets)),
          _targets_text(ctx.targets)],
         _panel_targets(res, cell_w, img_h)),
        ("[15] map_results_to_full_image",
         ["full targets=%d offset=(%d,%d)" % (
             len(ctx.targets_full), x0, y0),
          _targets_text(ctx.targets_full)],
         _panel_full_targets(res, cell_w, img_h)),
        ("[16] task3 pose",
         [pose_line1, pose_line2],
         _panel_pose(res, cell_w, img_h)),
    ]
    return panels


def compose_canvas(panels, status_text, cols=4, cell_w=400, img_h=260,
                   header_h=24, footer_h=36, status_h=26):
    tile_h = header_h + img_h + footer_h
    rows = max(1, int(math.ceil(len(panels) / float(cols))))
    width = cols * cell_w
    height = rows * tile_h + status_h
    canvas = np.full((height, width, 3), BG, np.uint8)
    for i, (title, lines, img) in enumerate(panels):
        row, col = divmod(i, cols)
        x = col * cell_w
        y = row * tile_h
        # 标题栏
        cv2.rectangle(canvas, (x, y), (x + cell_w, y + header_h),
                      (38, 38, 38), -1)
        cv2.putText(canvas, clip_text(title, cell_w - 8, 0.45),
                    (x + 5, y + 17), FONT, 0.45, WHITE, 1, cv2.LINE_AA)
        # 面板图
        tile = as_bgr(img)
        if tile is None:
            tile = empty_tile(cell_w, img_h)
        elif tile.shape[0] != img_h or tile.shape[1] != cell_w:
            tile = cv2.resize(tile, (cell_w, img_h),
                              interpolation=cv2.INTER_AREA)
        canvas[y + header_h:y + header_h + img_h,
               x:x + cell_w] = tile
        # 底部说明两行
        fy = y + header_h + img_h
        for j, line in enumerate((list(lines) + ["", ""])[:2]):
            text = clip_text(line, cell_w - 8, 0.36)
            cv2.putText(canvas, text, (x + 5, fy + 14 + j * 16),
                        FONT, 0.36, DIM, 1, cv2.LINE_AA)
        # 分隔线
        cv2.line(canvas, (x, y + tile_h - 1),
                 (x + cell_w, y + tile_h - 1), GRID, 1)
        cv2.line(canvas, (x + cell_w - 1, y),
                 (x + cell_w - 1, y + tile_h), GRID, 1)
    # 底部状态条
    sy = height - status_h
    cv2.rectangle(canvas, (0, sy), (width, height), (38, 38, 38), -1)
    cv2.putText(canvas, clip_text(status_text, width - 10, 0.42),
                (6, sy + 18), FONT, 0.42, WHITE, 1, cv2.LINE_AA)
    return canvas


# ---------- 终端摘要 / JSONL ----------

def pose_reason(res):
    return str((res.pose.detail or {}).get("why", ""))


def terminal_summary(res):
    ctx = res.ctx
    ring_counts = [len(row.get("rings") or ()) for row in ctx.profiles]
    targets = res.ctx.targets_full
    tgt = " ".join("%sr=%.0fn=%d" % (fmt_pt(t.center), t.radius_px,
                                     t.ring_count) for t in targets) or "-"
    pose = res.pose
    if pose.ok:
        pose_txt = "pose=OK x=%.2f y=%.2f yaw=%.2f" % (
            pose.x_mm, pose.y_mm, pose.yaw_deg)
    else:
        why = pose_reason(res)
        pose_txt = "pose=%s why=%s" % (
            STATUS_NAMES.get(pose.status, pose.status), why or "-")
    return ("frame %5d | arcs=%d peaks=%d centers=%d rings=%s targets=%d [%s] | %s"
            % (res.idx, len(ctx.arcs), len(ctx.peaks), len(ctx.centers),
               ring_counts, len(targets), tgt, pose_txt))


def frame_record(res):
    ctx = res.ctx
    pose = res.pose
    detail = pose.detail or {}
    fh, fw = res.frame.shape[:2]
    return {
        "frame": int(res.idx),
        "frame_size": [int(fw), int(fh)],
        "roi": [int(v) for v in res.roi],
        "arcs": int(len(ctx.arcs)),
        "vote_peak": round(float(ctx.vote_peak or 0.0), 4),
        "peaks": [[int(p[0]), int(p[1]), round(float(p[2]), 4)]
                  for p in ctx.peaks],
        "centers": [{
            "seed": [round(float(item["seed"][0]), 2),
                     round(float(item["seed"][1]), 2)],
            "center": [round(float(item["center"][0]), 2),
                       round(float(item["center"][1]), 2)],
        } for item in ctx.centers],
        "profiles": [{
            "center": [round(float(row["center"][0]), 2),
                       round(float(row["center"][1]), 2)],
            "rings": [[round(float(r), 2), round(float(d), 4)]
                      for r, d in (row.get("rings") or ())],
        } for row in ctx.profiles],
        "targets": [{
            "center": [round(float(t.center[0]), 2),
                       round(float(t.center[1]), 2)],
            "radius_px": round(float(t.radius_px), 2),
            "ring_count": int(t.ring_count),
        } for t in ctx.targets_full],
        "pose": {
            "status": int(pose.status),
            "ok": bool(pose.ok),
            "x_mm": round(float(pose.x_mm), 3),
            "y_mm": round(float(pose.y_mm), 3),
            "yaw_deg": round(float(pose.yaw_deg), 3),
            "grade": int(pose.grade),
            "mm_per_px": round(float(pose.mm_per_px), 5),
            "origin_px": None if not pose.ok else [
                round(float(pose.origin_px[0]), 2),
                round(float(pose.origin_px[1]), 2)],
            "body_px": None if pose.body_px is None else [
                round(float(pose.body_px[0]), 2),
                round(float(pose.body_px[1]), 2)],
            "why": detail.get("why", ""),
            "detail": detail,
            "judged": [{
                "center": [round(float(t.center[0]), 2),
                           round(float(t.center[1]), 2)],
                "radius_px": round(float(t.radius_px), 2),
                "ring_count": int(t.ring_count),
                "kept": bool(kept),
                "why": why,
            } for t, kept, why in pose.judged],
            "request": {"l_mm": int(res.l_mm), "h_mm": int(res.h_mm),
                        "cam_h_mm": round(float(res.cam_h_mm), 2)},
        },
    }


# ---------- 视频读取与主循环 ----------

class VideoReader:
    def __init__(self, path):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise SystemExit("打不开视频：%s" % path)
        self.pos = 0

    def read_at(self, idx):
        if idx < self.pos:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            self.pos = int(idx)
        while self.pos < idx:
            if not self.cap.grab():
                return None, None
            self.pos += 1
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return None, None
        self.pos += 1
        return idx, frame

    def release(self):
        self.cap.release()


def save_canvas(canvas, directory, idx):
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, "frame_%06d.png" % idx)
    if not cv2.imwrite(path, canvas):
        print("[警告] 写图片失败：%s" % path, file=sys.stderr)
        return None
    return path


def print_startup(args, cfg, total, fps):
    t = cfg.target
    c = cfg.circle
    print("任务 3 逐帧分步诊断")
    print("  配置: %s" % CONFIG_PATH)
    print("  视频: %s（总帧数 %s，%s fps）" % (
        args.video, total if total > 0 else "?", "%.2f" % fps if fps else "?"))
    print("  帧范围: start=%d end=%s step=%d" % (
        args.start, "end" if args.end < 0 else args.end, args.step))
    print("  target: roi=%r search_radius=%r min_rings=%s" % (
        t.get("roi"), t.get("search_radius"), t.get("min_rings")))
    print("  target 阈值: min_dark=%s min_drop=%s vote_blur=%s peak_rel=%s" % (
        t.get("min_dark"), t.get("min_drop"), t.get("vote_blur"),
        t.get("peak_rel")))
    print("  circle: focal_px=%s r_mm=%s spacing_mm=%s diff=(%s, %s, %s)" % (
        c.focal_px, c.r_mm, c.spacing_mm, c.diff_x, c.diff_y, c.diff_z))
    print("  任务3请求: l=%d h=%d -> cam_h=%.2f" % (
        args.l, args.height, float(args.height) + c.diff[2]))
    if args.out:
        print("  导出目录: %s" % args.out)
    if args.jsonl:
        print("  逐帧 JSONL: %s" % args.jsonl)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="读取视频，对每一帧执行任务 3 算法并分步展示中间结果"
                    "（检测/解算参数读取 config/default.yaml）")
    ap.add_argument("video", help="视频文件路径")
    ap.add_argument("--start", type=int, default=0, help="起始帧号（从 0 起）")
    ap.add_argument("--end", type=int, default=-1, help="结束帧号（含，缺省到末尾）")
    ap.add_argument("--step", type=int, default=1, help="每隔多少帧处理一帧")
    ap.add_argument("--delay", type=int, default=20,
                    help="播放时每帧等待毫秒（缺省 20；暂停后可用 a/d 步进）")
    ap.add_argument("--l", type=int, default=0, help="任务 3 请求载荷 l（mm，缺省 0）")
    ap.add_argument("--height", type=int, default=0,
                    help="任务 3 请求载荷 h（mm，缺省 0；cam_h=h+circle.diff_z）")
    ap.add_argument("--out", help="把处理到的每帧分步面板保存到该目录")
    ap.add_argument("--jsonl", help="把每帧关键中间量写入 JSONL 文件")
    ap.add_argument("--no-window", action="store_true",
                    help="不打开窗口，仅打印摘要并按 --out 导出")
    ap.add_argument("--pause", action="store_true", help="窗口启动后先暂停")
    ap.add_argument("--cell-width", type=int, default=400,
                    help="每个步骤面板宽度（像素，缺省 400）")
    args = ap.parse_args(argv)

    if args.step < 1:
        raise SystemExit("--step 必须 >= 1")
    if args.start < 0:
        raise SystemExit("--start 必须 >= 0")
    if args.end >= 0 and args.end < args.start:
        raise SystemExit("--end 不能小于 --start")

    try:
        cfg = Config.load(CONFIG_PATH)
    except Exception as exc:
        raise SystemExit("配置加载失败（%s）：%s" % (CONFIG_PATH, exc))
    target_cfg = cfg.target
    search_radius = target_cfg.get("search_radius")
    try:
        pipeline = build_pipeline(target_cfg, search_radius=search_radius)
    except Exception as exc:
        raise SystemExit("构建同心圆流水线失败：%s" % exc)
    steps = pipeline.steps

    reader = VideoReader(args.video)
    total = int(reader.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(reader.cap.get(cv2.CAP_PROP_FPS) or 0.0)
    print_startup(args, cfg, total, fps)

    jsonl_fp = None
    if args.jsonl:
        parent = os.path.dirname(os.path.abspath(args.jsonl))
        if parent:
            os.makedirs(parent, exist_ok=True)
        try:
            jsonl_fp = open(args.jsonl, "w", encoding="utf-8")
        except OSError as exc:
            reader.release()
            raise SystemExit("打不开 JSONL 文件 %s：%s" % (args.jsonl, exc))

    cell_w = max(240, int(args.cell_width))
    img_h = int(round(cell_w * 0.65))
    use_window = not args.no_window
    if use_window:
        try:
            cv2.namedWindow(WINDOW_NAME,
                            cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            full_w = cell_w * 4
            full_h = 4 * (24 + img_h + 36) + 26
            fit = min(1.0, 1500.0 / full_w, 980.0 / full_h)
            cv2.resizeWindow(WINDOW_NAME, max(320, int(full_w * fit)),
                             max(240, int(full_h * fit)))
        except cv2.error as exc:
            reader.release()
            if jsonl_fp:
                jsonl_fp.close()
            raise SystemExit("无法创建 OpenCV 窗口（%s）；可加 --no-window --out DIR"
                             % exc)

    paused = bool(args.pause) and use_window
    pending = args.start
    current_idx = None
    current_canvas = None
    current_res = None
    stopped = False
    end = args.end if args.end >= 0 else -1
    delay = max(1, int(args.delay))

    try:
        while not stopped:
            key = None
            if pending is not None:
                if end >= 0 and pending > end:
                    break
                idx, frame = reader.read_at(pending)
                if frame is None:
                    if current_idx is None:
                        raise SystemExit("起始帧 %d 读不到（视频可能没有这么多帧）"
                                         % pending)
                    break
                res = run_task3_frame(idx, frame, cfg, steps,
                                      args.l, args.height)
                panels = build_panels(res, cfg, cell_w, img_h)
                summary = terminal_summary(res)
                status = ("frame %d | %s | SPACE pause  A/D step  S save  Q quit"
                          % (idx, summary.split(" | ", 1)[-1]))
                canvas = compose_canvas(panels, status, cols=4,
                                        cell_w=cell_w, img_h=img_h)
                current_idx = idx
                current_canvas = canvas
                current_res = res
                print(summary, flush=True)
                if jsonl_fp is not None:
                    jsonl_fp.write(json.dumps(frame_record(res),
                                              ensure_ascii=False) + "\n")
                    jsonl_fp.flush()
                if args.out:
                    save_canvas(canvas, args.out, idx)
                next_idx = idx + args.step
                if end >= 0 and next_idx > end:
                    has_next = False
                else:
                    has_next = True
                if use_window:
                    cv2.imshow(WINDOW_NAME, canvas)
                    key = cv2.waitKey(delay) & 0xFF
                    pending = None if paused else (next_idx if has_next else None)
                else:
                    pending = next_idx if has_next else None
            else:
                if not use_window:
                    break
                key = cv2.waitKey(30) & 0xFF

            if key in (27, ord("q"), ord("Q")):
                stopped = True
                break
            if key == ord(" "):
                paused = not paused
                if not paused and current_idx is not None:
                    nxt = current_idx + args.step
                    pending = nxt if (end < 0 or nxt <= end) else None
            elif key in (ord("d"), ord("D"), ord("n"), ord("N")):
                paused = True
                if current_idx is not None:
                    nxt = current_idx + args.step
                    if end < 0 or nxt <= end:
                        pending = nxt
            elif key in (ord("a"), ord("A"), ord("p"), ord("P")):
                paused = True
                if current_idx is not None:
                    prv = max(args.start, current_idx - args.step)
                    if prv < current_idx:
                        pending = prv
            elif key in (ord("s"), ord("S")) and current_canvas is not None:
                directory = args.out or os.getcwd()
                saved = save_canvas(current_canvas, directory, current_idx)
                if saved:
                    print("[保存] %s" % saved, flush=True)
        if current_res is None:
            raise SystemExit("没有处理任何帧（检查 --start / --end / --step）")
    except KeyboardInterrupt:
        print("\n[中断] 已退出。", flush=True)
    finally:
        reader.release()
        if jsonl_fp is not None:
            jsonl_fp.close()
        if use_window:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
