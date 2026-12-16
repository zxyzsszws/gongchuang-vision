"""运行时调试叠加图：把识别结果画回相机画面，边跑边调参。

## 为什么要单独一层

调参最费时间的不是改 yaml，而是「改完不知道画面里到底发生了什么」：主圆有
没有被检出、圈数够不够、色块面积够不够、三个区域此刻各认出了什么颜色。这些量都只在检测
内部短暂存在，日志里看不到，于是只能靠猜。这一层把它们直接画回画面上。

## 它不改任何行为

- 只在 ``debug_view.enabled`` 打开时装配，默认关闭：Jetson 常常没有显示器，
  开着只会多付一份代价（这里虽然做了降级，但没必要每次都试）。
- 检出直接复用 ``VisionPerceive`` 的缓存，同一帧只算一次；叠加图不会让主流程
  多算一遍。
- 画在**帧的副本**上。绝不能直接画 ``perceive._frame``：那是检测的输入，画上去
  的绿圈下一帧会被当成真的同心圆检出，参数就永远调不对了。
- 滑条改的是 ``cfg`` 里 ``target`` / ``color`` 那两个 dict，而 ``VisionPerceive``
  持有的是同一份引用，所以拖完立刻生效，不用重启、也不落盘。

## 只画当前在调的那一条任务

``--debug-task turntable`` 时画面上不该出现任务 3 的同心圆：那既不是这一轮在判的
东西，又每帧白花约 0.1 秒（虚线环那一路）。所以 ``DebugView(focus_task=...)``
只画那一条任务相关的内容，感知层也只算那一份——``preview(with_targets=False)``
连同心圆检出都不跑。

## 字为什么是英文

OpenCV 的 Hershey 字体只有 ASCII 字形，``putText`` 画中文会变成一串问号；用
PIL 配中文字体又要在 Jetson 上依赖系统字体，现场容易因为缺字体变成方框。所以
叠加图上只用短英文标签（``MAIN`` / ``R1`` / ``r=`` / ``n=``），中文说明写在
README。

## 字为什么不能写死

字号原先固定 0.42，在 640×480 的合成画面上刚好，拿到 1600×1300 的相机画面上就
小到看不清。现在按「屏幕上的字高」算：``debug_view.font_px`` 是最终显示出来的
字高（像素），与画面分辨率、``debug_view.scale`` 都无关；面板那一行太宽时再自动
缩小，保证不超出画面。

## sim 模式也能看

sim 没有相机帧，这里按 ``SimScene`` 的当前状态合成一张底图（灰底 + 网格），
于是没有硬件也能验证叠加图本身画得对不对。
"""
import math
import os
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from ..algorithms.color_detect import region_specs
from ..algorithms.ring_detect import pick_main
from ..core.protocol import TASK_ALIGN, TASK_SCAN, TASK_TURNTABLE

# ---------- 叠加图配色（BGR） ----------
WHITE = (245, 245, 245)
DIM = (80, 80, 80)
GREEN = (60, 220, 60)
CYAN = (230, 200, 60)
YELLOW = (60, 220, 255)
RED = (60, 60, 240)
MAGENTA = (230, 60, 230)

# 画图与面板的基准字号（乘以 font_scale 才是最终字号）
BASE_FONT = 0.42
# 字号下限。面板那一行在窄画面上放不下时宁可再小一点，也不能被挤出画面——
# 被截掉一半的参数比小字更难读
MIN_FONT_SCALE = 0.12

# 色号与 hsv_table 的语义一致：1 红、2 黄、3 蓝、4 绿、5 黑、6 浅蓝
BLOB_COLORS = {
    1: (60, 60, 240),
    2: (60, 200, 250),
    3: (250, 120, 60),
    4: (60, 220, 60),
    5: (200, 200, 200),
    6: (230, 200, 60),
}


@dataclass
class PreviewData:
    """画一帧叠加图需要的全部东西。

    把「取数」与「画图」分开，画图部分才能在没有相机、没有窗口的环境里单测。
    """

    canvas: object                       # BGR ndarray（底图，画之前会复制）
    targets: list = field(default_factory=list)
    main: object = None                  # 被选中的主圆 TargetObs
    blobs_px: tuple = ()                 # color_detect 的原始输出
    regions: tuple = ()                  # 任务 2 的三个区域 RegionSpec
    readings: tuple = ()                 # 三个区域此刻的读数 RegionReading
    mm_per_px: float | None = None
    focal_px: float | None = None
    frame_size: tuple = (0, 0)
    qr_text: str | None = None
    hud: list = field(default_factory=list)
    # 最近一次三圆位姿的完整过程（--trace 打开时才有），只用来画，不改任何判定
    pose: object = None
    # 只画这一条任务相关的内容（任务码）；None = 三条都画
    focus: int | None = None
    # 画面来自哪一路相机：main = 主摄，qr = 扫码相机（调任务 1 时用）
    source: str = "main"
    # 这一帧上检出的二维码 [(文本, 角点 (N,2))]，只用来画框
    qr_boxes: tuple = ()
    # 每个区域相对上一张叠加图帧的位移 {区域号: (dx, dy)}；量不出来时是 None
    region_shift: dict = field(default_factory=dict)
    # 每个区域已经静止了多久（秒）{区域号: 秒}；量不出来时是 None
    region_still_s: dict = field(default_factory=dict)
    # 相机没给画面时的原因（如 "no frame from camera"）；有画面时为 None
    note: str | None = None


# ---------- 画图（纯函数，可在无显示环境单测） ----------


def _text(img, text, org, color=WHITE, scale=0.42, thick=1, avoid=None):
    """带黑边的文字：浅色背景上也看得清。

    - 放不下时自动往左挪，不出画面；
    - 给了 ``avoid``（一个 (x1, y1, x2, y2) 矩形）就避开它：主圆标签本来画在圆的
      上方，画面偏左上时正好压在参数面板底下，两行字互相盖住谁也看不清。
    """
    w, h = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0]
    x, y = int(org[0]), int(org[1])
    x = max(2, min(x, img.shape[1] - w - 4))
    y = max(12, min(y, img.shape[0] - 4))
    if avoid is not None:
        ax1, ay1, ax2, ay2 = avoid
        # 文字的包围盒：y 是基线，字形主要落在基线以上 h 像素
        if x < ax2 and x + w > ax1 and y - h < ay2 and y > ay1:
            below = ay2 + h + 6
            if below < img.shape[0] - 4:
                y = below
            else:
                x = min(img.shape[1] - w - 4, ax2 + 8)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
                color, thick, cv2.LINE_AA)


def _panel(img, x, y, w, h, alpha=0.55):
    """半透明黑底，压住画面细节让字看得清。"""
    x2 = min(x + w, img.shape[1])
    y2 = min(y + h, img.shape[0])
    if x2 <= x or y2 <= y:
        return
    roi = img[y:y2, x:x2]
    box = np.zeros_like(roi)
    cv2.addWeighted(box, alpha, roi, 1.0 - alpha, 0.0, roi)


def hud_rect(img, lines, scale=0.42):
    """参数面板占据的矩形 ``(x1, y1, x2, y2)``；没有文字时返回 None。"""
    if not lines:
        return None
    sizes = [cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0]
             for s in lines]
    line_h = max(12, int(round(max(h for _w, h in sizes) * 1.7)))
    width = min(max(w for w, _h in sizes) + 16, img.shape[1] - 4)
    return 2, 2, 2 + width, 2 + line_h * len(lines) + 8


def draw_hud(img, lines, scale=0.42):
    """左上角参数面板。"""
    if not lines:
        return img
    rect = hud_rect(img, lines, scale)
    x1, y1, x2, y2 = rect
    _panel(img, x1, y1, x2 - x1, y2 - y1)
    line_h = max(12, int(round(
        max(cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][1]
            for s in lines) * 1.7)))
    for i, text in enumerate(lines):
        _text(img, text, (8, 6 + line_h * (i + 1) - 4), WHITE, scale)
    return img


def _same_target(a, b):
    """两个 TargetObs 是否是同一个检出。

    先比对象身份（``pick_main`` 返回的就是列表里的那个），再退回按圆心与半径比：
    ``data_from_*`` 可能会重新构造一份等值对象，身份不同但画出来完全重合。
    """
    if a is b:
        return True
    try:
        return (abs(a.center[0] - b.center[0]) < 0.5
                and abs(a.center[1] - b.center[1]) < 0.5
                and abs(a.radius_px - b.radius_px) < 0.5)
    except (AttributeError, TypeError, IndexError):
        return False


def region_motion_text(shift, still):
    """区域旁边那一行：``move 3.6px  still 1.25s``。

    ``shift`` 是 ``(dx, dy)`` 或 None，``still`` 是秒或 None。量不出来时写 ``-``：
    「没动」与「量不出来」在调参时是两回事，拿 0 充数会让人以为转盘停了。
    """
    move = "-" if shift is None else "%.1fpx" % math.hypot(shift[0], shift[1])
    rest = "-" if still is None else "%.2fs" % still
    return "move %s  still %s" % (move, rest)


def draw(img, data: PreviewData, avoid=None, font_scale=1.0):
    """把识别结果画到 ``img`` 上（原地修改并返回）。调用方必须传副本。

    ``avoid`` 是参数面板的矩形：面板在最后画，压在最上层，主圆标签若落在它底下
    就被盖住了。把它传进来，标签会自己让开。

    ``font_scale`` 是字号倍数：标签的基准字号（0.40~0.46）乘以它。
    """
    h, w = img.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    fs = float(font_scale)

    # 光轴（画面中心）：像素偏移都相对它算
    cv2.drawMarker(img, (int(round(cx)), int(round(cy))), WHITE,
                   cv2.MARKER_CROSS, 16, 1, cv2.LINE_AA)

    # 所有同心圆靶：细青圈 + 半径与圈数。
    # 被选成主圆的那个跳过：下面会用粗绿圈再画一次，画两遍会让两个标签叠在一起。
    m = data.main
    for i, t in enumerate(data.targets, 1):
        if m is not None and _same_target(t, m):
            continue
        c = (int(round(t.center[0])), int(round(t.center[1])))
        cv2.circle(img, c, max(1, int(round(t.radius_px))), CYAN, 1, cv2.LINE_AA)
        _text(img, "T%d r=%.0f n=%d" % (i, t.radius_px, t.ring_count),
              (c[0] + 5, c[1] - 5), CYAN, 0.40 * fs)

    # 主圆：粗绿圈 + 十字 + 从光轴指向它的箭头
    if m is not None:
        c = (int(round(m.center[0])), int(round(m.center[1])))
        r = max(1, int(round(m.radius_px)))
        cv2.circle(img, c, r, GREEN, 2, cv2.LINE_AA)
        cv2.drawMarker(img, c, GREEN, cv2.MARKER_CROSS, 20, 2, cv2.LINE_AA)
        cv2.arrowedLine(img, (int(round(cx)), int(round(cy))), c, GREEN, 1,
                        cv2.LINE_AA, tipLength=0.12)
        # 与 _do_align 完全相同的符号约定：图像 y 朝下，电机系 y 朝外
        dx, dy = m.center[0] - cx, -(m.center[1] - cy)
        label = "MAIN r=%.1fpx n=%d off=(%+.0f,%+.0f)px" % (
            m.radius_px, m.ring_count, dx, dy)
        if data.mm_per_px:
            label += " (%+.0f,%+.0f)mm" % (dx * data.mm_per_px,
                                           dy * data.mm_per_px)
        # 放在圆的上方：下方常是任务 2 的区域与色块，标签叠在一起就都看不清了
        _text(img, label, (c[0] - r, c[1] - r - 8), GREEN, BASE_FONT * fs,
              avoid=avoid)

    # 任务 2 的三个区域：圆 + 区域号 + 此刻认出的颜色与占比
    by_index = {r.index: r for r in data.readings}
    for region in data.regions:
        c = (int(round(region.center[0])), int(round(region.center[1])))
        r = max(1, int(round(region.radius)))
        reading = by_index.get(region.index)
        ok = reading is not None and reading.color > 0
        col = BLOB_COLORS.get(reading.color, WHITE) if ok else DIM
        cv2.circle(img, c, r, col, 2, cv2.LINE_AA)
        label = "R%d" % region.index
        if ok:
            label += " c%d %.2f" % (reading.color, reading.fraction)
        else:
            label += " -"
        _text(img, label, (c[0] - r, c[1] - r - 6), col, BASE_FONT * fs,
              avoid=avoid)
        # 区域旁边写「这一帧相对上一帧动了多少 px」与「已经停了多久」。
        # 这两个数只给现场看，不参与判定：量不出来就写 -，绝不拿 0 充数。
        _text(img, region_motion_text((data.region_shift or {}).get(region.index),
                                      (data.region_still_s or {}).get(region.index)),
              (c[0] - r, c[1] + r + 16), col, BASE_FONT * fs, avoid=avoid)

    # 色块：按色号上色，圈上只标色号
    for b in data.blobs_px:
        c = (int(round(b.center[0])), int(round(b.center[1])))
        col = BLOB_COLORS.get(int(b.color), MAGENTA)
        rr = max(1, int(round(math.sqrt(max(float(b.area), 0.0) / math.pi))))
        cv2.circle(img, c, rr, col, 1, cv2.LINE_AA)
        label = "c%d" % int(b.color)
        lw = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                             0.40 * fs, 1)[0][0]
        _text(img, label, (c[0] - lw // 2, c[1] + rr + 14), col, 0.40 * fs,
              avoid=avoid)

    # 二维码：按检出的角点连成框。码是歪的，框也跟着歪——外接矩形会把旁边的
    # 东西一起框进来，看着像「检测器把范围认大了」。
    for i, box in enumerate(data.qr_boxes, 1):
        try:
            text, pts = box
            poly = np.round(np.asarray(pts, dtype=float)).astype(np.int32)
        except (TypeError, ValueError):
            continue
        if poly.shape[0] < 3:
            continue
        cv2.polylines(img, [poly.reshape(-1, 1, 2)], True, YELLOW, 2, cv2.LINE_AA)
        x1 = int(poly[:, 0].min())
        y1 = int(poly[:, 1].min())
        label = "QR%d" % i
        # 只画 ASCII：Hershey 字体没有中文字形，非 ASCII 的文本会变成一串问号
        if isinstance(text, str) and text and text.isascii():
            label += " " + text
        elif isinstance(text, str) and not text:
            label += " (not decoded)"
        _text(img, label, (x1, y1 - 6), YELLOW, BASE_FONT * fs, avoid=avoid)

    if data.pose is not None:
        draw_pose_trace(img, data.pose, avoid=avoid, font_scale=fs)

    return img


def draw_pose_trace(img, pose, avoid=None, font_scale=1.0):
    """把三圆位姿的**过程**画上去：留下的圆、舍去的圆、circle sys 的 O/X/Y、body 原点。

    只在 ``--trace`` 打开时调用。它画的是 ``circle_pose`` 已经判完的东西，
    不重新判定一遍——所以窗口里看到的绿圈红圈就是主流程判的那一份。

    标签只用 ASCII：OpenCV 的 Hershey 字体画不了中文。
    """
    if pose is None:
        return img
    fs = float(font_scale)

    # 每个检出圆的取舍：留下画绿，舍去画红并写上原因
    for t, kept, why in getattr(pose, "judged", ()):
        c = (int(round(t.center[0])), int(round(t.center[1])))
        r = max(1, int(round(t.radius_px)))
        if kept:
            cv2.circle(img, c, r, GREEN, 2, cv2.LINE_AA)
            _text(img, "KEEP r=%.1f" % t.radius_px, (c[0] + 5, c[1] - r - 6),
                  GREEN, 0.40 * fs, avoid=avoid)
        else:
            cv2.circle(img, c, r, RED, 1, cv2.LINE_AA)
            _text(img, "DROP r=%.1f" % t.radius_px, (c[0] + 5, c[1] - r - 6),
                  RED, 0.40 * fs, avoid=avoid)

    if not getattr(pose, "ok", False):
        return img

    # circle sys：原点 O 是中间圆，X / Y 是它的两个轴
    ox, oy = pose.origin_px
    o = (int(round(ox)), int(round(oy)))
    th = math.radians(pose.yaw_deg)
    # 与 circle_pose 同一套约定：X_c = (-cos, sin)，Y_c = (sin, cos)
    axes = (("X", (-math.cos(th), math.sin(th)), MAGENTA),
            ("Y", (math.sin(th), math.cos(th)), MAGENTA))
    for name, (ux, uy), col in axes:
        tip = (int(round(ox + ux * 70.0)), int(round(oy + uy * 70.0)))
        cv2.arrowedLine(img, o, tip, col, 2, cv2.LINE_AA, tipLength=0.18)
        _text(img, name, (tip[0] + 4, tip[1] + 4), col, 0.46 * fs)
    cv2.drawMarker(img, o, MAGENTA, cv2.MARKER_TILTED_CROSS, 14, 2,
                   cv2.LINE_AA)
    _text(img, "O", (o[0] + 6, o[1] + 16), MAGENTA, 0.46 * fs)

    # 解出的 body 原点
    bp = getattr(pose, "body_px", None)
    if bp is not None:
        b = (int(round(bp[0])), int(round(bp[1])))
        cv2.drawMarker(img, b, YELLOW, cv2.MARKER_CROSS, 18, 2, cv2.LINE_AA)
        _text(img, "BODY (%.0f,%.0f)mm yaw=%+.1f" % (pose.x_mm, pose.y_mm,
                                                    pose.yaw_deg),
              (b[0] + 8, b[1] - 8), YELLOW, BASE_FONT * fs, avoid=avoid)
    return img


def hud_lines(cfg, data: PreviewData, fsm=None, fps=0.0):
    """左上角面板的文字：全部是 ASCII，避免 OpenCV 画中文变成问号。"""
    w, h = data.frame_size
    lines = []

    counts = getattr(fsm, "counts", None)
    if counts:
        body = "/".join("%s:%s" % (k, v) for k, v in sorted(counts.items()))
        lines.append("fsm=%s task1/2/3=%s bad=%s resend=%s" % (
            getattr(fsm, "state", "-"), body,
            getattr(fsm, "bad_requests", 0), getattr(fsm, "resends", 0)))
    else:
        lines.append("fsm=%s" % getattr(fsm, "state", "-"))

    lines.append("%dx%d  fps=%.1f" % (w, h, fps))

    focal = "-" if data.focal_px is None else "%.1f" % data.focal_px
    if data.mm_per_px:
        lines.append("mm/px=%.3f  focal_px=%s" % (data.mm_per_px, focal))
    else:
        lines.append("mm/px=- (no calib)  focal_px=%s" % focal)

    if data.focus is not None:
        lines.append("focus=task%d (only this task is drawn)" % data.focus)

    if data.source == "qr":
        lines.append("source=qr camera (camera.qr_index)")
    elif data.focus == TASK_SCAN:
        lines.append("source=main (no qr camera frame)")

    if data.focus == TASK_SCAN:
        # 调扫码时最要紧的一句话：这一帧上到底看没看到码
        lines.append("qr boxes=%d in this frame" % len(data.qr_boxes))

    if data.focus not in (None, TASK_ALIGN):
        # 只调任务 1/2 时不画同心圆：既不是这一轮在判的东西，又每帧白花约 0.1 秒
        lines.append("targets off")
    else:
        m = data.main
        if m is not None:
            cx, cy = w / 2.0, h / 2.0
            dx, dy = m.center[0] - cx, -(m.center[1] - cy)
            text = "MAIN r=%.1fpx n=%d off=(%+.1f,%+.1f)px" % (
                m.radius_px, m.ring_count, dx, dy)
            if data.mm_per_px:
                text += " (%+.0f,%+.0f)mm" % (dx * data.mm_per_px,
                                              dy * data.mm_per_px)
            lines.append(text)
        else:
            lines.append("MAIN none  targets=%d" % len(data.targets))

    if data.readings:
        parts = ["R%d:c%d/%.2f" % (r.index, r.color, r.fraction)
                 for r in data.readings]
        lines.append("regions " + " ".join(parts))
    else:
        lines.append("regions none")

    if data.qr_text:
        lines.append("qr=%s" % data.qr_text)

    t = cfg.get("target") or {}
    sr = t.get("search_radius") or ["-", "-"]
    lines.append("target r=[%s,%s] n>=%s dark=%s drop=%s thr_c=%s" % (
        sr[0], sr[1], t.get("min_rings", "-"), t.get("min_dark", "-"),
        t.get("min_drop", "-"), t.get("threshold_c", "-")))

    c = cfg.get("color") or {}
    lines.append("color min_area=%s   [q]uit [p]ause [s]napshot" % (
        c.get("min_area", "-")))
    return lines


# ---------- 从感知层取数 ----------


def _turntable_regions(cfg):
    """任务 2 的三个区域（像素域）。配置没写就返回空，画的时候自然不画。"""
    try:
        return region_specs((cfg.get("turntable") or {}).get("regions"))
    except (ValueError, TypeError, IndexError):
        return ()


def _blank_canvas(size):
    """sim 用的合成底图：灰底 + 50px 网格，便于估像素距离。"""
    w, h = int(size[0]), int(size[1])
    canvas = np.full((h, w, 3), 38, np.uint8)
    for x in range(0, w, 50):
        cv2.line(canvas, (x, 0), (x, h), DIM, 1)
    for y in range(0, h, 50):
        cv2.line(canvas, (0, y), (w, y), DIM, 1)
    return canvas


def _wants(focus, task):
    """``focus`` 为 None 时三条任务都画；否则只画这一条。"""
    return focus is None or focus == task


def _preview_call(perceive, with_targets, with_blobs, source="main"):
    """调 ``VisionPerceive.preview``；老签名（少这几个参数）也能用。"""
    fn = perceive.preview
    try:
        return fn(with_targets=with_targets, with_blobs=with_blobs,
                  source=source)
    except TypeError:
        try:
            return fn(with_targets=with_targets, with_blobs=with_blobs)
        except TypeError:
            return fn()


def data_from_perceive(perceive, cfg, fsm=None, fps=0.0, show_pose=False,
                       focus=None):
    """live/replay：从 ``VisionPerceive`` 取一帧与它的检出结果。

    ``focus`` 是任务码：只画那一条任务相关的东西。任务 1/2 时连同心圆检出都不跑
    （``preview(with_targets=False)``）；只调一条任务时也不画整幅画面的色块圈——
    它们不是任何一条任务的判据，画上去只会盖住要看的东西。

    **任务 1 看的是扫码相机**：``focus == TASK_SCAN`` 时读 ``camera.qr_index``
    那路画面（没配独立扫码相机时回落到主摄），主摄那张图对扫码毫无意义。
    """
    want_targets = _wants(focus, TASK_ALIGN)
    want_regions = _wants(focus, TASK_TURNTABLE)
    want_blobs = focus is None
    # 任务 1 要看扫码相机；没配独立扫码相机时它本来就回落到主摄，面板上如实写
    has_qr_cam = bool(getattr(perceive, "has_qr_camera", False))
    source = "qr" if (focus == TASK_SCAN and has_qr_cam) else "main"
    got = _preview_call(perceive, want_targets, want_blobs, source)
    if got is None:
        return None
    if source == "qr" and bool(getattr(perceive, "qr_from_main", False)):
        # 扫码相机这一帧没读到，MultiCamera 回落到主摄：面板上不能写 qr
        source = "main"
    canvas, targets, blobs_px = got
    h, w = canvas.shape[:2]
    size = (w, h)
    cx, cy = w / 2.0, h / 2.0
    k = getattr(perceive, "mm_per_px", None)
    min_rings = int((cfg.get("target") or {}).get("min_rings", 2))
    targets = list(targets) if want_targets else []
    main = pick_main(targets, (cx, cy), min_rings=min_rings) if targets else None

    data = PreviewData(canvas=canvas, targets=targets, main=main,
                       blobs_px=tuple(blobs_px) if want_blobs else (),
                       regions=tuple(getattr(perceive, "regions", ()) or ())
                       if want_regions else (),
                       readings=tuple(getattr(perceive, "last_readings",
                                               ()) or ()) if want_regions
                       else (),
                       mm_per_px=k, focal_px=getattr(perceive, "focal_px", None),
                       frame_size=size,
                       qr_text=getattr(perceive, "last_qr_text", None),
                       pose=getattr(fsm, "last_pose", None)
                       if show_pose and want_targets else None,
                       focus=focus, source=source,
                       qr_boxes=tuple(getattr(perceive, "qr_boxes", ()) or ())
                       if focus == TASK_SCAN else (),
                       region_shift=dict(getattr(perceive, "overlay_shift", {})
                                         or {}) if want_regions else {},
                       region_still_s=dict(
                           getattr(perceive, "overlay_still_s", {}) or {})
                       if want_regions else {})
    data.hud = hud_lines(cfg, data, fsm, fps)
    return data


def _scene_call(scene, name, *args):
    """调 SimScene 的 ring/turntable，优先要「无抖动」的那份观测。

    调试叠加图只是为了看画面，不该消耗合成场景的随机序列——否则开着窗口跑出来
    的 d 与关着窗口跑出来的 d 会不一样，sim 的「完全可复现」就没了。
    """
    fn = getattr(scene, name)
    try:
        return fn(*args, preview=True)
    except TypeError:
        return fn(*args)


def data_from_scene(scene, cfg, fsm=None, fps=0.0, show_pose=False,
                    focus=None):
    """sim：没有相机帧，按 ``SimScene`` 当前状态合成一张底图。

    ``focus`` 是任务码：只画那一条任务相关的东西，与 ``data_from_perceive`` 同口径。
    """
    size = (640, 480)
    try:
        got = scene.frame_size()
        if got:
            size = (int(got[0]), int(got[1]))
    except (AttributeError, TypeError):
        pass

    want_targets = _wants(focus, TASK_ALIGN)
    want_regions = _wants(focus, TASK_TURNTABLE)
    obs = _scene_call(scene, "targets") if want_targets else ()
    targets = list(obs) if obs else []
    readings, _motion = _scene_call(scene, "turntable") if want_regions else ((), 0.0)
    cx, cy = size[0] / 2.0, size[1] / 2.0
    main = (min(targets, key=lambda t: math.hypot(t.center[0] - cx,
                                                  t.center[1] - cy))
            if targets else None)

    data = PreviewData(canvas=_blank_canvas(size), targets=targets, main=main,
                       blobs_px=tuple(getattr(scene, "blobs_px", lambda: ())())
                       if focus is None else (),
                       regions=tuple(getattr(scene, "regions", ()) or ())
                       if want_regions else (),
                       readings=tuple(readings or ()),
                       mm_per_px=getattr(scene, "mm_per_px", None),
                       focal_px=getattr(scene, "focal_px", None),
                       frame_size=size,
                       qr_text=getattr(scene, "last_qr_text", None),
                       pose=getattr(fsm, "last_pose", None)
                       if show_pose and want_targets else None,
                       focus=focus, source="sim")
    data.hud = hud_lines(cfg, data, fsm, fps)
    return data


# ---------- 滑条 ----------


def _trackbar_specs(cfg):
    """(名字, 上限, 初值)。OpenCV 的滑条下限恒为 0，所以只给上限。"""
    t = cfg.get("target") or {}
    c = cfg.get("color") or {}
    sr = t.get("search_radius") or [10, 120]
    lo, hi = int(sr[0]), int(sr[1])
    return [
        ("r_lo", 300, max(0, min(300, lo))),
        ("r_hi", 300, max(0, min(300, hi))),
        ("rings", 8, max(0, min(8, int(t.get("min_rings", 3))))),
        ("dark_pct", 100, max(0, min(100, int(round(
            float(t.get("min_dark", 0.70)) * 100))))),
        ("drop_pct", 100, max(0, min(100, int(round(
            float(t.get("min_drop", 0.30)) * 100))))),
        ("thr_c", 60, max(0, min(60, int(t.get("threshold_c", 10))))),
        ("min_area", 5000, max(0, min(5000, int(c.get("min_area", 800))))),
    ]


def apply_params(cfg, vals):
    """把滑条读数写回 ``cfg`` 的 ``target`` / ``color``（原地修改）。

    只改**已经存在**的 dict：``VisionPerceive`` 持有的是它们的引用，换一个新
    dict 写进去对正在跑的检测没有任何影响，只会让人以为「调了却没变」。
    """
    t = cfg.get("target")
    if isinstance(t, dict):
        lo, hi = int(vals.get("r_lo", 0)), int(vals.get("r_hi", 0))
        if 0 < hi and lo < hi:
            # 上限小于下限时保持原值：拖过头不该让检出直接停摆
            t["search_radius"] = [lo, hi]
        if "rings" in vals:
            t["min_rings"] = max(1, int(vals["rings"]))
        if "dark_pct" in vals:
            t["min_dark"] = min(1.0, max(0.05, int(vals["dark_pct"]) / 100.0))
        if "drop_pct" in vals:
            t["min_drop"] = min(1.0, max(0.05, int(vals["drop_pct"]) / 100.0))
        if "thr_c" in vals:
            t["threshold_c"] = int(vals["thr_c"])

    c = cfg.get("color")
    if isinstance(c, dict) and "min_area" in vals:
        c["min_area"] = max(1, int(vals["min_area"]))
    return cfg


# ---------- 窗口 ----------


class DebugView:
    """窗口 + 按键 + 滑条。没有显示器时自动降级为「什么都不做」。

    外部契约只有两个：``due(now)`` 问「该刷了吗」，``update(...)`` 刷一帧并
    返回「主循环是否继续」（用户按 q 时返回 False）。
    """

    def __init__(self, cfg, window="vision-debug", trackbars=True,
                 interval_ms=100.0, scale=1.0, log_dir="logs",
                 trace=False, focus_task=None, font_px=18.0,
                 headless=False):
        self.cfg = cfg
        self.window = window
        self.params_window = window + "-params"
        self.trackbars = bool(trackbars)
        self.headless = bool(headless)
        self.interval = max(1.0, float(interval_ms)) / 1000.0
        self.scale = max(0.2, float(scale))
        self.log_dir = log_dir
        # --trace：把三圆位姿的取舍过程与 circle sys 画出来
        self.trace = bool(trace)
        # 只画这一条任务相关的东西（任务码）；None = 三条都画
        self.focus_task = focus_task
        # 最终显示在屏幕上的字高（像素），与画面分辨率、显示缩放都无关
        self.font_px = max(8.0, float(font_px))

        self.available = True
        self.quit_requested = False
        self.paused = False

        self._last = None
        self._prev_t = None
        self._fps = 0.0
        self._canvas = None
        self._snaps = 0
        self._tb = []
        # 每刷一帧把取到的数据交给它（网页调试流用）。None = 没有东西要看这一份
        self._sink = None
        if self.headless:
            # 只要数据、不要窗口（例如只开网页调试流）：连窗口都不建。
            # 建窗口会碰 HighGUI，无显示器的机器上会抛错，有显示器时又白开一个窗。
            self.available = False
        else:
            self._init_windows()

    # ---------- 字号 ----------

    def font_scale(self, canvas, lines=()):
        """按「屏幕上的字高」算出画在原始画面上的字号倍数。

        画面最后会按 ``self.scale`` 缩放再显示，所以这里先除掉它：不管分辨率是
        640×480 还是 1600×1300、显示缩放是 1.0 还是 0.5，字在屏幕上都是
        ``font_px`` 那么高。面板那一行太宽时再自动缩小，保证不超出画面。
        """
        unit = cv2.getTextSize("Ag", cv2.FONT_HERSHEY_SIMPLEX, 1.0, 1)[0][1]
        want = self.font_px / max(1.0, float(unit)) / self.scale
        fit = want
        if lines:
            widest = max(cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 1)[0][0]
                         for s in lines)
            if widest > 0:
                fit = (canvas.shape[1] - 24.0) / widest
        return max(MIN_FONT_SCALE, min(want, fit))

    # ---------- 窗口初始化 ----------

    def _init_windows(self):
        try:
            cv2.namedWindow(self.window, cv2.WINDOW_NORMAL)
            if self.trackbars:
                cv2.namedWindow(self.params_window, cv2.WINDOW_NORMAL)
                self._tb = _trackbar_specs(self.cfg)
                for name, hi, val in self._tb:
                    cv2.createTrackbar(name, self.params_window, val, hi,
                                       lambda _v: None)
        except cv2.error as exc:
            self.available = False
            self._tb = []
            print("[警告] 无法创建调试窗口（%s）。已关闭实时叠加图；"
                  "无显示器的机器请把 debug_view.enabled 设为 false。" % exc)

    # ---------- 刷新 ----------

    def attach_sink(self, sink):
        """登记一个「每帧数据」的接收方：``sink(data, fps, fsm, now)``。

        它拿到的 ``PreviewData`` 与窗口画的是同一份，所以网页与窗口永远一致。
        ``cv2.imshow`` 与 ``waitKey`` 在没有显示器的机器上会失败，而网页恰恰是
        给那种机器用的——所以有接收方时，即使窗口建不起来也照常取数。
        """
        self._sink = sink
        if self._sink is not None:
            self.available = True

    def due(self, now):
        """距上次刷新是否已到间隔；到了就记下这一刻。

        计时在这里推进而不是在 ``update`` 里：万一某次刷新失败（窗口被关掉、
        画面还没就绪），主循环也不会每圈都重试一遍——那种忙等会把 CPU 吃满，
        而且看不出是哪里出了问题。
        """
        if self._last is not None and now - self._last < self.interval - 1e-9:
            return False
        self._last = now
        return True

    def update(self, source, fsm=None, now=0.0):
        """刷一帧。返回 False 表示用户要求退出主循环。"""
        if not self.available and self._sink is None:
            return True

        if self.paused:
            return self._poll_keys()

        if self._prev_t is not None and now > self._prev_t:
            inst = 1.0 / (now - self._prev_t)
            self._fps = inst if self._fps == 0.0 else 0.7 * self._fps + 0.3 * inst
        self._prev_t = now

        data = (data_from_perceive(source, self.cfg, fsm, self._fps,
                                   self.trace, self.focus_task)
                if hasattr(source, "preview")
                else data_from_scene(source, self.cfg, fsm, self._fps,
                                     self.trace, self.focus_task))

        # 没有画面也要交出去一份：网页据此写明「相机没给画面」，而不是一直停在
        # 最后一张图上让人以为画面还在更新
        sink = self._sink
        if data is None:
            data = PreviewData(canvas=_blank_canvas((640, 480)),
                               note="no frame from camera")
        if sink is not None:
            sink(data, self._fps, fsm, now)
        if not self.available:
            # 没有显示器（窗口建不起来）：数据已经交给网页了，下面画不了也不用画
            return True

        if data.note is not None:
            canvas = data.canvas.copy()
            _text(canvas, data.note, (12, 40), RED, 0.7)
        else:
            canvas = data.canvas.copy()   # 必须复制：画到原帧上会污染下一次检测
            # 字号按屏幕上的字高算；面板与标签用同一个倍数，否则避让矩形会错位。
            # draw() 里的标签是按 BASE_FONT 写的，所以这里换算成「相对旧字号的倍数」，
            # 标签与面板文字最终一样高。
            fs = self.font_scale(canvas, data.hud)
            # 先算出面板占哪块，再画标记：面板最后画、压在最上层，标签要避开它
            avoid = hud_rect(canvas, data.hud, fs)
            draw(canvas, data, avoid=avoid, font_scale=fs / BASE_FONT)
            draw_hud(canvas, data.hud, fs)

        if self.scale != 1.0:
            canvas = cv2.resize(
                canvas, None, fx=self.scale, fy=self.scale,
                interpolation=cv2.INTER_NEAREST)
        self._canvas = canvas
        self._imshow(canvas)
        self._apply_trackbars()
        return self._poll_keys()

    def _imshow(self, canvas):
        try:
            cv2.imshow(self.window, canvas)
        except cv2.error as exc:
            # 窗口没了就不再显示；若有网页在看，取数照常进行
            self.available = False
            print("[警告] 调试窗口已失效（%s），关闭实时叠加图。" % exc)

    def _apply_trackbars(self):
        if not self.trackbars or not self._tb:
            return
        try:
            vals = {name: cv2.getTrackbarPos(name, self.params_window)
                    for name, _hi, _val in self._tb}
        except cv2.error:
            return
        apply_params(self.cfg, vals)

    def _poll_keys(self):
        try:
            key = cv2.waitKey(1) & 0xFF
        except cv2.error:
            self.available = False
            return True
        if key in (27, ord("q")):
            self.quit_requested = True
        elif key == ord("p"):
            self.paused = not self.paused
            print("[debug] %s" % ("paused" if self.paused else "resumed"))
        elif key == ord("s") and self._canvas is not None:
            self._snapshot()
        return not self.quit_requested

    def _snapshot(self):
        try:
            os.makedirs(self.log_dir, exist_ok=True)
        except OSError:
            pass
        name = "%s_%03d.png" % (time.strftime("debug_%Y%m%d_%H%M%S"), self._snaps)
        path = os.path.join(self.log_dir, name)
        self._snaps += 1
        try:
            ok = cv2.imwrite(path, self._canvas)
        except cv2.error:
            ok = False
        print("[debug] snapshot %s %s" % ("->" if ok else "FAILED", path))

    def close(self):
        try:
            cv2.destroyWindow(self.window)
            if self.trackbars:
                cv2.destroyWindow(self.params_window)
        except cv2.error:
            pass
