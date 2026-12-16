"""主圆检测（同心圆靶）—— 链式（Pipeline）实现，像素域。

## 只有一条路径：虚线环

早期版本有两条路径：闭合轮廓拟合（每一圈必须是一条闭合曲线）与虚线环（不要求
闭合）。实测靶纸上的环印成虚线时，闭合轮廓那条路**一条都认不出来**——圆度与
充满度只有 0.02~0.1，离 0.70 / 0.85 的门限差一个数量级，闭运算、模糊、缩放都
救不回来。既然靶纸就是虚线的，闭合轮廓那一路留着只是每帧白花时间，所以现在只留
虚线环这一条：

1. 短弧提取：面积 / 长宽比 / 长度筛出细长的小轮廓，``minAreaRect`` 的长边给出
   切向；圆点状的东西没有可靠方向，长直边的法向不指向任何圆心，两种都筛掉。
2. 法向投票：同一个靶的所有环共用一个圆心，所以不需要知道半径——每段短弧沿自己
   的法向整条线投票，票数峰值就是候选圆心。
3. 圆周采样：对每个候选圆心，沿圆周在二值图上采样，半径 r 处「暗」的占比就是
   这一圈的完整度。真环 0.8~1.0，纸面纹理堆出来的假峰 0.44~0.58，空白处 0。
4. 剖面认环：峰两侧 ±2~6px 必须明显是白的（谷要比峰低 ``min_drop``）。纹理是
   成片的白点，剖面上到处都亮，这一关直接把它们挡掉。

## 链式结构

    AlgorithmStep   抽象算法步（模板方法：process -> 计时 -> views -> plots）
    Pipeline        步骤容器，支持 ``|`` 组合，写法同 LCEL
    Context         黑板对象，承载各步中间产物（步骤间唯一通信渠道）
    ProfileSampler  共享组件：径向剖面采样（精修与认环共用）

流水线（单路径 + 可选 ROI）：

    CropROI | GaussianBlur | AdaptiveThreshold | MorphOpen
    | ExtractShortArcs | VoteCenters | SelectPeaks | RefineCenters
    | SampleProfiles | DetectRings | BuildTargets | PickMainTarget
    | MapResultsToFullImage

每一步只读上游产物、写自己的产物；需要出图时覆写 ``views`` / ``plots``，返回
``(标题, 画布, 文字行)``。**这里不弹窗、不存盘**：``Context.stepper`` 为 ``None``
时纯算法跑一遍（主流程就是这样），调试脚本传一个 stepper 进来才逐步出图。

## 对外接口

- ``detect_targets(img, cfg, search_radius)``：整幅图里全部靶，**整图坐标**。
- ``pick_main(obs, center_px, min_rings)``：离给定中心最近的那个主圆。
- ``build_pipeline(cfg, search_radius)``：按配置组装链，调试脚本用它逐步出图。

``cfg`` 就是 ``config/default.yaml`` 的 ``target`` 段；键名与本文件顶部的缺省值
一一对应。
"""
import math
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

# ---------- 缺省参数（与 config/default.yaml 的 target 段一一对应） ----------

# 半径搜索范围（像素），须覆盖最小圈到最外圈
_DEFAULT_SEARCH_RADIUS = (10.0, 120.0)
# 至少几圈才认作一个靶（单个孤立的圆无法与杂散圆区分）
_DEFAULT_MIN_RINGS = 3
# ROI：所有步骤之前取框，后续全部在 ROI 内做；缺省关掉（用整幅图）
_DEFAULT_ROI_MIN_PX = 32
# 预处理：高斯模糊（二值化之前），核 <=1 时不模糊
_DEFAULT_GAUSSIAN_KSIZE = 5
_DEFAULT_GAUSSIAN_SIGMA = 0.0
# 预处理：开运算（findContours 之前）；核太大会擦掉虚线短划，慎用
_DEFAULT_OPEN_KSIZE = 3
_DEFAULT_OPEN_ITER = 1
# 自适应阈值的块大小（必须是奇数）与常数
_DEFAULT_THRESHOLD_BLOCK = 25
_DEFAULT_THRESHOLD_C = 10.0
# 环上「暗」占比下限：真环 0.8~1.0，纹理假峰 0.44~0.58
_DEFAULT_MIN_DARK = 0.70
# 环两侧的谷要比峰值低这么多，否则那不是一圈线，是一片白点
_DEFAULT_MIN_DROP = 0.30
# 短弧的面积范围：太小是噪点，太大是长条 / 大块背景
_DEFAULT_ARC_MIN_AREA = 8.0
_DEFAULT_ARC_MAX_AREA = 2500.0
# 短弧的最小长宽比：圆点状的东西方向没准头，投出来的票是散的
_DEFAULT_ARC_MIN_ASPECT = 1.6
# 短弧的最大长度：长直边（机器外壳、纸边）的法向不指向任何圆心
_DEFAULT_ARC_MAX_LEN = 70.0
# 法向投票取几个峰值当候选圆心，以及峰值之间至少隔多远
_DEFAULT_SEED_TOP = 6
_DEFAULT_SEED_SEP_PX = 40.0
# 沿圆周采样多少个角度；采样时在半径方向上取几条线（任一条是暗的就算暗）
_DEFAULT_PROFILE_ANGLE = 120
_DEFAULT_PROFILE_BANDS = (-1.5, 0.0, 1.5)
# 票数图的高斯模糊核；只看「最大票数的这个倍数」以上的像素再排序取峰
_DEFAULT_VOTE_BLUR = 9
_DEFAULT_PEAK_REL = 0.35
# 圆心爬山的起始步长、最多几轮、评分取最强的几个半径
_DEFAULT_REFINE_STEP = 2.0
_DEFAULT_REFINE_ROUNDS = 5
_DEFAULT_REFINE_TOP_K = 6
# 剖面峰值两侧各看多远（像素）；相邻两峰半径差小于此值算同一圈
_DEFAULT_PROFILE_MARGIN = 7
_DEFAULT_RING_MERGE_PX = 3.0

# 叠加图上是否显示每步耗时（只在传了 stepper 时才有意义）
_SHOW_TIMING = True

# 叠加图配色（BGR）
_PALETTE = [(80, 220, 80), (240, 180, 60), (220, 120, 220), (60, 220, 220),
            (200, 200, 80), (120, 160, 255)]


# ======================================================================
# 数据对象
# ======================================================================

@dataclass(frozen=True)
class TargetObs:
    """一个同心圆靶的像素域观测。"""

    center: tuple        # 靶心像素坐标
    radius_px: float     # 最外圈半径
    ring_count: int      # 该靶可见的不同半径圈数

    @property
    def spread_px(self) -> float:
        """最外圈半径与可见圈数之比，可作尺度诊断。"""
        return self.radius_px / self.ring_count if self.ring_count else 0.0


@dataclass
class Context:
    """黑板对象：链上所有步骤共享的唯一状态容器。"""

    path: str = ""
    stepper: Optional[object] = None

    src: Optional[np.ndarray] = None          # 整图（只读）
    img: Optional[np.ndarray] = None          # 工作图 = ROI
    roi_rect: Tuple[int, int, int, int] = (0, 0, 0, 0)
    offset: Tuple[int, int] = (0, 0)

    gray: Optional[np.ndarray] = None
    blurred: Optional[np.ndarray] = None
    binary_raw: Optional[np.ndarray] = None
    binary: Optional[np.ndarray] = None
    removed_px: int = 0

    arcs: List[dict] = field(default_factory=list)
    acc: Optional[np.ndarray] = None
    vote_peak: float = 0.0
    peaks: List[tuple] = field(default_factory=list)

    centers: List[dict] = field(default_factory=list)    # {"seed", "center"}
    profiles: List[dict] = field(default_factory=list)   # {"center","radii","prof","rings"}
    final: List[dict] = field(default_factory=list)      # {"center","radii"}
    targets: List[TargetObs] = field(default_factory=list)        # ROI 坐标
    main: Optional[TargetObs] = None                            # ROI 坐标
    targets_full: List[TargetObs] = field(default_factory=list)  # 整图坐标
    main_full: Optional[TargetObs] = None                        # 整图坐标

    timings: dict = field(default_factory=dict)

    @property
    def size(self) -> Tuple[int, int]:
        """工作图 (h, w)。"""
        return self.img.shape[:2]

    @property
    def full_size(self) -> Tuple[int, int]:
        return self.src.shape[:2]

    def to_full(self, c) -> tuple:
        """ROI 坐标 -> 整图坐标。"""
        return (c[0] + self.offset[0], c[1] + self.offset[1])


# ======================================================================
# 共享组件：径向剖面采样
# ======================================================================

class ProfileSampler:
    """沿圆周采样，给出每个半径上「暗」的占比。精修与认环共用。"""

    def __init__(self, radius_range=_DEFAULT_SEARCH_RADIUS,
                 angle_count=_DEFAULT_PROFILE_ANGLE,
                 bands=_DEFAULT_PROFILE_BANDS):
        self.r_lo, self.r_hi = float(radius_range[0]), float(radius_range[1])
        ang = np.linspace(0, 2 * np.pi, int(angle_count), endpoint=False)
        self.cos_a, self.sin_a = np.cos(ang), np.sin(ang)
        self.bands = tuple(float(b) for b in bands)
        self.radii_fine = np.arange(self.r_lo, self.r_hi + 1e-6, 1.0)
        self.radii_coarse = np.arange(self.r_lo, self.r_hi + 1e-6, 2.0)

    def sample(self, binary, cx, cy, radii):
        h, w = binary.shape
        best = np.zeros((len(radii), len(self.cos_a)), np.uint8)
        for off in self.bands:
            rr = radii[:, None] + off
            xs = np.round(cx + rr * self.cos_a[None, :]).astype(np.int32)
            ys = np.round(cy + rr * self.sin_a[None, :]).astype(np.int32)
            ok = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
            val = binary[np.clip(ys, 0, h - 1), np.clip(xs, 0, w - 1)]
            best = np.maximum(best, np.where(ok, val, 0))
        return best.mean(axis=1) / 255.0


# ======================================================================
# 通用画图 / 曲线（纯绘制，不弹窗不存盘）
# ======================================================================

def _cross(canvas, pt, color, size=10, thick=2):
    x, y = int(round(pt[0])), int(round(pt[1]))
    cv2.line(canvas, (x - size, y), (x + size, y), color, thick, cv2.LINE_AA)
    cv2.line(canvas, (x, y - size), (x, y + size), color, thick, cv2.LINE_AA)


def _circle(canvas, c, r, color, thick=1):
    if r <= 0:
        return
    cv2.circle(canvas, (int(round(c[0])), int(round(c[1]))), int(round(r)),
               color, thick, cv2.LINE_AA)


def _label(canvas, text, org, color=(255, 255, 255), scale=0.55):
    thick = max(1, int(round(scale * 1.4)))
    cv2.putText(canvas, text, (int(org[0]), int(org[1])),
                cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def vote_heatmap(ctx):
    """票数图叠到工作图上（叠加图用）。"""
    if ctx.vote_peak > 0:
        norm = (ctx.acc / ctx.vote_peak * 255).astype(np.uint8)
    else:
        norm = np.zeros_like(ctx.binary)
    heat = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
    return cv2.addWeighted(ctx.img, 0.55, heat, 0.45, 0)


def plot_profiles(rows, min_dark=_DEFAULT_MIN_DARK, width=980, row_h=150):
    """把每个候选圆心的径向剖面画成一张图：灰线是门限，绿竖线是认出来的环。"""
    if not rows:
        return np.zeros((row_h, width, 3), np.uint8)
    canvas = np.full((row_h * len(rows), width, 3), 24, np.uint8)
    for i, row in enumerate(rows):
        y0 = i * row_h
        radii = np.asarray(row["radii"], np.float32)
        prof = np.asarray(row["prof"], np.float32)
        if not radii.size:
            continue
        x_lo, x_hi = float(radii.min()), float(radii.max())
        span = max(x_hi - x_lo, 1.0)
        pad_t, pad_b = 26, 10
        hgt = row_h - pad_t - pad_b
        to_x = lambda r: int(40 + (r - x_lo) / span * (width - 60))
        to_y = lambda v: int(y0 + pad_t + (1.0 - min(max(v, 0.0), 1.0)) * hgt)
        cv2.rectangle(canvas, (40, y0 + pad_t), (width - 20, y0 + row_h - pad_b),
                      (60, 60, 60), 1)
        cv2.line(canvas, (40, to_y(min_dark)), (width - 20, to_y(min_dark)),
                 (120, 120, 120), 1, cv2.LINE_AA)
        pts = np.array([[to_x(r), to_y(v)] for r, v in zip(radii, prof)],
                       np.int32).reshape(-1, 1, 2)
        cv2.polylines(canvas, [pts], False, (240, 200, 80), 1, cv2.LINE_AA)
        for r, _d in row.get("rings", ()):
            cv2.line(canvas, (to_x(r), y0 + pad_t), (to_x(r), y0 + row_h - pad_b),
                     (80, 220, 80), 1, cv2.LINE_AA)
        text = "c=(%.1f, %.1f)  rings=%d" % (row["center"][0], row["center"][1],
                                             len(row.get("rings", ())))
        cv2.putText(canvas, text, (40, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


# ======================================================================
# 抽象算法步 + 管道（Chain）
# ======================================================================

class AlgorithmStep(ABC):
    """所有算法步骤的抽象基类。

    子类只需要实现 ``process(ctx)``；需要出图时再覆写 ``views(ctx)`` /
    ``plots(ctx)``。基类 ``invoke()`` 是模板方法，固定执行骨架：
        process -> 计时 -> 叠加图 -> 曲线图
    支持 ``|`` 组合：``A() | B() | C()`` 得到一条 Pipeline。
    """

    name: str = "step"

    @abstractmethod
    def process(self, ctx: Context) -> None:
        """真正的算法逻辑：读 ctx 的上游产物，写自己的产物。"""

    def views(self, ctx: Context) -> Sequence[Tuple[str, np.ndarray, Sequence[str]]]:
        """返回若干 (标题, 画布, 文字行)，每个出一张编号叠加图。"""
        return ()

    def plots(self, ctx: Context) -> Sequence[Tuple[str, np.ndarray]]:
        """返回若干 (标题, 画布)，出曲线图（不占步骤编号）。"""
        return ()

    def invoke(self, ctx: Context) -> Context:
        t0 = time.perf_counter()
        self.process(ctx)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        ctx.timings[self.name] = dt_ms
        if ctx.stepper is not None:
            for title, canvas, lines in self.views(ctx):
                extra = ["%.1f ms" % dt_ms] if _SHOW_TIMING else []
                ctx.stepper.show(title, canvas, list(lines) + extra)
            for title, canvas in self.plots(ctx):
                ctx.stepper.show_plot(title, canvas)
        return ctx

    __call__ = invoke

    def __or__(self, other: "AlgorithmStep") -> "Pipeline":
        tail = other.steps if isinstance(other, Pipeline) else [other]
        return Pipeline([self] + list(tail))

    def __repr__(self):
        return "<%s>" % self.name


class Pipeline(AlgorithmStep):
    """步骤容器：顺序执行子步骤，本身也是一个 AlgorithmStep（可嵌套）。"""

    name = "pipeline"

    def __init__(self, steps: Sequence[AlgorithmStep] = (), name: str = None):
        self.steps: List[AlgorithmStep] = list(steps)
        if name:
            self.name = name

    def process(self, ctx: Context) -> None:
        for step in self.steps:
            step.invoke(ctx)

    def __or__(self, other: AlgorithmStep) -> "Pipeline":
        tail = other.steps if isinstance(other, Pipeline) else [other]
        return Pipeline(self.steps + list(tail))

    def append(self, step: AlgorithmStep) -> "Pipeline":
        self.steps.append(step)
        return self

    def describe(self) -> str:
        return " | ".join(s.name for s in self.steps)


# ======================================================================
# 具体步骤：读图 / 取框
# ======================================================================

class LoadImage(AlgorithmStep):
    """按 ``ctx.path`` 读图。只有调试脚本用；主流程直接把帧塞进 ``ctx.src``。"""

    name = "load_image"

    def process(self, ctx: Context) -> None:
        img = cv2.imread(ctx.path, cv2.IMREAD_COLOR)
        if img is None:
            raise SystemExit("cannot read image: %s" % ctx.path)
        ctx.src = img


class CropROI(AlgorithmStep):
    """所有步骤之前的取框：严格按框裁剪、不外扩，只做图内边界钳位。

    ``enable=False`` 时用整幅图。交互式框选不在这里——那要开窗口，属于调试
    脚本的事；调试脚本覆写 ``_rect`` 即可。
    """

    name = "crop_roi"

    def __init__(self, enable=False, rect=None, relative=True,
                 min_px=_DEFAULT_ROI_MIN_PX):
        self.enable = bool(enable)
        self.rect = rect
        self.relative = bool(relative)
        self.min_px = int(min_px)

    def _rect(self, ctx):
        h, w = ctx.full_size
        full = (0, 0, w, h)
        if not self.enable or not self.rect:
            return full
        if len(self.rect) != 4:
            raise SystemExit("roi.rect must be (x, y, w, h)")
        rx, ry, rw, rh = (float(v) for v in self.rect)
        if self.relative:
            box = (rx * w, ry * h, (rx + rw) * w, (ry + rh) * h)
        else:
            box = (rx, ry, rx + rw, ry + rh)
        box = tuple(int(round(v)) for v in box)
        x0 = max(0, min(w, box[0]))
        y0 = max(0, min(h, box[1]))
        x1 = max(0, min(w, box[2]))
        y1 = max(0, min(h, box[3]))
        if x1 - x0 < self.min_px or y1 - y0 < self.min_px:
            print("ROI too small (<%dpx): use full image" % self.min_px)
            return full
        return (x0, y0, x1, y1)

    def process(self, ctx: Context) -> None:
        x0, y0, x1, y1 = self._rect(ctx)
        ctx.roi_rect = (x0, y0, x1, y1)
        ctx.offset = (x0, y0)
        ctx.img = ctx.src[y0:y1, x0:x1].copy()   # 后续所有步骤的工作图

    def views(self, ctx):
        H, W = ctx.full_size
        h, w = ctx.size
        x0, y0, x1, y1 = ctx.roi_rect
        vis = ctx.src.copy()
        cv2.rectangle(vis, (x0, y0), (x1 - 1, y1 - 1), (0, 220, 255), 2)
        return (
            ("input image + ROI", vis,
             ["full=%dx%d  roi=%dx%d" % (W, H, w, h),
              "roi rect=(%d, %d)-(%d, %d)  offset=(%d, %d)"
              % (x0, y0, x1, y1, ctx.offset[0], ctx.offset[1]),
              "file: %s" % (ctx.path or "<array>")]),
            ("roi crop (working image)", ctx.img,
             ["%dx%d  offset=(%d, %d)" % (w, h, ctx.offset[0], ctx.offset[1]),
              "all following steps run inside this ROI"]),
        )


# ======================================================================
# 具体步骤：预处理
# ======================================================================

class GaussianBlur(AlgorithmStep):
    """二值化之前的高斯模糊：压掉纸面纹理 / 噪点。核 <=1 时跳过。"""

    name = "gaussian_blur"

    def __init__(self, ksize=_DEFAULT_GAUSSIAN_KSIZE,
                 sigma=_DEFAULT_GAUSSIAN_SIGMA):
        self.ksize = int(ksize)
        self.sigma = float(sigma)

    def process(self, ctx: Context) -> None:
        ctx.gray = cv2.cvtColor(ctx.img, cv2.COLOR_BGR2GRAY)
        if self.ksize < 3:
            ctx.blurred = ctx.gray
            return
        k = self.ksize | 1
        ctx.blurred = cv2.GaussianBlur(ctx.gray, (k, k), self.sigma)

    def views(self, ctx):
        k_disp = (self.ksize | 1) if self.ksize >= 3 else 0
        lines = ["ksize=%d  sigma=%g" % (k_disp, self.sigma)]
        if k_disp == 0:
            lines.append("blur disabled (gaussian_ksize<=1)")
        return (("gaussian blur (before binary)",
                 cv2.cvtColor(ctx.blurred, cv2.COLOR_GRAY2BGR), lines),)


class AdaptiveThreshold(AlgorithmStep):
    """自适应二值化：暗环线 -> 白前景。靶的圆环是暗线，光照不均时全局阈值会漏掉一侧。"""

    name = "adaptive_threshold"

    def __init__(self, block=_DEFAULT_THRESHOLD_BLOCK, c=_DEFAULT_THRESHOLD_C):
        self.block = int(block) | 1
        self.c = float(c)

    def process(self, ctx: Context) -> None:
        ctx.binary_raw = cv2.adaptiveThreshold(
            ctx.blurred, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.THRESH_BINARY_INV, self.block, self.c)

    def views(self, ctx):
        return (("adaptive threshold (binary)",
                 cv2.cvtColor(ctx.binary_raw, cv2.COLOR_GRAY2BGR),
                 ["block=%d  c=%g" % (self.block, self.c)]),)


class MorphOpen(AlgorithmStep):
    """findContours 之前的开运算：先腐蚀后膨胀，去掉孤立小白点 / 毛刺。"""

    name = "morph_open"

    def __init__(self, ksize=_DEFAULT_OPEN_KSIZE, iterations=_DEFAULT_OPEN_ITER):
        self.ksize = int(ksize)
        self.iterations = int(iterations)

    @property
    def enabled(self):
        return self.ksize >= 2 and self.iterations > 0

    def process(self, ctx: Context) -> None:
        if not self.enabled:
            ctx.binary = ctx.binary_raw
        else:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                               (self.ksize, self.ksize))
            ctx.binary = cv2.morphologyEx(ctx.binary_raw, cv2.MORPH_OPEN,
                                          kernel, iterations=self.iterations)
        ctx.removed_px = int(np.count_nonzero(ctx.binary_raw)
                             - np.count_nonzero(ctx.binary))

    def views(self, ctx):
        lines = ["ksize=%d  iter=%d  removed_px=%d"
                 % (self.ksize, self.iterations, ctx.removed_px)]
        if not self.enabled:
            lines.append("open disabled (open_ksize<=1 or open_iter<=0)")
        return (("morphology open (before contours)",
                 cv2.cvtColor(ctx.binary, cv2.COLOR_GRAY2BGR), lines),)


# ======================================================================
# 具体步骤：虚线环路径
# ======================================================================

class ExtractShortArcs(AlgorithmStep):
    """短弧提取：面积 / 长宽比 / 长度筛选，minAreaRect 长边给出切向。"""

    name = "extract_short_arcs"

    def __init__(self, min_area=_DEFAULT_ARC_MIN_AREA,
                 max_area=_DEFAULT_ARC_MAX_AREA,
                 min_aspect=_DEFAULT_ARC_MIN_ASPECT,
                 max_len=_DEFAULT_ARC_MAX_LEN):
        self.min_area = float(min_area)
        self.max_area = float(max_area)
        self.min_aspect = float(min_aspect)
        self.max_len = float(max_len)

    def process(self, ctx: Context) -> None:
        contours, _ = cv2.findContours(ctx.binary, cv2.RETR_LIST,
                                       cv2.CHAIN_APPROX_NONE)
        out = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if not self.min_area <= area <= self.max_area:
                continue
            (_cx, _cy), (w, h), ang = cv2.minAreaRect(cnt)
            long_, short_ = max(w, h), min(w, h)
            if (short_ <= 0 or long_ / short_ < self.min_aspect
                    or long_ > self.max_len):
                continue
            m = cv2.moments(cnt)
            if m["m00"] <= 0:
                continue
            # minAreaRect 的角度是长边方向；w < h 时长边是另一边，差 90 度
            theta = math.radians(ang if w >= h else ang + 90.0)
            out.append({"c": (m["m10"] / m["m00"], m["m01"] / m["m00"]),
                        "theta": theta, "cnt": cnt})
        ctx.arcs = out

    def views(self, ctx):
        vis = ctx.img.copy()
        cv2.drawContours(vis, [a["cnt"] for a in ctx.arcs], -1, (0, 220, 255), 1)
        for a in ctx.arcs:
            cx, cy = a["c"]
            nx, ny = -math.sin(a["theta"]), math.cos(a["theta"])
            cv2.line(vis, (int(cx - 40 * nx), int(cy - 40 * ny)),
                     (int(cx + 40 * nx), int(cy + 40 * ny)),
                     (255, 160, 60), 1, cv2.LINE_AA)
        return (("short arcs + normals", vis,
                 ["arcs=%d  area in [%g, %g]  aspect>=%g  len<=%g"
                  % (len(ctx.arcs), self.min_area, self.max_area,
                     self.min_aspect, self.max_len)]),)


class VoteCenters(AlgorithmStep):
    """法向投票：每段短弧沿两侧法向逐像素投票，圆心处法线交汇成峰。

    同一个靶的所有环共用一个圆心，所以不需要知道半径——每段弧的票都会经过那个
    圆心，叠加起来就是峰值。
    """

    name = "vote_centers"

    def __init__(self, r_max=_DEFAULT_SEARCH_RADIUS[1] + 10.0,
                 blur=_DEFAULT_VOTE_BLUR):
        self.r_max = float(r_max)
        self.blur = int(blur)

    def process(self, ctx: Context) -> None:
        h, w = ctx.binary.shape
        ctx.acc = np.zeros((h, w), np.float32)
        ctx.vote_peak = 0.0
        if not ctx.arcs:
            return
        d = np.arange(0.0, self.r_max, 1.0)
        idx = []
        for a in ctx.arcs:
            cx, cy = a["c"]
            nx, ny = -math.sin(a["theta"]), math.cos(a["theta"])
            for sgn in (1.0, -1.0):
                px = cx + sgn * d * nx
                py = cy + sgn * d * ny
                ok = (px >= 0) & (px < w - 1) & (py >= 0) & (py < h - 1)
                idx.append((py[ok].astype(np.int32) * w
                            + px[ok].astype(np.int32)).astype(np.int64))
        if not idx:
            return
        flat = np.concatenate(idx)
        acc = np.bincount(flat, minlength=h * w).astype(np.float32).reshape(h, w)
        if self.blur:
            acc = cv2.GaussianBlur(acc, (self.blur, self.blur), 0)
        ctx.acc = acc
        ctx.vote_peak = float(acc.max())

    def views(self, ctx):
        return (("normal vote heatmap", vote_heatmap(ctx),
                 ["arcs=%d  r_max=%g  blur=%d  peak=%.1f"
                  % (len(ctx.arcs), self.r_max, self.blur, ctx.vote_peak)]),)


class SelectPeaks(AlgorithmStep):
    """相对阈值 + 贪心非极大值抑制：一个圆心只留一个种子。"""

    name = "select_peaks"

    def __init__(self, rel=_DEFAULT_PEAK_REL, sep=_DEFAULT_SEED_SEP_PX,
                 top=_DEFAULT_SEED_TOP):
        self.rel = float(rel)
        self.sep = float(sep)
        self.top = int(top)

    def process(self, ctx: Context) -> None:
        acc = ctx.acc
        ctx.peaks = []
        if acc is None or not acc.size or ctx.vote_peak <= 0:
            return
        ys, xs = np.where(acc >= ctx.vote_peak * self.rel)
        if not ys.size:
            return
        vals = acc[ys, xs]
        order = np.argsort(vals)[::-1]
        out = []
        for i in order:
            x, y, v = int(xs[i]), int(ys[i]), float(vals[i])
            if any(math.hypot(x - a, y - b) < self.sep for a, b, _v in out):
                continue
            out.append((x, y, v))
            if len(out) >= self.top:
                break
        ctx.peaks = out

    def views(self, ctx):
        vis = vote_heatmap(ctx)
        for x, y, v in ctx.peaks:
            _cross(vis, (x, y), (255, 255, 255), 10, 2)
            _label(vis, "%.0f" % v, (x + 12, y - 8))
        return (("seed peaks (relative threshold + NMS)", vis,
                 ["peaks=%d  top=%d  sep=%g  rel=%g  peak=%.1f"
                  % (len(ctx.peaks), self.top, self.sep, self.rel,
                     ctx.vote_peak)]),)


class RefineCenters(AlgorithmStep):
    """圆心精修：8 邻域爬山 + 步长减半，评分 = top-k 暗占比之和。"""

    name = "refine_centers"

    def __init__(self, sampler: ProfileSampler, step=_DEFAULT_REFINE_STEP,
                 rounds=_DEFAULT_REFINE_ROUNDS, top_k=_DEFAULT_REFINE_TOP_K):
        self.sampler = sampler
        self.step = float(step)
        self.rounds = int(rounds)
        self.top_k = int(top_k)

    def _score(self, binary, x, y):
        prof = self.sampler.sample(binary, x, y, self.sampler.radii_coarse)
        return float(np.sort(prof)[-self.top_k:].sum())

    def _refine(self, binary, cx, cy):
        best = self._score(binary, cx, cy)
        step = self.step
        for _ in range(self.rounds):
            moved = False
            for dy in (-step, 0.0, step):
                for dx in (-step, 0.0, step):
                    if dx == 0.0 and dy == 0.0:
                        continue
                    v = self._score(binary, cx + dx, cy + dy)
                    if v > best:
                        best, cx, cy, moved = v, cx + dx, cy + dy, True
            if not moved:
                break
            step = max(1.0, step / 2.0)
        return cx, cy

    def process(self, ctx: Context) -> None:
        ctx.centers = []
        for x, y, _v in ctx.peaks:
            sx, sy = float(x), float(y)
            cx, cy = self._refine(ctx.binary, sx, sy)
            ctx.centers.append({"seed": (sx, sy), "center": (cx, cy)})

    def views(self, ctx):
        vis = ctx.img.copy()
        for item in ctx.centers:
            _cross(vis, item["seed"], (60, 60, 220), 8, 1)
            _cross(vis, item["center"], (80, 220, 80), 10, 2)
        return (("refined centers (hill climbing)", vis,
                 ["seeds=%d  step=%g  rounds=%d  top_k=%d"
                  % (len(ctx.centers), self.step, self.rounds, self.top_k)]),)


class SampleProfiles(AlgorithmStep):
    """精细径向剖面：每个候选圆心一条 prof(r) 曲线。"""

    name = "sample_profiles"

    def __init__(self, sampler: ProfileSampler):
        self.sampler = sampler

    def process(self, ctx: Context) -> None:
        ctx.profiles = []
        for item in ctx.centers:
            cx, cy = item["center"]
            radii = self.sampler.radii_fine
            prof = self.sampler.sample(ctx.binary, cx, cy, radii)
            ctx.profiles.append({"center": (cx, cy), "radii": radii,
                                 "prof": prof, "rings": []})

    def plots(self, ctx):
        return (("profiles", plot_profiles(ctx.profiles)),)


class DetectRings(AlgorithmStep):
    """剖面认环：高度门限 + 局部极大 + 双侧落差 + 半径去重。

    「两侧要是白的」这一条是挡住纸面纹理的关键：纹理在剖面上到处都亮，只有真正
    的环线才会在两侧掉下去。
    """

    name = "detect_rings"

    def __init__(self, min_dark=_DEFAULT_MIN_DARK, min_drop=_DEFAULT_MIN_DROP,
                 margin=_DEFAULT_PROFILE_MARGIN,
                 merge_px=_DEFAULT_RING_MERGE_PX):
        self.min_dark = float(min_dark)
        self.min_drop = float(min_drop)
        self.margin = int(margin)
        self.merge_px = float(merge_px)

    def _rings(self, prof, radii):
        out = []
        n = len(prof)
        m = self.margin
        for i in range(m, n - m):
            if prof[i] < self.min_dark:
                continue
            if not (prof[i] >= prof[i - 1] and prof[i] > prof[i + 1]):
                continue
            left = prof[i - 6:i - 1].min()
            right = prof[i + 2:i + 7].min()
            if prof[i] - left < self.min_drop or prof[i] - right < self.min_drop:
                continue
            out.append((float(radii[i]), float(prof[i])))
        merged = []
        for r, d in sorted(out, key=lambda t: -t[1]):
            if all(abs(r - a) > self.merge_px for a, _b in merged):
                merged.append((r, d))
        return sorted(merged, key=lambda t: -t[0])

    def process(self, ctx: Context) -> None:
        for row in ctx.profiles:
            row["rings"] = self._rings(row["prof"], row["radii"])

    def views(self, ctx):
        vis = ctx.img.copy()
        for i, row in enumerate(ctx.profiles):
            color = _PALETTE[i % len(_PALETTE)]
            _cross(vis, row["center"], color, 10, 2)
            for r, _d in row["rings"]:
                _circle(vis, row["center"], r, color, 1)
            _label(vis, "rings=%d" % len(row["rings"]),
                   (row["center"][0] + 12, row["center"][1] - 10), color)
        return (("rings from profiles", vis,
                 ["candidates=%d" % len(ctx.profiles),
                  "min_dark=%g  min_drop=%g  margin=%d  merge_px=%g"
                  % (self.min_dark, self.min_drop, self.margin, self.merge_px)]),)

    def plots(self, ctx):
        return (("profiles", plot_profiles(ctx.profiles, self.min_dark)),)


# ======================================================================
# 具体步骤：结果组装 / 主靶 / 映射回整图
# ======================================================================

class BuildTargets(AlgorithmStep):
    """圈数 >= min_rings 的候选才是靶。"""

    name = "build_targets"

    def __init__(self, min_rings=_DEFAULT_MIN_RINGS):
        self.min_rings = int(min_rings)

    def process(self, ctx: Context) -> None:
        ctx.final = [{"center": row["center"],
                      "radii": [r for r, _d in row["rings"]]}
                     for row in ctx.profiles
                     if len(row["rings"]) >= self.min_rings]
        ctx.targets = [TargetObs(m["center"], max(m["radii"]), len(m["radii"]))
                       for m in ctx.final]
        ctx.targets.sort(key=lambda t: -t.radius_px)

    def views(self, ctx):
        vis = ctx.img.copy()
        for i, m in enumerate(ctx.final):
            color = _PALETTE[i % len(_PALETTE)]
            _cross(vis, m["center"], color, 10, 2)
            for r in m["radii"]:
                _circle(vis, m["center"], r, color, 1)
            _label(vis, "rings=%d r=%.1f" % (len(m["radii"]), max(m["radii"])),
                   (m["center"][0] + 12, m["center"][1] - 10), color)
        return (("final targets", vis,
                 ["candidates=%d  kept(>=%d rings)=%d"
                  % (len(ctx.profiles), self.min_rings, len(ctx.targets))]),)


class PickMainTarget(AlgorithmStep):
    """挑主靶：离画面中心最近者胜出，同距时圈数多者优先。

    中心用 ROI 中心；想用整图中心就把 ``_center`` 改成
    ``(W / 2.0 - ctx.offset[0], H / 2.0 - ctx.offset[1])``。
    """

    name = "pick_main_target"

    def __init__(self, min_rings=_DEFAULT_MIN_RINGS):
        self.min_rings = int(min_rings)

    def _center(self, ctx):
        h, w = ctx.size
        return (w / 2.0, h / 2.0)

    def process(self, ctx: Context) -> None:
        ctx.main = pick_main(ctx.targets, self._center(ctx),
                             min_rings=self.min_rings)

    def views(self, ctx):
        vis = ctx.img.copy()
        _cross(vis, self._center(ctx), (255, 255, 255), 14, 1)
        for t in ctx.targets:
            if ctx.main is not None and t is ctx.main:
                continue
            _circle(vis, t.center, t.radius_px, (110, 110, 110), 1)
            _cross(vis, t.center, (110, 110, 110), 8, 1)
        if ctx.main is not None:
            m = ctx.main
            _circle(vis, m.center, m.radius_px, (80, 220, 80), 3)
            _cross(vis, m.center, (80, 220, 80), 12, 2)
            _label(vis, "MAIN roi=(%.1f, %.1f) r=%.1f rings=%d"
                   % (m.center[0], m.center[1], m.radius_px, m.ring_count),
                   (m.center[0] + 14, m.center[1] + 16), (80, 220, 80))
        text = ("none" if ctx.main is None
                else "(%.1f, %.1f) r=%.1f rings=%d"
                     % (ctx.main.center[0], ctx.main.center[1],
                        ctx.main.radius_px, ctx.main.ring_count))
        return (("main target (in ROI)", vis,
                 ["targets=%d" % len(ctx.targets), "main roi=%s" % text]),)


class MapResultsToFullImage(AlgorithmStep):
    """把 ROI 坐标加回偏移，得到整图坐标的靶（主流程要的就是这一份）。"""

    name = "map_results_to_full_image"

    def process(self, ctx: Context) -> None:
        ctx.targets_full = [TargetObs(ctx.to_full(t.center), t.radius_px,
                                      t.ring_count) for t in ctx.targets]
        ctx.main_full = (None if ctx.main is None
                         else TargetObs(ctx.to_full(ctx.main.center),
                                        ctx.main.radius_px, ctx.main.ring_count))

    def views(self, ctx):
        x0, y0, x1, y1 = ctx.roi_rect
        vis = ctx.src.copy()
        cv2.rectangle(vis, (x0, y0), (x1 - 1, y1 - 1), (0, 220, 255), 2)
        for t in ctx.targets_full:
            if ctx.main_full is not None and t is ctx.main_full:
                continue
            _circle(vis, t.center, t.radius_px, (110, 110, 110), 1)
            _cross(vis, t.center, (110, 110, 110), 8, 1)
        text = "none"
        if ctx.main_full is not None:
            m = ctx.main_full
            _circle(vis, m.center, m.radius_px, (80, 220, 80), 3)
            _cross(vis, m.center, (80, 220, 80), 12, 2)
            _label(vis, "MAIN full=(%.1f, %.1f) r=%.1f rings=%d"
                   % (m.center[0], m.center[1], m.radius_px, m.ring_count),
                   (m.center[0] + 14, m.center[1] + 16), (80, 220, 80))
            text = "(%.1f, %.1f)" % (m.center[0], m.center[1])
        return (("results mapped back to full image", vis,
                 ["offset=(%d, %d)  full coord = roi coord + offset"
                  % (ctx.offset[0], ctx.offset[1]),
                  "main full=%s" % text]),)


# ======================================================================
# 对外接口
# ======================================================================

def build_pipeline(cfg=None, search_radius=None) -> Pipeline:
    """按配置组装链。``cfg`` 是 ``config/default.yaml`` 的 ``target`` 段。

    ``search_radius`` 参数优先于 cfg 内的同名项；没给半径就不组装（调用方据此
    返回空列表，避免在全图上以默认半径乱找）。
    """
    cfg = cfg or {}
    search = search_radius or cfg.get("search_radius")
    if not search:
        raise ValueError("build_pipeline needs search_radius")

    roi = cfg.get("roi") or {}
    sampler = ProfileSampler(search,
                             cfg.get("profile_angle", _DEFAULT_PROFILE_ANGLE),
                             cfg.get("profile_bands", _DEFAULT_PROFILE_BANDS))
    return (
        CropROI(bool(roi), roi.get("rect"), roi.get("relative", True),
                roi.get("min_px", _DEFAULT_ROI_MIN_PX))
        | GaussianBlur(cfg.get("gaussian_ksize", _DEFAULT_GAUSSIAN_KSIZE),
                       cfg.get("gaussian_sigma", _DEFAULT_GAUSSIAN_SIGMA))
        | AdaptiveThreshold(cfg.get("threshold_block", _DEFAULT_THRESHOLD_BLOCK),
                            cfg.get("threshold_c", _DEFAULT_THRESHOLD_C))
        | MorphOpen(cfg.get("open_ksize", _DEFAULT_OPEN_KSIZE),
                    cfg.get("open_iter", _DEFAULT_OPEN_ITER))
        | ExtractShortArcs(cfg.get("arc_min_area", _DEFAULT_ARC_MIN_AREA),
                           cfg.get("arc_max_area", _DEFAULT_ARC_MAX_AREA),
                           cfg.get("arc_min_aspect", _DEFAULT_ARC_MIN_ASPECT),
                           cfg.get("arc_max_len", _DEFAULT_ARC_MAX_LEN))
        | VoteCenters(float(search[1]) + 10.0,
                      cfg.get("vote_blur", _DEFAULT_VOTE_BLUR))
        | SelectPeaks(cfg.get("peak_rel", _DEFAULT_PEAK_REL),
                      cfg.get("seed_sep_px", _DEFAULT_SEED_SEP_PX),
                      cfg.get("seed_top", _DEFAULT_SEED_TOP))
        | RefineCenters(sampler,
                        cfg.get("refine_step", _DEFAULT_REFINE_STEP),
                        cfg.get("refine_rounds", _DEFAULT_REFINE_ROUNDS),
                        cfg.get("refine_top_k", _DEFAULT_REFINE_TOP_K))
        | SampleProfiles(sampler)
        | DetectRings(cfg.get("min_dark", _DEFAULT_MIN_DARK),
                      cfg.get("min_drop", _DEFAULT_MIN_DROP),
                      cfg.get("profile_margin", _DEFAULT_PROFILE_MARGIN),
                      cfg.get("ring_merge_px", _DEFAULT_RING_MERGE_PX))
        | BuildTargets(cfg.get("min_rings", _DEFAULT_MIN_RINGS))
        | PickMainTarget(cfg.get("min_rings", _DEFAULT_MIN_RINGS))
        | MapResultsToFullImage()
    )


def detect_targets(img_bgr, cfg=None, search_radius=None):
    """检出画面中所有同心圆靶，返回 ``TargetObs`` 列表（**整图坐标**），半径从大到小。

    ``cfg`` 是 ``target`` 段；``search_radius`` 参数优先于 cfg 内的同名项。没有
    搜索半径时返回空列表——不在全图上以默认半径乱找。

    调试时要逐步出图，用 ``build_pipeline`` 自己组装链并传一个 ``stepper`` 进
    ``Context``；这里不带 stepper，纯算法跑一遍。
    """
    cfg = cfg or {}
    search = search_radius or cfg.get("search_radius")
    if not search:
        return []
    ctx = Context(src=img_bgr)
    build_pipeline(cfg, search_radius=search).invoke(ctx)
    return list(ctx.targets_full)


def pick_main(obs, center_px, min_rings=2):
    """从若干同心圆靶里挑出「主圆」：离 ``center_px`` 最近的那个；没有就返回 None。

    为什么按「离中心最近」挑而不是按圈数最多：电控已经先把臂伸到放置点上方，
    主圆就在画面中心附近。按位置挑能挡住画面边上其他靶（甚至转盘上的圆）的干扰；
    按圈数挑则在某圈恰好被反光切断时会把旁边的靶认成主圆，那比不认更糟。

    距离相同时取圈数多的那个（圈数多说明圆心更可靠）。圈数低于 ``min_rings``
    的簇根本不算靶，``detect_targets`` 已经滤掉。
    """
    cand = [t for t in obs if t.ring_count >= min_rings]
    if not cand:
        return None
    cx, cy = float(center_px[0]), float(center_px[1])
    return min(cand, key=lambda t: (math.hypot(t.center[0] - cx,
                                               t.center[1] - cy),
                                    -t.ring_count))
