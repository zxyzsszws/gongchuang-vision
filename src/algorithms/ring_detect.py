"""主圆检测：把「多圈同心圆」拟合出一个公共圆心（纯函数层，像素域）。

## 为什么用同心圆而不是单个圆

主圆由若干圈同心圆组成（类似射箭靶）。单个圆拟合只能得到一个圆心与该圆半径；
而多圈同心圆共同约束同一个圆心——**圈数越多、半径跨度越大，圆心越准**。这正是
对准精度能到亚像素级的物理来源。

## 为什么不用霍夫圆

霍夫的 ``minDist`` 会抑制同心的多个圆：同心圆圆心完全相同，属于霍夫「重复检出」
要压制的情形。实测在合成靶图上，霍夫把 3 个靶检成 55 个圆心互有偏移的圆，聚类
后又被劈成十几簇。轮廓法没有这个矛盾：每一圈是一条独立闭合曲线，用最小外接圆
拟合即得精确圆心与半径。

因此检测流程是：

1. 自适应阈值 → 找所有闭合轮廓；
2. 用「圆度 = 4πA/P²」和半径范围筛掉非圆轮廓（矩形、弧段、噪声）；
3. 把「圆心彼此足够接近」的圆聚成一簇，一簇即一个靶；簇心即靶心，
   簇内**不同半径的圈数**即「可见圈数」。

## 虚线环：第二条检出路径（``target.dashed``）

上面这套要求**每一圈都是一条闭合曲线**。靶纸上的环如果是虚线（印成一段一段的
短弧），阈值之后每一段就是一条独立的小轮廓，圆度与充满度都只有 0.02~0.1，离
0.70 / 0.85 的门限差一个数量级——整圈都认不出来。实测这种靶纸上：

- 右边的圆因为虚线段密，恰好连成了闭合环，认出 3 圈；
- 左边的圆只连上了最外一圈；
- 中间的圆压在一片纸面纹理上，纹理也被阈值切成碎点，环被切得更碎，**一条都
  认不出来**。

调参救不回来：闭运算 3×3~11×11、高斯模糊 sigma 1~3、阈值块 25/51/101、阈值
常数 5/10/20、先缩到 1/4~1 倍再检测，全试过，最好的一档只是把相邻两圈粘成
一片（半径比真实外圈还大）。这不是参数问题，是**判据本身要求「闭合」**。

所以加第二条路径，不要求闭合：

1. 每一段短弧的主轴方向是环的切向，圆心在它的法向上。**同一个靶的所有环共用
   一个圆心**，所以让每段短弧沿自己的法向整条线投票，票数峰值就是候选圆心。
   这一步不需要知道半径。
2. 对每个候选圆心，沿圆周在二值图上采样：半径 r 处「暗」的占比就是这一圈的
   完整度。真环 0.8~1.0，纸面纹理堆出来的假峰 0.44~0.58，空白处 0。
3. 一圈还要**细**：两侧 ±2~6 px 处必须明显是白的（谷要比峰低 ``min_drop``）。
   纹理是成片的白点，剖面上到处都亮，这一关直接把它们挡掉。

这条路径**只补不改**：闭合轮廓那一路照旧跑，两路的结果按圆心合并，环半径取
并集。关掉 ``target.dashed`` 就退回原来的行为。

## 为什么不再给三个靶排序

V2.1.0 靠三个共线靶解车身位姿，所以要把它们排成一条线的顺序。V2.2.0 只做
「对准画面里最近的那个主圆」，没有多靶排序这回事了——排序代码随位姿解算一起
下架，避免留下一段没人调用、却还在暗示「视觉会解位姿」的逻辑。
"""
import math
from dataclasses import dataclass

import cv2
import numpy as np

# 圆心聚类容差（像素）：多圈同心圆的圆心误差远小于此值，不同靶的间距远大于此值。
_DEFAULT_CLUSTER_TOL_PX = 12.0
# 圆度下限：正圆为 1.0；2:1 椭圆约 0.84。
_DEFAULT_MIN_CIRCULARITY = 0.70
# 充满度下限：轮廓面积 / 最小外接圆面积。圆与椭圆都接近 1.0，正方形仅 2/π≈0.64。
# 这是区分「圆」与「方形/多边形」最有效的判据——圆度对方形给 0.785，门限很难设。
_DEFAULT_MIN_FILL = 0.85
# 半径相对差小于此值视为「同一圈」的重复检出，不重复计圈。
_DEFAULT_SAME_RADIUS_RATIO = 0.12
# 去重容差：圆心距与半径都小于此值时视为同一次检出（环带的内外轮廓会被各检出一次）。
_DEFAULT_DEDUP_PX = 3.0

# ---------- 虚线环那一路 ----------

# 默认关闭：实线靶不需要它，开了只是多花一份时间。要认虚线环时在配置里打开。
_DEFAULT_DASHED = False
# 环上「暗」占比下限：真环 0.8~1.0，纹理假峰 0.44~0.58。
_DEFAULT_MIN_DARK = 0.70
# 环两侧的谷要比峰值低这么多，否则那不是一圈线，是一片白点。
_DEFAULT_MIN_DROP = 0.30
# 短弧的面积范围：太小是噪点，太大是已经闭合的环（闭合环归第一条路径管）。
_DEFAULT_ARC_MIN_AREA = 8.0
_DEFAULT_ARC_MAX_AREA = 2500.0
# 短弧的最小长宽比：圆点状的东西方向没准头，投出来的票是散的。
_DEFAULT_ARC_MIN_ASPECT = 1.6
# 短弧的最大长度：长直边（机器外壳、纸边）的法向不指向任何圆心。
_DEFAULT_ARC_MAX_LEN = 70.0
# 法向投票取几个峰值当候选圆心，以及峰值之间至少隔多远。
_DEFAULT_SEED_TOP = 6
_DEFAULT_SEED_SEP_PX = 40.0
# 两路结果合并时，圆心差小于此值视为同一个靶。
_DEFAULT_MERGE_TOL_PX = 20.0
# 合并时两个半径相差不超过此值（像素）算同一圈。
#
# 这里**不能**用 ``same_radius_ratio``：那是给闭合轮廓那一路去重用的，相对差
# 0.12 在半径 90 上就是 11px，足以把相邻两圈真环并成一圈。实测这张靶纸的环在
# 55 / 61 / 68 / 79 / 90 / 101，相邻两圈只差 6~11px，用相对差会直接把最外圈
# （101）并进 90.9 里，最外圈半径就报小了——尺度会跟着偏 10%。
_DEFAULT_MERGE_RADIUS_PX = 3.0
# 沿圆周采样多少个角度。
_DEFAULT_PROFILE_ANGLE = 120
# 采样时在半径方向上取几条线（±1.5px 内任一条是暗的就算暗）。
_PROFILE_BANDS = (-1.5, 0.0, 1.5)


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


# ---------- 二值化（两条路径共用） ----------


def _binary(img_bgr, cfg):
    """自适应阈值：靶的圆环是暗线，光照不均时全局阈值会漏掉一侧。

    两条检出路径共用这一份，省掉一次全图阈值。
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    block = int(cfg.get("threshold_block", 25)) | 1     # 必须为奇数
    c_val = float(cfg.get("threshold_c", 10))
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                 cv2.THRESH_BINARY_INV, block, c_val)


# ---------- 第一条路径：闭合轮廓 ----------


def _circles_from_binary(binary, cfg, search):
    """在二值图上找闭合轮廓，按圆度 / 充满度 / 半径范围筛出圆。"""
    r_lo, r_hi = float(search[0]), float(search[1])
    min_circ = float(cfg.get("min_circularity", _DEFAULT_MIN_CIRCULARITY))
    min_fill = float(cfg.get("min_fill", _DEFAULT_MIN_FILL))
    dedup_px = float(cfg.get("dedup_px", _DEFAULT_DEDUP_PX))

    contours, _ = cv2.findContours(binary, cv2.RETR_LIST,
                                   cv2.CHAIN_APPROX_NONE)
    found = []
    for cnt in contours:
        peri = cv2.arcLength(cnt, True)
        if peri <= 0:
            continue
        area = cv2.contourArea(cnt)
        if area <= 0:
            continue
        circularity = 4.0 * math.pi * area / (peri * peri)
        if circularity < min_circ:
            continue
        (x, y), r = cv2.minEnclosingCircle(cnt)
        if r <= 0 or not r_lo <= r <= r_hi:
            continue
        fill = area / (math.pi * r * r)
        if fill < min_fill:
            continue
        found.append((float(x), float(y), float(r)))

    # 去重：环带内外两条轮廓是同一个圆。按半径降序处理，保留先出现的（外边界，
    # 与真实半径更接近），半径或圆心接近的一律视为重复。
    found.sort(key=lambda c: -c[2])
    kept = []
    for x, y, r in found:
        if any(math.hypot(x - kx, y - ky) < dedup_px and abs(r - kr) < dedup_px
               for kx, ky, kr in kept):
            continue
        kept.append((x, y, r))
    return kept


def detect_circles(img_bgr, cfg=None, search_radius=None):
    """检出画面中所有圆，返回 ``[(x, y, r), ...]``（像素），按半径从大到小。

    ## 两道几何判据

    轮廓法会给出**每一圈的两条轮廓**（环带的内边界与外边界），所以同一个圆会
    出现两次，半径相差约等于线宽。不做处理会让「圈数」翻倍、把两圈的伪影也
    凑成「四圈真靶」。处理方式是最后按「圆心距 + 半径差」去重。

    区分圆与方/多边形靠**充满度**（轮廓面积 / 最小外接圆面积）而不是圆度：
    正方形的圆度是 4πA/P² = 4π·s²/(4s)² = π/4 ≈ 0.785，与透视压扁的椭圆
    （2:1 时为 0.84）几乎重叠，门限没法设；而充满度对正方形只有 2/π ≈ 0.64，
    对圆与椭圆都接近 1.0，判据干净。两条判据同时用：圆度挡细长弧段，充满度挡
    方形与多边形。

    cfg 可含 ``min_circularity``、``min_fill``、``threshold_block``、
    ``threshold_c``，以及 ``search_radius``（优先用参数传入的值）。
    """
    cfg = cfg or {}
    search = search_radius or cfg.get("search_radius")
    if not search:
        return []
    return _circles_from_binary(_binary(img_bgr, cfg), cfg, search)


def cluster_concentric(circles, tol_px=_DEFAULT_CLUSTER_TOL_PX, min_rings=2,
                       same_radius_ratio=_DEFAULT_SAME_RADIUS_RATIO):
    """把圆心相近的圆聚成一簇，每簇即一个同心圆靶。

    以**最外圈为种子**（外圈圆心估计最可靠），把圆心距种子 ``tol_px`` 内的圆
    归入该簇；簇内**不同半径**的个数即可见圈数（重复检出只增加计数、不增加
    圈数）；圈数不足 ``min_rings`` 的簇丢弃。

    靶心取半径加权均值：外圈像素多、圆心更准。
    """
    if not circles:
        return []

    pts = [(float(x), float(y), float(r)) for x, y, r in circles]
    assigned = [False] * len(pts)
    out = []

    for seed in sorted(range(len(pts)), key=lambda i: -pts[i][2]):
        if assigned[seed]:
            continue
        sx, sy, _sr = pts[seed]
        members = [j for j, (x, y, _r) in enumerate(pts)
                   if math.hypot(x - sx, y - sy) <= tol_px]

        radii = []
        for j in members:
            rj = pts[j][2]
            if all(abs(rj - have) / max(rj, have, 1e-9) > same_radius_ratio
                   for have in radii):
                radii.append(rj)
        if len(radii) < min_rings:
            continue

        wsum = sum(pts[j][2] for j in members)
        mx = sum(pts[j][0] * pts[j][2] for j in members) / wsum
        my = sum(pts[j][1] * pts[j][2] for j in members) / wsum
        r_max = max(pts[j][2] for j in members)
        for j in members:
            assigned[j] = True
        out.append(TargetObs((mx, my), r_max, len(radii)))

    out.sort(key=lambda t: -t.radius_px)
    return out


# ---------- 第二条路径：虚线环 ----------


def _ring_arcs(binary, cfg):
    """二值图上的短弧：``[(cx, cy, theta)]``，theta 是弧的切向（主轴方向）。

    只留「细长」的小轮廓：圆点状的东西没有可靠方向，长直边的法向不指向任何
    圆心，两种都会把票投散。
    """
    min_area = float(cfg.get("arc_min_area", _DEFAULT_ARC_MIN_AREA))
    max_area = float(cfg.get("arc_max_area", _DEFAULT_ARC_MAX_AREA))
    min_aspect = float(cfg.get("arc_min_aspect", _DEFAULT_ARC_MIN_ASPECT))
    max_len = float(cfg.get("arc_max_len", _DEFAULT_ARC_MAX_LEN))

    contours, _ = cv2.findContours(binary, cv2.RETR_LIST,
                                   cv2.CHAIN_APPROX_NONE)
    out = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if not min_area <= area <= max_area:
            continue
        (_cx, _cy), (w, h), ang = cv2.minAreaRect(cnt)
        long_, short_ = max(w, h), min(w, h)
        if short_ <= 0 or long_ / short_ < min_aspect or long_ > max_len:
            continue
        m = cv2.moments(cnt)
        if m["m00"] <= 0:
            continue
        # minAreaRect 的角度是长边方向；w < h 时长边是另一边，差 90°
        theta = math.radians(ang if w >= h else ang + 90.0)
        out.append((m["m10"] / m["m00"], m["m01"] / m["m00"], theta))
    return out


def _vote_centers(arcs, shape, r_max, blur=9):
    """每段短弧沿自己的法向整条线投票，返回票数图。

    同一个靶的所有环共用一个圆心，所以不需要知道半径——每段弧的票都会经过
    那个圆心，叠加起来就是峰值。
    """
    h, w = shape
    if not arcs:
        return np.zeros((h, w), np.float32)
    d = np.arange(0.0, float(r_max), 1.0)
    idx = []
    for cx, cy, theta in arcs:
        nx, ny = -math.sin(theta), math.cos(theta)
        for sgn in (1.0, -1.0):
            px = cx + sgn * d * nx
            py = cy + sgn * d * ny
            ok = (px >= 0) & (px < w - 1) & (py >= 0) & (py < h - 1)
            idx.append((py[ok].astype(np.int32) * w
                        + px[ok].astype(np.int32)).astype(np.int64))
    if not idx:
        return np.zeros((h, w), np.float32)
    flat = np.concatenate(idx)
    acc = np.bincount(flat, minlength=h * w).astype(np.float32).reshape(h, w)
    return cv2.GaussianBlur(acc, (blur, blur), 0) if blur else acc


def _peak_centers(acc, top, min_sep, rel=0.35):
    """票数图上的峰值，``[(x, y, 票数)]``，彼此至少隔 ``min_sep``。

    先按「最大票数的 rel 倍」筛掉绝大多数像素再排序：整幅票数图有上百万个
    像素，全量 ``argsort`` 单这一步就要 0.07 秒，而真正过线的只有几十个。
    """
    if not acc.size:
        return []
    peak = float(acc.max())
    if peak <= 0:
        return []
    ys, xs = np.where(acc >= peak * rel)
    if not ys.size:
        return []
    vals = acc[ys, xs]
    order = np.argsort(vals)[::-1]
    out = []
    for i in order:
        x, y, v = int(xs[i]), int(ys[i]), float(vals[i])
        if any(math.hypot(x - a, y - b) < min_sep for a, b, _v in out):
            continue
        out.append((x, y, v))
        if len(out) >= top:
            break
    return out


def _ring_profile(binary, cx, cy, radii, cos_a, sin_a):
    """沿圆周采样：每个半径上「暗」的占比。

    采样带宽 ±1.5px（三条线取最大值）：环线有粗细，只采正中一条会漏掉偏出去的
    那部分。
    """
    h, w = binary.shape
    best = np.zeros((len(radii), len(cos_a)), np.uint8)
    for off in _PROFILE_BANDS:
        rr = radii[:, None] + off
        xs = np.round(cx + rr * cos_a[None, :]).astype(np.int32)
        ys = np.round(cy + rr * sin_a[None, :]).astype(np.int32)
        ok = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        val = binary[np.clip(ys, 0, h - 1), np.clip(xs, 0, w - 1)]
        best = np.maximum(best, np.where(ok, val, 0))
    return best.mean(axis=1) / 255.0


def _rings_from_profile(prof, radii, min_dark, min_drop):
    """剖面上的峰即一圈；峰两侧 ±2~6px 必须明显是白的。

    「两侧要是白的」这一条是挡住纸面纹理的关键：纹理在剖面上到处都亮，只有
    真正的环线才会在两侧掉下去。
    """
    out = []
    n = len(prof)
    for i in range(7, n - 7):
        if prof[i] < min_dark:
            continue
        if not (prof[i] >= prof[i - 1] and prof[i] > prof[i + 1]):
            continue
        left = prof[i - 6:i - 1].min()
        right = prof[i + 2:i + 7].min()
        if prof[i] - left < min_drop or prof[i] - right < min_drop:
            continue
        out.append((float(radii[i]), float(prof[i])))
    merged = []
    for r, d in sorted(out, key=lambda t: -t[1]):
        if all(abs(r - a) > 3.0 for a, _b in merged):
            merged.append((r, d))
    return sorted(merged, key=lambda t: -t[0])


def _refine_center(binary, cx, cy, radii, cos_a, sin_a, step=2.0, rounds=5):
    """在候选点附近爬山，把圆心收紧到亚像素。

    评分用「最亮的六个半径之和」：圆心越准，各圈的暗占比越高。
    """
    def score(x, y):
        prof = _ring_profile(binary, x, y, radii, cos_a, sin_a)
        return float(np.sort(prof)[-6:].sum())

    best = score(cx, cy)
    for _ in range(rounds):
        moved = False
        for dy in (-step, 0.0, step):
            for dx in (-step, 0.0, step):
                if dx == 0.0 and dy == 0.0:
                    continue
                v = score(cx + dx, cy + dy)
                if v > best:
                    best, cx, cy, moved = v, cx + dx, cy + dy, True
        if not moved:
            break
        step = max(1.0, step / 2.0)
    return cx, cy


def detect_dashed_targets(img_bgr, cfg=None, search_radius=None):
    """虚线环那一路：返回一个 ``TargetObs`` 列表（像素域）。

    不要求任何一圈是闭合的，所以能认出印成虚线的环。半径范围用
    ``search_radius``，圈数门限用 ``min_rings``，与闭合轮廓那一路同一套口径。

    cfg 可含 ``dashed`` 之外的所有虚线环参数：``min_dark``、``min_drop``、
    ``arc_min_area``、``arc_max_area``、``arc_min_aspect``、``arc_max_len``、
    ``seed_top``、``seed_sep_px``。
    """
    cfg = cfg or {}
    search = search_radius or cfg.get("search_radius")
    if not search:
        return []
    r_lo, r_hi = float(search[0]), float(search[1])
    if r_hi <= r_lo:
        return []

    binary = _binary(img_bgr, cfg)
    arcs = _ring_arcs(binary, cfg)
    if not arcs:
        return []

    n_ang = int(cfg.get("profile_angle", _DEFAULT_PROFILE_ANGLE))
    ang = np.linspace(0, 2 * np.pi, n_ang, endpoint=False)
    cos_a, sin_a = np.cos(ang), np.sin(ang)
    radii_fine = np.arange(r_lo, r_hi + 1e-6, 1.0)
    radii_coarse = np.arange(r_lo, r_hi + 1e-6, 2.0)

    acc = _vote_centers(arcs, binary.shape, r_max=r_hi + 10.0)
    seeds = [(float(x), float(y)) for x, y, _v in _peak_centers(
        acc, int(cfg.get("seed_top", _DEFAULT_SEED_TOP)),
        float(cfg.get("seed_sep_px", _DEFAULT_SEED_SEP_PX)))]

    min_dark = float(cfg.get("min_dark", _DEFAULT_MIN_DARK))
    min_drop = float(cfg.get("min_drop", _DEFAULT_MIN_DROP))
    min_rings = int(cfg.get("min_rings", 2))

    out = []
    for sx, sy in seeds:
        cx, cy = _refine_center(binary, sx, sy, radii_coarse, cos_a, sin_a)
        rings = _rings_from_profile(
            _ring_profile(binary, cx, cy, radii_fine, cos_a, sin_a),
            radii_fine, min_dark, min_drop)
        if len(rings) >= min_rings:
            out.append({"center": (cx, cy), "radii": [r for r, _d in rings]})
    return _merge_target_dicts([], out, cfg)


def _merge_target_dicts(closed, dashed, cfg):
    """把两路的靶按圆心合并，环半径取并集。

    ``closed`` 是 ``cluster_concentric`` 的 ``TargetObs``，``dashed`` 是
    ``{"center": ..., "radii": [...]}``。半径相差不超过 ``merge_radius_px``
    的算同一圈，不重复计。
    """
    tol = float(cfg.get("merge_tol_px", _DEFAULT_MERGE_TOL_PX))
    r_tol = float(cfg.get("merge_radius_px", _DEFAULT_MERGE_RADIUS_PX))
    min_rings = int(cfg.get("min_rings", 2))

    merged = [{"center": (float(t.center[0]), float(t.center[1])),
               "radii": [float(t.radius_px)]} for t in closed]
    for d in dashed:
        hit = None
        for m in merged:
            if math.hypot(m["center"][0] - d["center"][0],
                          m["center"][1] - d["center"][1]) <= tol:
                hit = m
                break
        if hit is None:
            merged.append({"center": (float(d["center"][0]),
                                      float(d["center"][1])),
                           "radii": [float(r) for r in d["radii"]]})
            continue
        for r in d["radii"]:
            if all(abs(r - a) > r_tol for a in hit["radii"]):
                hit["radii"].append(float(r))
        hit["radii"].sort(reverse=True)

    out = [TargetObs(m["center"], max(m["radii"]), len(m["radii"]))
           for m in merged if len(m["radii"]) >= min_rings]
    out.sort(key=lambda t: -t.radius_px)
    return out


def detect_targets(img_bgr, cfg=None, search_radius=None):
    """一步完成「检出所有圆 + 聚成同心圆靶」。

    cfg 可含 ``cluster_tol_px``、``min_rings``、``search_radius``、
    ``min_circularity``。``search_radius`` 参数优先于 cfg 内的同名项。

    ``target.dashed`` 打开时再跑一遍虚线环那一路，两路结果按圆心合并。默认关闭：
    实线靶不需要它，开了只是多花一份时间（1600×1300 的画面上约 0.1 秒）。
    """
    cfg = cfg or {}
    search = search_radius or cfg.get("search_radius")
    if not search:
        return []

    binary = _binary(img_bgr, cfg)
    circles = _circles_from_binary(binary, cfg, search)
    closed = cluster_concentric(
        circles,
        tol_px=float(cfg.get("cluster_tol_px", _DEFAULT_CLUSTER_TOL_PX)),
        min_rings=int(cfg.get("min_rings", 2)),
        same_radius_ratio=float(cfg.get("same_radius_ratio",
                                        _DEFAULT_SAME_RADIUS_RATIO)))
    if not bool(cfg.get("dashed", _DEFAULT_DASHED)):
        return closed

    # 虚线环那一路也拿闭合轮廓的圆心当种子：那一路的圆心本来就准，
    # 而它的环常常是闭合的、在投票里几乎不出声。
    arcs = _ring_arcs(binary, cfg)
    if not arcs:
        return closed
    n_ang = int(cfg.get("profile_angle", _DEFAULT_PROFILE_ANGLE))
    ang = np.linspace(0, 2 * np.pi, n_ang, endpoint=False)
    cos_a, sin_a = np.cos(ang), np.sin(ang)
    r_lo, r_hi = float(search[0]), float(search[1])
    radii_fine = np.arange(r_lo, r_hi + 1e-6, 1.0)
    radii_coarse = np.arange(r_lo, r_hi + 1e-6, 2.0)
    min_dark = float(cfg.get("min_dark", _DEFAULT_MIN_DARK))
    min_drop = float(cfg.get("min_drop", _DEFAULT_MIN_DROP))
    min_rings = int(cfg.get("min_rings", 2))

    seeds = [(float(t.center[0]), float(t.center[1])) for t in closed]
    sep = float(cfg.get("seed_sep_px", _DEFAULT_SEED_SEP_PX))
    for x, y, _v in _peak_centers(
            _vote_centers(arcs, binary.shape, r_max=r_hi + 10.0),
            int(cfg.get("seed_top", _DEFAULT_SEED_TOP)), sep):
        if all(math.hypot(x - a, y - b) > sep for a, b in seeds):
            seeds.append((float(x), float(y)))

    dashed = []
    for sx, sy in seeds:
        cx, cy = _refine_center(binary, sx, sy, radii_coarse, cos_a, sin_a)
        rings = _rings_from_profile(
            _ring_profile(binary, cx, cy, radii_fine, cos_a, sin_a),
            radii_fine, min_dark, min_drop)
        if len(rings) >= min_rings:
            dashed.append({"center": (cx, cy), "radii": [r for r, _d in rings]})

    return _merge_target_dicts(closed, dashed, cfg)


def pick_main(obs, center_px, min_rings=2):
    """从若干同心圆靶里挑出「主圆」：离画面中心最近的那个；没有就返回 None。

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
