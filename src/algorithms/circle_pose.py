"""三圆位姿：三个共线圆 → 车身在 circle sys 里的 (x, y) 与 yaw（纯函数层）。

## 四个坐标系朝向完全相同

为了好理解、也好设参数，**所有坐标系都是同一套朝向**：

    X = 相机画面水平向左
    Y = 相机画面垂直向下
    Z = 垂直地面朝上（朝向相机）

于是 X × Y = Z，是标准右手系。四个坐标系两两之间只有平移，唯一的转角是
body ↔ circle 之间的 ``yaw``。

| 坐标系 | 原点 |
|---|---|
| camera | 相机光轴（画面中心） |
| machine | 臂转轴 |
| body | 地面上的点 |
| circle | 中间那个圆的圆心（地面上） |

## 为什么不需要 PnP

相机正对地面（不存在绕 x、y 的倾斜），三圆所在平面就是地面，与成像面平行。
**与光轴垂直的平面成像是一个相似变换**：统一尺度 + 一个转角 + 平移，没有透视
压缩。所以不需要解 PnP，也不需要主点以外的任何内参——``focal_px`` 一个数就够。

代价是 ``focal_px`` 的精度直接决定 x、y 的精度：尺度错了，位置整体按比例偏，
方向却完全正常，不会有任何报错。

## yaw 的定义

``yaw`` = circle 的 X 轴相对「画面水平向左」的夹角，**逆时针为正**。在画面里
逆时针就是「从左转向下」，所以：

    X_c = cos(yaw)·左 + sin(yaw)·下
    Y_c = cos(yaw)·下 + sin(yaw)·右

``yaw`` 同时就是车身绕地面法线（circle 的 Z 轴）的转角。

## 180° 歧义怎么消

三个圆共线、等距、等半径，这个图案绕中间圆转 180° 后和原来一模一样，画面里
分不出「左圆」和「右圆」。两个候选解的 yaw 相差 180°。纠正场景下误差不至于
大到让 yaw 翻过去，所以**取 |yaw| 小的那个**。

## 尺度用哪个

- 预测像素半径 ``rpx = f · r / H``（H 是相机离地高度）只用来**过滤**：半径落在
  ``[(1-thr)·rpx, (1+thr)·rpx]`` 之外的圆一律舍去。
- 真正的尺度用**实测半径**求：``mm/px = r / 实测半径（三圆平均）``。它跟被测物
  在同一张画面里，不依赖 h 报得准不准。
- ``H / f`` 只做**一致性校验**：两个尺度差太多说明 h 或 f 填错了，回
  ``ST_NOT_READY``，不拿一个自相矛盾的尺度去算位置。

## 相机到 body 原点的偏移

相机相对 machine 原点是 ``(0, -l, h)``（臂沿 -Y 伸出，h 沿 Z）。machine 原点相对
body 原点是 ``diff``。所以相机相对 body 原点（body 口径）是：

    D = (diff_x, diff_y - l, diff_z + h)

再把 D 从 body 口径转进 circle 口径，从相机位置里减掉，就是 body 原点的坐标。

## 过程可见

解算的每一步都记在 ``CirclePose.trace`` 里（检出 → 半径过滤 → 尺度校验 →
挑三圆 → 消歧 → 换算），``format_trace`` 把它写成人能读的多行文本，运行日志也
直接记录这些实测值与配置阈值。叠加图按 ``judged`` 把留下的圆画绿、舍去的画红，
并画出 circle sys 的 O / X / Y 与算出的 body 原点。**记录过程不改变任何判定**：
trace 只是把已有的中间量留下来，不参与任何分支。
"""
import math
from dataclasses import dataclass, field
from itertools import combinations

from ..core.protocol import ST_NOT_READY, ST_OK, ST_UNSOLVABLE

# 质量档 0~3，只进日志，不进协议（结果体里没有质量位域）。
GRADE_BAD, GRADE_MID, GRADE_GOOD, GRADE_BEST = 0, 1, 2, 3

# 候选圆上限：超过就不做全组合枚举，免得噪声圆一多就把帧时间吃掉。
MAX_CANDIDATES = 12
# 过程里最多列出多少组被淘汰的三圆组合——组合多了刷屏，反而看不清。
MAX_LISTED_COMBOS = 6


@dataclass(frozen=True)
class TraceStep:
    """解算过程中的一步。``ok`` 为假表示这一步就把整条路拦住了。"""

    stage: str                 # detect / radius / scale / triple / yaw / body / result
    ok: bool
    lines: tuple = ()          # 多行中文，终端直接打印


@dataclass(frozen=True)
class CirclePose:
    """一次三圆位姿解算的结果。

    ``status`` 取协议状态码；``x_mm`` / ``y_mm`` / ``yaw_deg`` 只在 ``ST_OK``
    时有意义，失败时一律 0——失败帧长度不变但正文不得使用。

    ``trace`` / ``judged`` / ``body_px`` 只为「看得见过程」存在，不参与任何判定。
    """

    x_mm: float = 0.0
    y_mm: float = 0.0
    yaw_deg: float = 0.0
    status: int = ST_OK
    grade: int = GRADE_GOOD
    # 诊断量，只进日志
    origin_px: tuple = (0.0, 0.0)
    mm_per_px: float = 0.0
    cam_in_circle: tuple = (0.0, 0.0)
    detail: dict = field(default_factory=dict)
    # 过程：每一步的文字，以及每个检出圆的取舍
    trace: tuple = ()
    judged: tuple = ()          # ((TargetObs, kept: bool, why: str), ...)
    body_px: tuple = None       # body 原点在画面里的像素位置；没解出来时为 None

    @property
    def ok(self) -> bool:
        return self.status == ST_OK


def predict_radius_px(r_mm, focal_px, camera_height_mm):
    """预测圆的像素半径 ``rpx = f · r / H``。参数非法时抛 ValueError。

    只用来做半径过滤：画面里的圆半径离这个值太远，就不是我们要的那三个圆。
    """
    r, f, h = float(r_mm), float(focal_px), float(camera_height_mm)
    if r <= 0.0:
        raise ValueError(f"圆半径必须为正，收到 {r}")
    if f <= 0.0:
        raise ValueError(f"焦距（像素）必须为正，收到 {f}")
    if h <= 0.0:
        raise ValueError(f"相机离地高度必须为正，收到 {h}")
    return f * r / h


def filter_by_radius(targets, radius_px, tol):
    """保留半径落在 ``[(1-tol)·rpx, (1+tol)·rpx]`` 内的圆。

    ``tol`` 是相对容差（0.15 = ±15%）。这一步挡掉的是「半径根本不对」的圆：
    靶纸上的圆环、转盘上的圆、被切掉一半的圆。
    """
    r0 = float(radius_px)
    lo, hi = (1.0 - tol) * r0, (1.0 + tol) * r0
    return [t for t in targets if lo <= float(t.radius_px) <= hi]


def _norm_deg(deg):
    """归一到 (-180, 180]。"""
    d = (float(deg) + 180.0) % 360.0 - 180.0
    return 180.0 if d == -180.0 else d


def _project(vec_mm, yaw_deg):
    """把 body 口径的毫米向量转进 circle 口径。

    body 口径与 circle 口径朝向相同，只差一个 yaw，所以就是一次旋转。
    """
    th = math.radians(yaw_deg)
    c, s = math.cos(th), math.sin(th)
    vx, vy = float(vec_mm[0]), float(vec_mm[1])
    return (vx * c + vy * s, -vx * s + vy * c)


def _unproject(vec_circle, yaw_deg):
    """``_project`` 的逆：circle 口径 → body 口径。"""
    th = math.radians(yaw_deg)
    c, s = math.cos(th), math.sin(th)
    vx, vy = float(vec_circle[0]), float(vec_circle[1])
    return (vx * c - vy * s, vx * s + vy * c)


def _fmt_target(t):
    return "(%.1f, %.1f) r=%.1f n=%d" % (t.center[0], t.center[1],
                                        t.radius_px, t.ring_count)


def _select_triple(cands, spacing_px, spacing_tol, collinear_tol_px):
    """从候选里挑一组「共线且相邻间距都等于 spacing_px」的三圆。

    返回 ``(best, rejected)``：``best`` 是 ``(a, mid, b, score)`` 或 ``None``；
    ``rejected`` 是每个被淘汰组合的 ``(三项, 原因)``，只给过程展示用。
    """
    best = None
    rejected = []
    for trio in combinations(cands, 3):
        pts = [t.center for t in trio]
        # 中间圆 = 到另外两个距离最接近的那一个
        d = [[math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1])
              for j in range(3)] for i in range(3)]
        mid_i = min(range(3), key=lambda i: abs(d[i][(i + 1) % 3]
                                                - d[i][(i + 2) % 3]))
        a_i, b_i = [i for i in range(3) if i != mid_i]
        adj = (d[mid_i][a_i], d[mid_i][b_i])
        outer = d[a_i][b_i]

        err_adj = max(abs(adj[0] - spacing_px), abs(adj[1] - spacing_px)) \
            / spacing_px
        err_outer = abs(outer - 2.0 * spacing_px) / (2.0 * spacing_px)
        if err_adj > spacing_tol or err_outer > spacing_tol:
            rejected.append((trio, "间距 %.1f/%.1f px（期望 %.1f，偏差 %.1f%%）"
                            % (adj[0], adj[1], spacing_px, err_adj * 100.0)))
            continue

        # 共线：中间圆到两侧连线的距离
        ax, ay = pts[a_i]
        bx, by = pts[b_i]
        mx, my = pts[mid_i]
        base = math.hypot(bx - ax, by - ay)
        if base <= 1e-9:
            rejected.append((trio, "三个圆几乎重合"))
            continue
        off = abs((bx - ax) * (ay - my) - (ax - mx) * (by - ay)) / base
        if off > collinear_tol_px:
            rejected.append((trio, "共线偏差 %.1f px（上限 %.1f）"
                            % (off, collinear_tol_px)))
            continue

        score = err_adj + err_outer + off / spacing_px
        if best is None or score < best[3]:
            best = (trio[a_i], trio[mid_i], trio[b_i], score)
    return best, rejected


def solve_circle_pose(targets, frame_size, *, r_mm, spacing_mm, focal_px,
                      camera_height_mm, arm_l_mm, diff=(0.0, 0.0, 0.0),
                      radius_tol=0.15, spacing_tol=0.10,
                      collinear_tol_px=6.0, scale_tol=0.15):
    """由画面里的同心圆靶解出 body 原点在 circle sys 里的 (x, y) 与 yaw。

    ``targets`` 是 ``ring_detect.TargetObs`` 列表；``frame_size`` 是 ``(w, h)``，
    画面中心即光轴落点。``diff`` 是 machine 原点相对 body 原点的偏移（body 口径）。

    失败时 ``x_mm`` / ``y_mm`` / ``yaw_deg`` 一律 0，``detail`` 里写明原因，
    现场看日志就能知道卡在哪一步。每一步的文字都记在 ``trace`` 里。
    """
    trace = []

    def step(stage, ok, *lines):
        trace.append(TraceStep(stage, ok, tuple(lines)))

    def fail(status, why, **extra):
        step("result", False, "→ %s：%s" % (
            {ST_OK: "ST_OK", ST_NOT_READY: "ST_NOT_READY",
             ST_UNSOLVABLE: "ST_UNSOLVABLE"}.get(status, status), why))
        return CirclePose(status=status, grade=GRADE_BAD,
                          detail={"why": why, **extra}, trace=tuple(trace),
                          judged=tuple(judged))

    targets = list(targets or ())
    judged = []
    step("detect", True, "检出 %d 个同心圆靶" % len(targets),
         *["  · %s" % _fmt_target(t) for t in targets[:MAX_LISTED_COMBOS]],
         *(["  · …另有 %d 个" % (len(targets) - MAX_LISTED_COMBOS)]
           if len(targets) > MAX_LISTED_COMBOS else []))

    if not frame_size:
        return fail(ST_NOT_READY, "没有画面")

    try:
        rpx_pred = predict_radius_px(r_mm, focal_px, camera_height_mm)
    except (TypeError, ValueError) as exc:
        return fail(ST_NOT_READY, f"算不出预测半径：{exc}")

    lo, hi = (1.0 - radius_tol) * rpx_pred, (1.0 + radius_tol) * rpx_pred
    for t in targets:
        kept = lo <= float(t.radius_px) <= hi
        judged.append((t, kept,
                       "" if kept else "半径 %.1f 不在 [%.1f, %.1f]"
                       % (t.radius_px, lo, hi)))
    cands = [t for t, kept, _why in judged if kept]
    step("radius", len(cands) >= 3,
         "预测半径 rpx = f·r/H = %.1f×%.1f/%.1f = %.2f px，容差 ±%.0f%% "
         "→ [%.2f, %.2f]" % (focal_px, r_mm, camera_height_mm, rpx_pred,
                             radius_tol * 100.0, lo, hi),
         "保留 %d 个，舍去 %d 个" % (len(cands), len(targets) - len(cands)),
         *["  %s %s%s" % ("keep" if kept else "drop", _fmt_target(t),
                          "" if kept else "  ← " + why)
           for t, kept, why in judged[:MAX_LISTED_COMBOS]])
    if len(cands) < 3:
        return fail(ST_NOT_READY, f"半径合格的圆只有 {len(cands)} 个，不足 3 个",
                    rpx_pred=round(rpx_pred, 3), seen=len(targets),
                    rpx_lo=round(lo, 3), rpx_hi=round(hi, 3),
                    radius_tol=radius_tol)

    if len(cands) > MAX_CANDIDATES:
        # 噪声圆太多：只留半径最接近预测值的那些，避免组合数爆炸
        cands = sorted(cands, key=lambda t: abs(t.radius_px - rpx_pred))
        cands = cands[:MAX_CANDIDATES]

    # 尺度用实测半径（三圆平均），不依赖 h 准不准
    k_meas = float(r_mm) / (sum(float(t.radius_px) for t in cands) / len(cands))
    k_height = float(camera_height_mm) / float(focal_px)
    scale_err = abs(k_meas / k_height - 1.0)
    step("scale", scale_err <= float(scale_tol),
         "实测尺度 k = r ÷ 平均实测半径 = %.1f ÷ %.2f = %.4f mm/px"
         % (r_mm, sum(float(t.radius_px) for t in cands) / len(cands), k_meas),
         "校验 H/f = %.1f ÷ %.1f = %.4f mm/px，偏差 %.2f%%（上限 %.0f%%）"
         % (camera_height_mm, focal_px, k_height, scale_err * 100.0,
            scale_tol * 100.0))
    if scale_err > float(scale_tol):
        return fail(ST_NOT_READY,
                    f"实测尺度 {k_meas:.4f} 与 高度/焦距 {k_height:.4f} "
                    f"相差 {scale_err:.1%}，h 或 focal_px 填错了",
                    k_meas=round(k_meas, 4), k_height=round(k_height, 4),
                    scale_err=round(scale_err, 4), scale_tol=scale_tol,
                    rpx_pred=round(rpx_pred, 3))

    spacing_px = float(spacing_mm) / k_meas
    picked, rejected = _select_triple(cands, spacing_px, float(spacing_tol),
                                      float(collinear_tol_px))
    lines = ["期望相邻间距 %.1f mm ÷ k = %.1f px；容差 %.0f%%，共线容差 %.1f px"
             % (spacing_mm, spacing_px, spacing_tol * 100.0, collinear_tol_px),
             "候选组合 %d 组" % (len(cands) * (len(cands) - 1)
                                * (len(cands) - 2) // 6)]
    lines += ["  drop %s | %s | %s  <- %s"
              % (_fmt_target(trio[0]), _fmt_target(trio[1]),
                 _fmt_target(trio[2]), why)
              for trio, why in rejected[:MAX_LISTED_COMBOS]]
    step("triple", picked is not None, *lines)
    if picked is None:
        return fail(ST_UNSOLVABLE,
                    f"没有一组三圆同时满足共线与间距 {spacing_mm}mm",
                    spacing_px=round(spacing_px, 2), candidates=len(cands),
                    spacing_tol=spacing_tol,
                    collinear_tol_px=collinear_tol_px,
                    rejected=[why for _trio, why in rejected[:MAX_LISTED_COMBOS]])
    a, mid, b, score = picked
    ax, ay = a.center
    bx, by = b.center
    mx, my = mid.center
    adj_a = math.hypot(ax - mx, ay - my)
    adj_b = math.hypot(bx - mx, by - my)
    outer = math.hypot(bx - ax, by - ay)
    base = outer
    collinear_off = (abs((bx - ax) * (ay - my) - (ax - mx) * (by - ay)) / base
                     if base > 1e-9 else 0.0)

    # 圆心取三圆平均？不行——中间圆才是原点，两侧只用来定方向。
    origin = (float(mid.center[0]), float(mid.center[1]))

    def yaw_of(target):
        du = float(target.center[0]) - origin[0]
        dv = float(target.center[1]) - origin[1]
        # X_c = (-cosθ, sinθ)，所以 θ = atan2(dv, -du)
        return _norm_deg(math.degrees(math.atan2(dv, -du)))

    yaw_a, yaw_b = yaw_of(a), yaw_of(b)
    yaw = yaw_a if abs(yaw_a) <= abs(yaw_b) else yaw_b
    step("yaw", True,
         "原点 O = 中间圆 %s" % _fmt_target(mid),
         "两个候选 yaw：%+.2f° 与 %+.2f°（相差 180°，图案绕 O 转半圈后相同）"
         % (yaw_a, yaw_b),
         "取 |yaw| 小的 → %+.2f°" % yaw)

    # 相机光轴落点（画面中心）在 circle sys 里的坐标。
    # 画面 u 朝右而 X 朝画面左，所以 X 分量要取反；v 朝下与 Y 同向。
    cu, cv = frame_size[0] / 2.0, frame_size[1] / 2.0
    to_cam_mm = (k_meas * (origin[0] - cu), k_meas * (cv - origin[1]))
    cam = _project(to_cam_mm, yaw)

    # 相机相对 body 原点（body 口径）：臂沿 -Y 伸出 l；Z 分量就是相机离地高度
    # H = h + diff_z（body 原点在地面上），它不参与平面坐标，这里只是写全。
    d_body = (float(diff[0]), float(diff[1]) - float(arm_l_mm),
              float(camera_height_mm))
    d_circle = _project(d_body[:2], yaw)

    x_mm = cam[0] - d_circle[0]
    y_mm = cam[1] - d_circle[1]

    # body 原点换回像素，给叠加图画标记用
    bx, by = _unproject((x_mm, y_mm), yaw)
    body_px = (origin[0] - bx / k_meas, origin[1] + by / k_meas)

    step("body", True,
         "相机光轴在 circle sys = (%.1f, %.1f) mm" % cam,
         "相机相对 body 原点 D（body 口径）= (%.1f, %.1f) mm"
         % (d_body[0], d_body[1]),
         "D 转进 circle 口径 = (%.1f, %.1f) mm" % d_circle,
         "body = cam - D = (%.1f, %.1f) mm" % (x_mm, y_mm))
    step("result", True, "→ ST_OK：x=%.1f mm，y=%.1f mm，yaw=%+.2f°"
         % (x_mm, y_mm, yaw))

    return CirclePose(
        x_mm=x_mm, y_mm=y_mm, yaw_deg=yaw, status=ST_OK, grade=GRADE_GOOD,
        origin_px=origin, mm_per_px=k_meas, cam_in_circle=cam,
        detail={
            "score": round(score, 4), "k_height": round(k_height, 4),
            "k_meas": round(k_meas, 4),
            "scale_err": round(scale_err, 4), "scale_tol": scale_tol,
            "rpx_pred": round(rpx_pred, 3),
            "rpx_lo": round(lo, 3), "rpx_hi": round(hi, 3),
            "spacing_px": round(spacing_px, 2),
            "spacing_adj_a_px": round(adj_a, 2),
            "spacing_adj_b_px": round(adj_b, 2),
            "spacing_outer_px": round(outer, 2),
            "spacing_tol": spacing_tol,
            "collinear_off_px": round(collinear_off, 2),
            "collinear_tol_px": collinear_tol_px,
        },
        trace=tuple(trace), judged=tuple(judged), body_px=body_px)


def format_trace(pose, index=None):
    """把 ``pose.trace`` 写成多行中文文本（纯函数，不碰链路）。

    ``index`` 是第几轮，终端里用来和结果行对号。
    """
    head = "── 三圆位姿解算过程" + ("" if index is None else "（第 %d 轮）" % index)
    out = [head]
    for st in pose.trace:
        mark = "[OK]" if st.ok else "[NG]"
        for i, line in enumerate(st.lines):
            out.append("%s %s" % (mark if i == 0 else "     ", line))
    return "\n".join(out)
