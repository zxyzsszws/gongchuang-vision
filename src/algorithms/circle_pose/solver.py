"""Step-by-step solver turning three collinear circles into body pose.

解算不收集多行 trace 文本；中间量只在真实日志里按需摘要记录
（由 ``PoseTask`` 通过 ``src.core.telemetry`` 输出到终端与 JSONL）。
"""
import math

from ...core.protocol import ST_NOT_READY, ST_OK, ST_UNSOLVABLE
from .model import (GRADE_BAD, GRADE_GOOD, MAX_CANDIDATES, CirclePose)
from .selection import _select_triple
from .transforms import _norm_deg, _project, _unproject, predict_radius_px


def solve_circle_pose(targets, frame_size, *, r_mm, spacing_mm, focal_px,
                      camera_height_mm, arm_l_mm, diff=(0.0, 0.0, 0.0),
                      radius_tol=0.15, spacing_tol=0.10,
                      collinear_tol_px=6.0, scale_tol=0.15,
                      fallback_radius_range=None):
    """由画面里的同心圆靶解出 body 原点在 circle sys 里的 (x, y) 与 yaw。

    ``targets`` 是 ``ring_detect.TargetObs`` 列表；``frame_size`` 是 ``(w, h)``，
    画面中心即光轴落点。``diff`` 是 machine 原点相对 body 原点的偏移（body 口径）。

    失败时 ``x_mm`` / ``y_mm`` / ``yaw_deg`` 一律 0，``detail`` 里写明原因，
    调用方把 ``detail`` / ``judged`` 摘要写进结构化日志。**记录过程不改变判定**。

    ``camera_height_mm <= 0`` 表示高度未知：跳过预测半径过滤、尺度一致性校验，
    用 ``fallback_radius_range``（或全部圆）作候选，用实测半径解算 x/y/yaw。
    """
    judged = []

    def fail(status, why, **extra):
        return CirclePose(status=status, grade=GRADE_BAD,
                          detail={"why": why, **extra},
                          judged=tuple(judged))

    targets = list(targets or ())
    if not frame_size:
        return fail(ST_NOT_READY, "没有画面")

    cam_h = float(camera_height_mm or 0.0)
    height_known = cam_h > 0.0
    rpx_pred = lo = hi = None
    if height_known:
        try:
            rpx_pred = predict_radius_px(r_mm, focal_px, cam_h)
        except (TypeError, ValueError) as exc:
            return fail(ST_NOT_READY, f"算不出预测半径：{exc}")
        lo, hi = (1.0 - radius_tol) * rpx_pred, (1.0 + radius_tol) * rpx_pred

    fallback_lo = fallback_hi = None
    if not height_known and fallback_radius_range:
        try:
            values = [float(v) for v in fallback_radius_range[:2]]
            if len(values) == 2 and min(values) > 0.0:
                fallback_lo, fallback_hi = sorted(values)
        except (TypeError, ValueError, IndexError):
            fallback_lo = fallback_hi = None

    for t in targets:
        radius = float(t.radius_px)
        if height_known:
            kept = lo <= radius <= hi
            why = "" if kept else "半径 %.1f 不在 [%.1f, %.1f]" % (
                radius, lo, hi)
        elif fallback_lo is not None:
            kept = fallback_lo <= radius <= fallback_hi
            why = "" if kept else "半径 %.1f 不在搜索范围 [%.1f, %.1f]" % (
                radius, fallback_lo, fallback_hi)
        else:
            kept, why = True, ""
        judged.append((t, kept, why))
    cands = [t for t, kept, _why in judged if kept]
    if len(cands) < 3:
        if height_known:
            return fail(ST_NOT_READY,
                        f"半径合格的圆只有 {len(cands)} 个，不足 3 个",
                        rpx_pred=round(rpx_pred, 3), seen=len(targets),
                        rpx_lo=round(lo, 3), rpx_hi=round(hi, 3),
                        radius_tol=radius_tol)
        return fail(ST_NOT_READY,
                    f"高度未知时合格圆只有 {len(cands)} 个，不足 3 个",
                    rpx_pred=None, seen=len(targets),
                    rpx_lo=fallback_lo, rpx_hi=fallback_hi,
                    radius_tol=radius_tol)

    if len(cands) > MAX_CANDIDATES:
        # 噪声圆太多：只留半径最接近预测值（或中位数）的那些，避免组合数爆炸
        if height_known:
            cands = sorted(cands, key=lambda t: abs(t.radius_px - rpx_pred))
        else:
            radii = sorted(float(t.radius_px) for t in cands)
            median = radii[len(radii) // 2]
            cands = sorted(cands, key=lambda t: abs(t.radius_px - median))
        cands = cands[:MAX_CANDIDATES]

    # 尺度用实测半径（三圆平均），不依赖 h 准不准
    mean_radius = sum(float(t.radius_px) for t in cands) / len(cands)
    k_meas = float(r_mm) / mean_radius
    k_height = scale_err = None
    if height_known:
        k_height = float(cam_h) / float(focal_px)
        scale_err = abs(k_meas / k_height - 1.0)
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
    if picked is None:
        return fail(ST_UNSOLVABLE,
                    f"没有一组三圆同时满足共线与间距 {spacing_mm}mm",
                    spacing_px=round(spacing_px, 2), candidates=len(cands),
                    spacing_tol=spacing_tol,
                    collinear_tol_px=collinear_tol_px,
                    rejected=[why for _trio, why in rejected[:6]])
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

    return CirclePose(
        x_mm=x_mm, y_mm=y_mm, yaw_deg=yaw, status=ST_OK, grade=GRADE_GOOD,
        origin_px=origin, mm_per_px=k_meas,
        detail={
            "score": round(score, 4),
            "height_known": height_known,
            "k_height": round(k_height, 4) if k_height is not None else None,
            "k_meas": round(k_meas, 4),
            "scale_err": (round(scale_err, 4)
                          if scale_err is not None else None),
            "scale_tol": scale_tol,
            "rpx_pred": (round(rpx_pred, 3)
                         if rpx_pred is not None else None),
            "rpx_lo": round(lo, 3) if lo is not None else None,
            "rpx_hi": round(hi, 3) if hi is not None else None,
            "rpx_mean": round(mean_radius, 3),
            "spacing_px": round(spacing_px, 2),
            "spacing_adj_a_px": round(adj_a, 2),
            "spacing_adj_b_px": round(adj_b, 2),
            "spacing_outer_px": round(outer, 2),
            "spacing_tol": spacing_tol,
            "collinear_off_px": round(collinear_off, 2),
            "collinear_tol_px": collinear_tol_px,
            "yaw_candidates": [round(yaw_a, 3), round(yaw_b, 3)],
        },
        judged=tuple(judged), body_px=body_px)
