"""三圆位姿解算测试（纯函数层）。

任务 3 现在认三个共线圆定出 circle sys，再解出 body 原点在其中的 (x, y) 与 yaw。
这里测的是几处不这么做就会悄悄错的地方：

- 半径过滤：预测半径之外的圆必须舍去，否则会把靶纸上的圆环当成目标；
- 共线与间距：三圆必须同时满足，否则画面里随便三个圆都能凑出一个「位姿」；
- 180° 歧义：三圆绕中间圆转半圈后与原来一样，必须取 |yaw| 小的那个解；
- 尺度自洽：实测尺度与 高度/焦距 差太多说明 h 或 f 填错了，不能硬算；
- 朝向：X = 画面左、Y = 画面下、Z = 朝上，四个坐标系一致，符号不能反。
"""
import math

import pytest

from src.algorithms.circle_pose import (CirclePose, filter_by_radius,
                                       format_trace, predict_radius_px,
                                       solve_circle_pose)
from src.algorithms.ring_detect import TargetObs
from src.core.protocol import ST_NOT_READY, ST_OK, ST_UNSOLVABLE

FRAME = (640, 480)
F = 600.0          # focal_px
R = 60.0           # 圆外圈半径 mm
S = 200.0          # 相邻圆心距 mm
H = 600.0          # 相机离地高度 mm


def _three(origin=(0.0, 0.0), yaw_deg=0.0, spacing=S, radius_px=60.0):
    """按「中间圆 + 连线方向」摆三个圆（body 口径：X 画面左、Y 画面下）。"""
    cx, cy = FRAME[0] / 2.0, FRAME[1] / 2.0
    th = math.radians(yaw_deg)
    ax, ay = math.cos(th), math.sin(th)
    out = []
    for sign in (1.0, 0.0, -1.0):
        x = origin[0] + sign * spacing * ax
        y = origin[1] + sign * spacing * ay
        out.append(TargetObs((cx - x, cy + y), radius_px, 4))
    return out


def _solve(targets, **kw):
    args = dict(r_mm=R, spacing_mm=S, focal_px=F, camera_height_mm=H,
                arm_l_mm=600.0, diff=(0.0, 0.0, 0.0))
    args.update(kw)
    return solve_circle_pose(targets, FRAME, **args)


# ---------- 预测半径与过滤 ----------

def test_predict_radius_is_f_times_r_over_h():
    assert predict_radius_px(60.0, 600.0, 600.0) == pytest.approx(60.0)
    assert predict_radius_px(60.0, 600.0, 1200.0) == pytest.approx(30.0)


@pytest.mark.parametrize("bad", [
    {"r_mm": 0.0}, {"focal_px": 0.0}, {"camera_height_mm": 0.0},
    {"camera_height_mm": -1.0},
])
def test_predict_radius_rejects_non_positive(bad):
    args = {"r_mm": R, "focal_px": F, "camera_height_mm": H}
    args.update(bad)
    with pytest.raises(ValueError):
        predict_radius_px(**args)


def test_filter_keeps_only_radii_near_the_prediction():
    rpx = 60.0
    targets = [TargetObs((0, 0), r, 3) for r in (40.0, 55.0, 60.0, 66.0, 90.0)]
    kept = filter_by_radius(targets, rpx, 0.15)
    assert [t.radius_px for t in kept] == [55.0, 60.0, 66.0]


# ---------- 正解 ----------

def test_horizontal_centres_at_the_optical_axis_give_zero_yaw():
    pose = _solve(_three())
    assert pose.status == ST_OK
    assert abs(pose.yaw_deg) < 1e-6
    assert pose.cam_in_circle == pytest.approx((0.0, 0.0), abs=1e-6)
    # 相机在 machine 原点的 -Y 方向 l 处，所以 body 原点在相机的 +Y 方向 l
    assert pose.x_mm == pytest.approx(0.0, abs=1e-6)
    assert pose.y_mm == pytest.approx(600.0, abs=1e-6)


def test_yaw_is_measured_counterclockwise_from_screen_left():
    assert _solve(_three(yaw_deg=10.0)).yaw_deg == pytest.approx(10.0, abs=1e-6)
    assert _solve(_three(yaw_deg=-25.0)).yaw_deg == pytest.approx(-25.0, abs=1e-6)


def test_ambiguous_pose_picks_the_smaller_absolute_yaw():
    """170° 与 -10° 是同一组圆的两个候选解，必须取 |yaw| 小的。"""
    pose = _solve(_three(yaw_deg=170.0))
    assert pose.status == ST_OK
    assert pose.yaw_deg == pytest.approx(-10.0, abs=1e-6)


def test_offset_origin_shifts_the_camera_position():
    """中间圆偏在画面左 120mm、下 80mm 时，相机就在 circle 的 (-120, -80)。

    相机在中间圆的画面右侧（X 为负）与画面上方（Y 为负）。
    """
    pose = _solve(_three(origin=(120.0, 80.0)))
    assert pose.cam_in_circle == pytest.approx((-120.0, -80.0), abs=1e-6)
    assert pose.x_mm == pytest.approx(-120.0, abs=1e-6)
    assert pose.y_mm == pytest.approx(600.0 - 80.0, abs=1e-6)


def test_machine_offset_is_subtracted_after_rotation():
    pose = _solve(_three(yaw_deg=30.0), diff=(30.0, 40.0, 0.0), arm_l_mm=600.0)
    assert pose.status == ST_OK
    th = math.radians(pose.yaw_deg)
    dx, dy = 30.0, 40.0 - 600.0
    want = (dx * math.cos(th) + dy * math.sin(th),
            -dx * math.sin(th) + dy * math.cos(th))
    assert pose.x_mm == pytest.approx(-want[0], abs=1e-6)
    assert pose.y_mm == pytest.approx(-want[1], abs=1e-6)


# ---------- 失败路径 ----------

def test_no_frame_reports_not_ready():
    pose = _solve(_three(), camera_height_mm=H)
    pose = solve_circle_pose(_three(), None, r_mm=R, spacing_mm=S, focal_px=F,
                             camera_height_mm=H, arm_l_mm=600.0)
    assert pose.status == ST_NOT_READY


def test_fewer_than_three_circles_reports_not_ready():
    pose = _solve(_three()[:2])
    assert pose.status == ST_NOT_READY
    assert "不足 3 个" in pose.detail["why"]


def test_wrong_radius_reports_not_ready():
    """半径离预测值太远的圆会被过滤掉，剩下不足三个。"""
    pose = _solve(_three(radius_px=90.0))
    assert pose.status == ST_NOT_READY


def test_scale_mismatch_reports_not_ready():
    """实测尺度与 高度/焦距 对不上：h 或 focal_px 填错了，不能硬算。"""
    pose = _solve(_three(radius_px=60.0), r_mm=70.0)
    assert pose.status == ST_NOT_READY
    assert "focal_px" in pose.detail["why"]


def test_wrong_spacing_reports_unsolvable():
    pose = _solve(_three(spacing=260.0))
    assert pose.status == ST_UNSOLVABLE
    assert pose.x_mm == 0.0 and pose.y_mm == 0.0 and pose.yaw_deg == 0.0


def test_non_collinear_circles_report_unsolvable():
    targets = _three()
    # 把中间那个圆挪离连线
    mid = targets[1]
    targets[1] = TargetObs((mid.center[0], mid.center[1] + 40.0),
                           mid.radius_px, mid.ring_count)
    pose = _solve(targets)
    assert pose.status == ST_UNSOLVABLE


def test_failed_pose_never_carries_a_guess():
    pose = _solve(_three()[:1])
    assert isinstance(pose, CirclePose)
    assert (pose.x_mm, pose.y_mm, pose.yaw_deg) == (0.0, 0.0, 0.0)
    assert not pose.ok


def test_extra_noise_circles_are_ignored():
    """多出来的圆（半径不对的）不影响选出那三个。"""
    targets = _three() + [TargetObs((100.0, 100.0), 20.0, 3),
                          TargetObs((500.0, 400.0), 110.0, 3)]
    pose = _solve(targets)
    assert pose.status == ST_OK
    assert abs(pose.yaw_deg) < 1e-6


# ---------- 过程可见（--trace） ----------

def test_trace_records_every_stage():
    pose = _solve(_three())
    stages = [st.stage for st in pose.trace]
    assert stages == ["detect", "radius", "scale", "triple", "yaw", "body",
                      "result"]
    assert all(st.ok for st in pose.trace)


def test_trace_stops_at_the_failing_stage():
    """没认齐三个圆时，过程停在 radius 那一步，后面几步不该凭空出现。"""
    pose = _solve(_three()[:2])
    assert [st.stage for st in pose.trace] == ["detect", "radius", "result"]
    assert pose.trace[-1].ok is False


def test_judged_marks_kept_and_dropped_with_a_reason():
    targets = _three() + [TargetObs((60.0, 60.0), 20.0, 3)]
    pose = _solve(targets)
    assert pose.status == ST_OK
    judged = {id(t): (kept, why) for t, kept, why in pose.judged}
    assert len(judged) == 4
    kept = [k for k, _w in judged.values()]
    assert kept.count(True) == 3 and kept.count(False) == 1
    dropped = [why for _k, why in judged.values() if why]
    assert dropped and "不在" in dropped[0]


def test_format_trace_is_readable_and_ascii_safe():
    """Windows 控制台是 GBK：过程里的符号必须能被它编码，否则一开 --trace 就崩。"""
    pose = _solve(_three())
    text = format_trace(pose, 3)
    assert "第 3 轮" in text
    for stage in ("检出", "预测半径", "实测尺度", "候选组合", "原点 O", "body"):
        assert stage in text, f"过程里缺 {stage}"
    text.encode("gbk")            # 编码不了就抛 UnicodeEncodeError
    assert "[OK]" in text and "keep" in text


def test_format_trace_of_a_failure_names_the_reason():
    text = format_trace(_solve(_three(radius_px=90.0)))
    assert "[NG]" in text
    assert "ST_NOT_READY" in text


def test_body_px_points_back_at_the_body_origin():
    """body_px 是给叠加图画标记用的：body 原点在画面里应当在 circle 原点附近。

    中间圆正落在光轴上、diff 全 0 时，body 原点 = 相机光轴 + (0, l)，也就是
    画面中心下方 l 个像素。
    """
    pose = _solve(_three())
    assert pose.body_px == pytest.approx((320.0, 240.0 + 600.0), abs=1e-6)


def test_trace_does_not_change_the_result():
    """记录过程只是把中间量留下，判定一个字都不能改。"""
    pose = _solve(_three(yaw_deg=10.0))
    assert pose.trace and pose.judged
    # 解析值：D = (0, -l) 转进 circle 口径后是 (-l·sin, -l·cos)，body = -D
    th = math.radians(10.0)
    want = (600.0 * math.sin(th), 600.0 * math.cos(th))
    assert pose.x_mm == pytest.approx(want[0], abs=1e-6)
    assert pose.y_mm == pytest.approx(want[1], abs=1e-6)
    assert pose.yaw_deg == pytest.approx(10.0, abs=1e-6)
