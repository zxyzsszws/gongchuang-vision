"""转盘三个区域：「刚刚停止」判定与到位判据（纯函数）。

判定被拆成两道门：先必须看到转盘在转，再确认它静止。两道门都过了才按到位
判据检查三个区域。这里逐条测这两道门，以及三种到位判据各自的口径。
"""
import pytest

from src.algorithms.turntable import (DEFAULT_MAX_RUNNER_UP,
                                      DEFAULT_MIN_FRACTION,
                                      DEFAULT_MIN_INSIDE_RATIO,
                                      INCOMPLETE, OK, WAIT, CentroidPresence,
                                      ContainmentPresence, FractionPresence,
                                      TurntableJudge, make_judge, make_presence)
from src.algorithms.types import RegionReading, RegionSpec, TurntableFrame


def _regions(n=3):
    return tuple(RegionSpec(index=i + 1, center=(100.0 * (i + 1), 100.0),
                            radius=50.0) for i in range(n))


def _frame(t, colors, motion=0.0, fraction=0.8, runner_up=0.0,
           inside_ratio=1.0, centers=None):
    readings = []
    for i, color in enumerate(colors):
        center = (centers[i] if centers else _regions()[i].center)
        readings.append(RegionReading(index=i + 1, color=color,
                                      fraction=fraction if color else 0.0,
                                      runner_up=2 if runner_up else 0,
                                      runner_up_fraction=runner_up,
                                      blob_center=center,
                                      inside_ratio=inside_ratio if color else 0.0))
    return TurntableFrame(t=t, readings=tuple(readings), motion=motion)


def _judge(**kw):
    return TurntableJudge(_regions(), FractionPresence(), **kw)


# ---------- 门一：必须先看到它在转 ----------

def test_an_already_stopped_turntable_never_answers():
    """请求到达时转盘已经停着：这一次停止要舍弃，等它再转、再停。

    判定器没见过运动，所以再静多久都不算「刚刚停止」。这条不成立的话，电控
    拿到的是上一次停止的颜色，而它可能早就不作数了。
    """
    j = _judge(hold_s=0.2)
    for k in range(20):
        assert j.feed(_frame(k * 0.05, (1, 2, 3))).state == WAIT
    assert j.seen_motion is False


def test_motion_frame_arms_the_judge():
    j = _judge(hold_s=0.2)
    assert j.feed(_frame(0.0, (1, 2, 3), motion=3.0)).state == WAIT
    assert j.seen_motion is True


def test_reset_forgets_that_it_saw_motion():
    """同一个 FSM 复用同一个判定器：新请求必须从零开始。"""
    j = _judge(hold_s=0.2)
    j.feed(_frame(0.0, (1, 2, 3), motion=3.0))
    j.reset()
    assert j.seen_motion is False
    for k in range(10):
        assert j.feed(_frame(1.0 + k * 0.05, (1, 2, 3))).state == WAIT


# ---------- 门二：静止要保持够久 ----------

def test_answers_once_it_has_been_still_for_hold_s():
    j = _judge(hold_s=0.25)
    j.feed(_frame(0.00, (1, 2, 3), motion=3.0))
    assert j.feed(_frame(0.10, (1, 2, 3))).state == WAIT     # 计时起点
    assert j.feed(_frame(0.20, (1, 2, 3))).state == WAIT
    v = j.feed(_frame(0.36, (1, 2, 3)))
    assert v.state == OK
    assert v.colors == (1, 2, 3)


def test_never_answers_while_it_keeps_moving():
    j = _judge(hold_s=0.1)
    for k in range(30):
        assert j.feed(_frame(k * 0.05, (1, 2, 3), motion=3.0)).state == WAIT


def test_frame_diff_between_the_two_gates_does_not_start_the_clock():
    """回差：帧差落在两个门限之间时既不算「在转」也不算「静止」，不开始计时。

    没有回差的话，帧差在门限附近抖一下就会把计时清零，转盘停稳永远判不出来。
    """
    j = _judge(hold_s=0.2, motion_on=2.0, motion_off=1.0)
    j.feed(_frame(0.0, (1, 2, 3), motion=3.0))
    assert j.feed(_frame(0.1, (1, 2, 3), motion=1.5)).state == WAIT
    assert j.feed(_frame(0.2, (1, 2, 3), motion=1.5)).state == WAIT
    assert j.feed(_frame(0.5, (1, 2, 3), motion=1.5)).state == WAIT


def test_moving_again_restarts_the_clock():
    j = _judge(hold_s=0.25)
    j.feed(_frame(0.00, (1, 2, 3), motion=3.0))
    j.feed(_frame(0.10, (1, 2, 3)))          # 开始计时
    j.feed(_frame(0.20, (1, 2, 3), motion=3.0))   # 又转起来了
    assert j.feed(_frame(0.30, (1, 2, 3))).state == WAIT
    assert j.feed(_frame(0.60, (1, 2, 3))).state == OK


def test_changing_readings_restart_the_clock():
    """帧差停了但读数还在变：转盘在爬行，或者物料正进出区域。重新计时。"""
    j = _judge(hold_s=0.25)
    j.feed(_frame(0.00, (1, 2, 3), motion=3.0))
    j.feed(_frame(0.10, (1, 2, 3)))
    j.feed(_frame(0.20, (1, 2, 4)))          # 2 号区域换了颜色
    assert j.feed(_frame(0.30, (1, 2, 4))).state == WAIT
    assert j.feed(_frame(0.46, (1, 2, 4))).state == OK


# ---------- 三个区域都要成立 ----------

def test_empty_region_makes_the_whole_answer_not_ready():
    """停稳时某个区域空着：整帧回「没准备好」，绝不只报另外两个。"""
    j = _judge(hold_s=0.2)
    j.feed(_frame(0.0, (1, 0, 3), motion=3.0))
    j.feed(_frame(0.1, (1, 0, 3)))
    v = j.feed(_frame(0.4, (1, 0, 3)))
    assert v.state == INCOMPLETE
    assert v.missing == (2,)
    assert v.colors == ()


def test_all_three_regions_answered_in_order():
    j = _judge(hold_s=0.2)
    j.feed(_frame(0.0, (4, 5, 2), motion=3.0))
    j.feed(_frame(0.1, (4, 5, 2)))
    assert j.feed(_frame(0.4, (4, 5, 2))).colors == (4, 5, 2)


# ---------- 到位判据 ----------

def test_fraction_presence_needs_enough_of_one_colour():
    p = FractionPresence(min_fraction=0.25, max_runner_up=0.10)
    region = _regions()[0]
    assert p.ok(RegionReading(index=1, color=1, fraction=0.30), region)
    assert not p.ok(RegionReading(index=1, color=1, fraction=0.20), region)


def test_fraction_presence_rejects_two_colours_sharing_the_region():
    """两种颜色各占一块：物料正压在区域边界上，不能当成读数。"""
    p = FractionPresence()
    region = _regions()[0]
    reading = RegionReading(index=1, color=1, fraction=0.45,
                            runner_up=2, runner_up_fraction=0.40)
    assert not p.ok(reading, region)


def test_fraction_presence_rejects_unknown_colour():
    p = FractionPresence()
    assert not p.ok(RegionReading(index=1, color=0), _regions()[0])


def test_containment_presence_needs_the_blob_inside():
    p = ContainmentPresence()
    region = _regions()[0]
    inside = RegionReading(index=1, color=1, fraction=0.5, inside_ratio=0.98)
    outside = RegionReading(index=1, color=1, fraction=0.5, inside_ratio=0.60)
    assert p.ok(inside, region)
    assert not p.ok(outside, region)


def test_centroid_presence_only_looks_at_the_blob_centre():
    p = CentroidPresence()
    region = _regions()[0]                       # 圆心 (100, 100)，半径 50
    assert p.ok(RegionReading(index=1, color=1, fraction=0.1,
                              blob_center=(120.0, 100.0)), region)
    assert not p.ok(RegionReading(index=1, color=1, fraction=0.9,
                                  blob_center=(200.0, 100.0)), region)


def test_judge_uses_the_configured_presence():
    """判据可换：换成 containment 之后，占比够但没全进去就不成立。"""
    regions = _regions()
    j = TurntableJudge(regions, ContainmentPresence(), hold_s=0.2)
    j.feed(_frame(0.0, (1, 2, 3), motion=3.0, inside_ratio=0.5))
    j.feed(_frame(0.1, (1, 2, 3), inside_ratio=0.5))
    assert j.feed(_frame(0.4, (1, 2, 3), inside_ratio=0.5)).state == INCOMPLETE


# ---------- 工厂 ----------

def test_make_presence_defaults_to_fraction():
    p = make_presence({})
    assert isinstance(p, FractionPresence)
    assert p.min_fraction == pytest.approx(DEFAULT_MIN_FRACTION)
    assert p.max_runner_up == pytest.approx(DEFAULT_MAX_RUNNER_UP)


def test_make_presence_reads_parameters():
    p = make_presence({"presence": "fraction", "min_fraction": 0.4,
                       "max_runner_up": 0.05})
    assert (p.min_fraction, p.max_runner_up) == (0.4, 0.05)
    c = make_presence({"presence": "containment", "min_inside_ratio": 0.8})
    assert isinstance(c, ContainmentPresence)
    assert c.min_inside_ratio == 0.8
    assert make_presence({"presence": "centroid"}).name == "centroid"


def test_make_presence_rejects_unknown_name():
    """写错判据名必须早报错，而不是静默退回某个缺省值。"""
    with pytest.raises(ValueError, match="presence"):
        make_presence({"presence": "magic"})


def test_make_judge_reads_the_gates():
    j = make_judge({"motion_on": 4.0, "motion_off": 2.0, "hold_s": 0.5},
                   _regions())
    assert (j.motion_on, j.motion_off, j.hold_s) == (4.0, 2.0, 0.5)


def test_make_judge_rejects_gates_without_hysteresis():
    """motion_off 不小于 motion_on 就没有回差，帧差一抖就会一直判成在转。"""
    with pytest.raises(ValueError, match="motion_off"):
        make_judge({"motion_on": 1.0, "motion_off": 1.0}, _regions())


def test_default_inside_ratio_is_strict():
    assert DEFAULT_MIN_INSIDE_RATIO == pytest.approx(0.95)
