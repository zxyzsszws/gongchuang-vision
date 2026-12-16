"""同心圆主圆检测：链式单路径（虚线环）、挑主圆、ROI 映射（像素域）。

现在只有一条路径：短弧法向投票找圆心，再沿圆周采样认环。实线闭合环的轮廓面积
远超 ``arc_max_area``，不会成为短弧，所以这条路径认不出实线靶——靶纸就是虚线的，
这是有意的取舍。
"""
import math

import cv2
import numpy as np

from src.algorithms.ring_detect import (Context, TargetObs, build_pipeline,
                                        detect_targets, pick_main)


def _dashed_ring_image(centers, radii=(55, 68, 79, 90, 101), size=(600, 900),
                       dash_px=16.0, gap_px=6.0, thickness=2, cy=300):
    """印成虚线的同心环靶：每一圈都是一段一段的短弧，没有一条是闭合的。

    弧长与缺口按**像素**给而不是按角度：同一个角度缺口在小半径上只有几个像素，
    阈值会把它连上，合成出来的就不是虚线了。
    """
    img = np.full((size[0], size[1], 3), 255, np.uint8)
    for cx in centers:
        for r in radii:
            step = 360.0 * (dash_px + gap_px) / (2 * math.pi * r)
            dash = 360.0 * dash_px / (2 * math.pi * r)
            a = 0.0
            while a < 360.0:
                cv2.ellipse(img, (int(cx), cy), (r, r), 0, a, a + dash,
                            (0, 0, 0), thickness)
                a += step
    return img


def _textured(img, n=20000, dot=2, seed=3):
    """在画面上撒一层细密的暗点，模拟靶纸的纹理。"""
    rng = np.random.default_rng(seed)
    out = img.copy()
    h, w = out.shape[:2]
    xs = rng.integers(0, w - dot, n)
    ys = rng.integers(0, h - dot, n)
    for dy in range(dot):
        for dx in range(dot):
            out[ys + dy, xs + dx] = (0, 0, 0)
    return out


_CFG = {"search_radius": [20, 130], "min_rings": 3}


# ---------- 检出 ----------

def test_detect_targets_needs_a_search_radius():
    """没有搜索半径时不做检出（避免在全图上以默认半径乱找）。"""
    img = _dashed_ring_image([200])
    assert detect_targets(img, {}) == []


def test_dashed_path_recovers_all_three_targets():
    img = _dashed_ring_image([200, 450, 700])
    out = detect_targets(img, _CFG)
    assert len(out) == 3, f"应检出三个靶，实际 {len(out)}"
    xs = sorted(round(t.center[0]) for t in out)
    assert all(abs(x - want) < 4 for x, want in zip(xs, (200, 450, 700)))
    assert all(abs(t.center[1] - 300) < 4 for t in out)
    assert all(t.ring_count >= 3 for t in out)


def test_outermost_ring_is_reported():
    """最外圈半径必须报出来——尺度靠它反算。

    认环时相邻两峰用绝对容差 ``ring_merge_px`` 判「同一圈」：用相对差会把 101
    并进 90.9，最外圈就报小了，尺度跟着偏 10%。
    """
    img = _dashed_ring_image([200, 450, 700])
    out = detect_targets(img, _CFG)
    assert all(abs(t.radius_px - 101) <= 3 for t in out), \
        [round(t.radius_px, 1) for t in out]


def test_min_rings_is_configurable():
    img = _dashed_ring_image([200, 450, 700])
    assert detect_targets(img, dict(_CFG, min_rings=5))
    assert detect_targets(img, dict(_CFG, min_rings=9)) == []


def test_paper_texture_does_not_become_a_target():
    """纸面纹理是成片的白点，剖面上到处都亮，不该被当成一圈一圈的环。"""
    img = _textured(_dashed_ring_image([200, 450, 700]))
    out = detect_targets(img, _CFG)
    assert out, "纹理不该把真靶也一起吃掉"
    for t in out:
        assert min(abs(t.center[0] - want) for want in (200, 450, 700)) < 6, \
            f"纹理堆出了假靶 {t.center}"
        assert abs(t.center[1] - 300) < 12


def test_pure_texture_yields_no_target():
    blank = np.full((600, 900, 3), 255, np.uint8)
    assert detect_targets(_textured(blank), _CFG) == []


def test_roi_results_are_mapped_back_to_full_image_coordinates():
    """ROI 内算出来的靶必须按偏移加回整图坐标，否则主流程拿到的是框内坐标。"""
    img = _dashed_ring_image([200, 450, 700])
    full = detect_targets(img, _CFG)
    roi_cfg = dict(_CFG, roi={"rect": [0.0, 0.25, 1.0, 0.5], "relative": True})
    cropped = detect_targets(img, roi_cfg)
    assert len(cropped) == len(full) == 3
    for a, b in zip(sorted(full, key=lambda t: t.center[0]),
                    sorted(cropped, key=lambda t: t.center[0])):
        assert abs(a.center[0] - b.center[0]) < 2
        assert abs(a.center[1] - b.center[1]) < 2


def test_roi_too_small_falls_back_to_the_full_image():
    img = _dashed_ring_image([200, 450, 700])
    cfg = dict(_CFG, roi={"rect": [0.0, 0.0, 0.01, 0.01], "relative": True})
    assert len(detect_targets(img, cfg)) == 3


# ---------- 链 ----------

def test_pipeline_is_a_chain_of_named_steps():
    chain = build_pipeline(_CFG)
    names = chain.describe().split(" | ")
    assert names[0] == "crop_roi" and names[-1] == "map_results_to_full_image"
    assert "extract_short_arcs" in names and "detect_rings" in names


def test_build_pipeline_needs_a_search_radius():
    import pytest
    with pytest.raises(ValueError):
        build_pipeline({})


def test_stepper_gets_one_view_per_step():
    """传了 stepper 就逐步出图；不传就是纯算法，主流程不会弹任何东西。"""

    class _Recorder:
        def __init__(self):
            self.titles = []
            self.plots = []

        def show(self, title, canvas, lines=(), window="ring_detect"):
            self.titles.append(title)

        def show_plot(self, title, canvas):
            self.plots.append(title)

    img = _dashed_ring_image([200, 450, 700])
    rec = _Recorder()
    ctx = Context(src=img, stepper=rec)
    build_pipeline(_CFG).invoke(ctx)
    assert len(rec.titles) >= len(ctx.timings) - 2
    assert "short arcs + normals" in rec.titles
    assert "profiles" in rec.plots
    assert len(ctx.targets_full) == 3
    assert all(isinstance(t, TargetObs) for t in ctx.targets_full)


# ---------- 挑主圆 ----------

def test_pick_main_prefers_the_one_nearest_the_centre():
    """主圆就是画面中心附近那个；边上的靶即使圈数更多也不该被选走。

    电控已经把臂伸到放置点上方，主圆必然靠近光轴，所以「离中心最近」比「圈数
    最多」更可靠：反光切断某一圈时圈数会变，但位置不会突然跳到画面上。
    """
    near = TargetObs((330.0, 245.0), 60.0, 3)
    far_more_rings = TargetObs((600.0, 100.0), 80.0, 6)
    assert pick_main([far_more_rings, near], (320.0, 240.0)) is near


def test_pick_main_breaks_ties_by_ring_count():
    """距离相同时取圈数多的：圈数多说明圆心更可靠。"""
    a = TargetObs((330.0, 240.0), 60.0, 2)
    b = TargetObs((310.0, 240.0), 60.0, 5)
    assert pick_main([a, b], (320.0, 240.0)) is b


def test_pick_main_returns_none_when_empty():
    assert pick_main([], (320.0, 240.0)) is None


def test_pick_main_skips_clusters_below_min_rings():
    """圈数不足的簇不算靶——它的圆心没有多圈约束，位置不可信。"""
    weak = TargetObs((321.0, 240.0), 30.0, 1)
    assert pick_main([weak], (320.0, 240.0)) is None
    assert pick_main([weak], (320.0, 240.0), min_rings=1) is weak


def test_detect_targets_result_feeds_pick_main():
    """端到端：合成图像 → 检出 → 挑中心那个，中心靶必须被选中。"""
    img = _dashed_ring_image([200, 450, 700])
    out = detect_targets(img, _CFG)
    main = pick_main(out, (450.0, 300.0))
    assert main is not None
    assert abs(main.center[0] - 450) < 4
    assert abs(main.radius_px - 101) <= 3, "外圈半径必须报出来，尺度靠它反算"
