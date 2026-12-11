import cv2
import numpy as np
import yaml

from src.algorithms.color_detect import (detect_colors, iter_ranges,
                                         measure_regions, region_specs)
from src.algorithms.types import RegionSpec


def _cfg():
    return yaml.safe_load(open("config/default.yaml", encoding="utf-8"))["color"]


def _blank(h=480, w=640):
    return np.full((h, w, 3), 240, np.uint8)


def _regions():
    return (RegionSpec(index=1, center=(100.0, 100.0), radius=40.0),
            RegionSpec(index=2, center=(300.0, 100.0), radius=40.0),
            RegionSpec(index=3, center=(500.0, 100.0), radius=40.0))


# ---------- detect_colors ----------

def test_two_blobs():
    img = np.full((480, 640, 3), 128, np.uint8)
    cv2.rectangle(img, (50, 50), (130, 130), (0, 0, 255), -1)      # 红=BGR(0,0,255)
    cv2.rectangle(img, (300, 200), (400, 300), (255, 0, 0), -1)    # 蓝
    blobs = detect_colors(img, _cfg()["hsv_table"], _cfg()["min_area"])
    found = {b.color for b in blobs}
    assert 1 in found and 3 in found
    red = next(b for b in blobs if b.color == 1)
    assert abs(red.center[0] - 90) < 10 and abs(red.center[1] - 90) < 10


def test_small_noise_ignored():
    img = np.full((480, 480, 3), 128, np.uint8)
    cv2.rectangle(img, (10, 10), (20, 20), (0, 0, 255), -1)  # 面积 100 < min_area
    assert detect_colors(img, _cfg()["hsv_table"], _cfg()["min_area"]) == []


# ---------- 颜色表的多段写法 ----------

def test_iter_ranges_accepts_both_shapes():
    assert iter_ranges([[10, 20, 30], [40, 50, 60]]) == [((10, 20, 30),
                                                         (40, 50, 60))]
    assert iter_ranges([[[0, 1, 2], [3, 4, 5]],
                        [[6, 7, 8], [9, 10, 11]]]) == [
        ((0, 1, 2), (3, 4, 5)), ((6, 7, 8), (9, 10, 11))]
    assert iter_ranges(None) == []


def test_red_is_detected_on_both_sides_of_the_hue_wrap():
    """物料的红偏洋红（色相 165~179），不在 0~9 那一段里。"""
    table = _cfg()["hsv_table"]
    img = np.full((60, 60, 3), 240, np.uint8)
    img[10:50, 10:50] = cv2.cvtColor(np.uint8([[[173, 220, 200]]]),
                                     cv2.COLOR_HSV2BGR)[0, 0]
    assert any(b.color == 1
               for b in detect_colors(img, table, 100.0)), "洋红那一段没认出来"

    img2 = np.full((60, 60, 3), 240, np.uint8)
    img2[10:50, 10:50] = cv2.cvtColor(np.uint8([[[3, 220, 200]]]),
                                      cv2.COLOR_HSV2BGR)[0, 0]
    assert any(b.color == 1
               for b in detect_colors(img2, table, 100.0)), "色相 0 那一段没认出来"


# ---------- measure_regions ----------

def test_each_region_reports_its_own_colour():
    img = _blank()
    cv2.circle(img, (100, 100), 30, (0, 0, 255), -1)     # 区域 1：红
    cv2.circle(img, (300, 100), 30, (255, 0, 0), -1)     # 区域 2：蓝
    cv2.circle(img, (500, 100), 30, (0, 255, 0), -1)     # 区域 3：绿
    readings = measure_regions(img, _regions(), _cfg()["hsv_table"])
    assert [r.index for r in readings] == [1, 2, 3]
    assert [r.color for r in readings] == [1, 3, 4]
    assert all(r.fraction > 0.3 for r in readings)


def test_empty_region_reports_zero_not_a_guess():
    img = _blank()
    cv2.circle(img, (100, 100), 30, (0, 0, 255), -1)
    readings = measure_regions(img, _regions(), _cfg()["hsv_table"])
    assert readings[0].color == 1
    assert readings[1].color == 0 and readings[1].fraction == 0.0
    assert readings[2].color == 0


def test_runner_up_is_reported():
    """两种颜色各占半个圆时，第二名必须报出来，判据才挡得住。"""
    img = _blank()
    cv2.rectangle(img, (60, 60), (100, 140), (0, 0, 255), -1)    # 左半红
    cv2.rectangle(img, (100, 60), (140, 140), (255, 0, 0), -1)   # 右半蓝
    r = measure_regions(img, _regions()[:1], _cfg()["hsv_table"])[0]
    assert r.color in (1, 3)
    assert r.runner_up in (1, 3) and r.runner_up != r.color
    assert r.runner_up_fraction > 0.3


def test_inside_ratio_is_one_when_the_blob_is_fully_inside():
    img = _blank()
    cv2.circle(img, (100, 100), 30, (0, 0, 255), -1)     # 半径 30 < 区域 40
    r = measure_regions(img, _regions()[:1], _cfg()["hsv_table"])[0]
    assert r.inside_ratio == 1.0
    assert abs(r.blob_center[0] - 100.0) < 3
    assert abs(r.blob_center[1] - 100.0) < 3


def test_inside_ratio_drops_when_the_blob_sticks_out():
    """物料比区域大时，只有圆里那部分算「在圆内」。"""
    img = _blank()
    cv2.circle(img, (100, 100), 70, (0, 0, 255), -1)     # 半径 70 > 区域 40
    r = measure_regions(img, _regions()[:1], _cfg()["hsv_table"])[0]
    assert 0.2 < r.inside_ratio < 0.6


def test_measure_regions_without_regions_returns_empty():
    assert measure_regions(_blank(), (), _cfg()["hsv_table"]) == ()


# ---------- region_specs ----------

def test_region_specs_reads_dicts_and_sorts_by_index():
    specs = region_specs([{"index": 3, "center": [30, 40], "radius": 10},
                          {"index": 1, "center": [10, 20], "radius": 12}])
    assert [s.index for s in specs] == [1, 3]
    assert specs[0].center == (10.0, 20.0)
    assert specs[0].radius == 12.0


def test_region_specs_accepts_the_short_form():
    specs = region_specs([[10, 20, 30], [40, 50, 60]])
    assert [s.index for s in specs] == [1, 2]
    assert specs[1].center == (40.0, 50.0)


def test_region_specs_rejects_a_non_positive_radius():
    import pytest
    with pytest.raises(ValueError, match="半径"):
        region_specs([[10, 20, 0]])


def test_default_config_regions_are_three_and_ordered():
    cfg = yaml.safe_load(open("config/default.yaml", encoding="utf-8"))
    specs = region_specs(cfg["turntable"]["regions"])
    assert [s.index for s in specs] == [1, 2, 3]
    assert all(s.radius > 0 for s in specs)
