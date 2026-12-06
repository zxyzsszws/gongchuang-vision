"""量尺标定工具（`tools/calibrate_measure.py`）的回归测试。

重点固定三件事：
1. 纯计算部分（尺度、focal_px、毫米偏移、HSV 建议）不依赖 I/O，可离线验证；
2. 非交互路径（--image + --from-points）能真正写出可被 `load_camera_calib` 读回的 yaml；
3. 写文件时**保留**原 yaml 里已有的 rot/平移，不把多点拟合的结果冲掉。
"""
import math

import pytest

from src.algorithms.geometry import load_camera_calib
from tools.calibrate_measure import (focal_px_from, hsv_advice, main,
                                     offset_mm, scale_from_span, span_px)


# ---------- 纯计算 ----------

def test_scale_from_span():
    # 120mm 对应 60px → 2mm/px
    assert abs(scale_from_span(60.0, 120.0) - 2.0) < 1e-12


def test_scale_rejects_bad_input():
    for span, known in ((0.0, 120.0), (-1.0, 120.0), (60.0, 0.0), (60.0, -5.0)):
        with pytest.raises(ValueError):
            scale_from_span(span, known)


def test_focal_px_from_is_inverse_of_scale():
    # 600mm 高、量得 1.5mm/px → focal = 400px
    f = focal_px_from(600.0, 1.5)
    assert abs(f - 400.0) < 1e-12
    # 回到尺度：scale = h / focal
    assert abs(600.0 / f - 1.5) < 1e-12


def test_focal_px_rejects_bad_input():
    for h, scale in ((0.0, 1.0), (-600.0, 1.0), (600.0, 0.0), (600.0, -1.0)):
        with pytest.raises(ValueError):
            focal_px_from(h, scale)


def test_scale_grows_linearly_with_height():
    """同一个镜头，高度翻倍则尺度翻倍——这正是「不能用固定 scale」的根源。"""
    f = 400.0
    assert abs((1200.0 / f) - 2 * (600.0 / f)) < 1e-12


def test_span_px():
    assert abs(span_px((0, 0), (3, 4)) - 5.0) < 1e-12
    assert abs(span_px((10, 10), (10, 10))) < 1e-12


def test_offset_mm_relative_to_centre():
    mx, my = offset_mm((340.0, 240.0), (320.0, 240.0), 1.5)
    assert abs(mx - 30.0) < 1e-12 and abs(my) < 1e-12


def test_hsv_advice_brackets_the_sample():
    lo, hi = hsv_advice(60, 180, 200)
    assert lo[0] <= 60 <= hi[0]
    assert lo[1] <= 180 and lo[2] <= 200
    assert hi[1] == 255 and hi[2] == 255


def test_hsv_advice_clamps_at_the_boundary():
    lo, hi = hsv_advice(3, 30, 30)
    assert lo[0] == 0, "跨过 0 时夹到边界，不折回"
    assert lo[1] == 0 and lo[2] == 0


# ---------- 非交互端到端 ----------

def _write_png(path, w=640, h=480):
    import cv2
    import numpy as np
    img = np.full((h, w, 3), 255, np.uint8)
    cv2.imwrite(str(path), img)


def test_cli_writes_calib_that_loads_and_scales(tmp_path):
    img = tmp_path / "frame.png"
    _write_png(img)
    out = tmp_path / "calib.yaml"
    # 两点相距 60px，对应 120mm → 2mm/px；h=600 → focal=300
    rc = main(["--image", str(img), "--known-mm", "120", "--height", "600",
               "--from-points", "200,240,260,240", "--out", str(out)])
    assert rc == 0

    calib = load_camera_calib(str(out))
    assert abs(calib.image_to_robot.scale - 2.0) < 1e-9
    assert abs(calib.focal_px - 300.0) < 1e-9


def test_cli_keeps_existing_rotation_and_translation(tmp_path):
    img = tmp_path / "frame.png"
    _write_png(img)
    out = tmp_path / "calib.yaml"
    out.write_text("image_to_robot: {scale_mm_per_px: 9.9, rot_deg: 90.0, "
                   "tx_mm: -100, ty_mm: 20}\n", encoding="utf-8")
    rc = main(["--image", str(img), "--known-mm", "120",
               "--from-points", "200,240,260,240", "--out", str(out)])
    assert rc == 0
    tr = load_camera_calib(str(out)).image_to_robot
    assert abs(tr.scale - 2.0) < 1e-9, "scale 应被本次测量覆盖"
    assert abs(tr.rot_deg - 90.0) < 1e-9, "rot_deg 该保留"
    assert abs(tr.tx - (-100.0)) < 1e-9 and abs(tr.ty - 20.0) < 1e-9


def test_cli_without_height_omits_focal_px(tmp_path):
    img = tmp_path / "frame.png"
    _write_png(img)
    out = tmp_path / "calib.yaml"
    rc = main(["--image", str(img), "--known-mm", "120",
               "--from-points", "200,240,260,240", "--out", str(out)])
    assert rc == 0
    assert load_camera_calib(str(out)).focal_px is None


def test_cli_rejects_missing_image(tmp_path):
    with pytest.raises(SystemExit):
        main(["--image", str(tmp_path / "nope.png"), "--known-mm", "120",
              "--from-points", "0,0,10,0", "--out", str(tmp_path / "x.yaml")])


def test_cli_rejects_degenerate_points(tmp_path):
    img = tmp_path / "frame.png"
    _write_png(img)
    with pytest.raises(SystemExit):
        main(["--image", str(img), "--known-mm", "120",
              "--from-points", "200,240,200,240", "--out", str(tmp_path / "x.yaml")])
