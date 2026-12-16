"""live 感知链路：相机帧 → 检测 → 三件测量结果。

感知层只做三件事：读码、量三个圆、量转盘三个区域里的颜色。它**不再解车身
位姿**，所以这里也不再需要场地图与位姿投影——直接渲染一张图，看能不能把该量
的量出来。

这一层最容易被「看起来能跑」掩盖的缺陷是坐标系与尺度：
- 圆的像素偏移若忘了换毫米，位姿会整体按 mm/px 缩小；
- 区域读数若把区域号与颜色对错位，电控会取错物料；
- 没有外参时若照常输出位姿，电控会拿到尺度全错的测量结果。

所以每条都用一个「偏移量已知」的合成图去反查，而不是只看函数不抛异常。
"""
import math

import cv2
import numpy as np

from src.algorithms.geometry import CameraCalib, Similarity
from src.devices.vision import VisionPerceive
from tests.conftest import repo_path

SCALE = 2.0      # 2mm/px：640×480 的画面覆盖 1280×960mm，够放主圆与转盘
CALIB = Similarity(scale=SCALE, rot_deg=0.0, tx=-320.0 * SCALE,
                   ty=-240.0 * SCALE)
FRAME_W, FRAME_H = 640, 480
CENTRE = (FRAME_W / 2.0, FRAME_H / 2.0)


def _cfg():
    import yaml
    with open(repo_path("config", "default.yaml"), encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["target"] = dict(cfg["target"], search_radius=[15, 90], min_rings=3)
    # 测试画面只有 640×480，把三个区域挪进画面里
    cfg["turntable"] = dict(cfg["turntable"], regions=[
        {"index": 1, "center": [120, 240], "radius": 40},
        {"index": 2, "center": [320, 240], "radius": 40},
        {"index": 3, "center": [520, 240], "radius": 40}])
    return cfg


class _ScriptedCamera:
    """按脚本逐帧返回图像（模拟连续帧流）。"""

    def __init__(self, frames):
        self._frames = list(frames)
        self._i = 0

    def read(self):
        if not self._frames:
            return False, None
        frame = self._frames[min(self._i, len(self._frames) - 1)]
        self._i += 1
        return True, frame


def _blank():
    return np.full((FRAME_H, FRAME_W, 3), 240, np.uint8)


def _draw_ring(img, center, radii=(30, 45, 60), thickness=2,
               dash_px=10.0, gap_px=5.0):
    """把同心环画成虚线。

    主圆检测现在只有「虚线环」这一条路径：实线闭合环的轮廓面积远超
    ``arc_max_area``，不会成为短弧，所以合成图必须画成虚线才检得出来。
    """
    cx, cy = int(round(center[0])), int(round(center[1]))
    for r in radii:
        step = 360.0 * (dash_px + gap_px) / (2 * math.pi * r)
        dash = 360.0 * dash_px / (2 * math.pi * r)
        a = 0.0
        while a < 360.0:
            cv2.ellipse(img, (cx, cy), (int(r), int(r)), 0, a, a + dash,
                        (0, 0, 0), thickness)
            a += step
    return img


def _perceive(img, calib=CALIB):
    return VisionPerceive(_ScriptedCamera([img]), _cfg(),
                          calib=CameraCalib(calib) if calib else None)


# ---------- 主圆 ----------

def test_ring_is_found_at_the_centre():
    """画面中心的同心圆必须被当成主圆，外圈半径要报出来（尺度靠它）。"""
    img = _draw_ring(_blank(), CENTRE)
    obs = _perceive(img).ring()
    assert obs is not None
    assert abs(obs.center[0] - CENTRE[0]) < 3
    assert abs(obs.center[1] - CENTRE[1]) < 3
    assert abs(obs.radius_px - 60) <= 4
    assert obs.ring_count >= 3


def test_ring_picks_the_one_nearest_the_optical_axis():
    """画面上另有一个更大的靶时，仍要挑中心那个：电控已经把它伸到光轴附近了。"""
    img = _blank()
    _draw_ring(img, (120, 120), radii=(40, 60, 80))
    _draw_ring(img, CENTRE)
    obs = _perceive(img).ring()
    assert obs is not None
    assert abs(obs.center[0] - CENTRE[0]) < 6


def test_empty_frame_has_no_ring():
    assert _perceive(_blank()).ring() is None


def test_lone_circle_is_not_a_ring():
    """单圈无法与反光伪影区分，不能当成主圆——那会把 d 与 α 算到一张纸的边上。"""
    img = _blank()
    cv2.circle(img, (320, 240), 50, (0, 0, 0), 2)
    assert _perceive(img).ring() is None


def test_ring_offset_direction_is_preserved():
    """主圆偏在画面右侧时，检出到的圆心也必须偏右（符号不能反）。"""
    img = _draw_ring(_blank(), (CENTRE[0] + 80, CENTRE[1] - 40))
    obs = _perceive(img).ring()
    assert obs is not None
    assert obs.center[0] > CENTRE[0] + 60
    assert obs.center[1] < CENTRE[1] - 20


# ---------- 尺度 ----------

def test_mm_per_px_comes_from_the_calibration():
    per = _perceive(_blank())
    assert per.mm_per_px == SCALE


def test_mm_per_px_is_none_without_calibration():
    """没有外参时**不许**编一个尺度出来。

    凭空取 1.0mm/px 会让毫米坐标大小全错，而形状与方向都正常——电控照着挪会
    越挪越偏，且不报错。任务 2 已经整条路都在像素域，不依赖它；任务 3 缺了
    ``focal_px`` 才真的答不出来。
    """
    per = _perceive(_blank(), calib=None)
    assert per.mm_per_px is None


def test_frame_size_is_reported():
    """像素偏移要相对画面中心算，所以这一层必须能报出画面尺寸。"""
    assert _perceive(_blank()).frame_size() == (FRAME_W, FRAME_H)


# ---------- 转盘三个区域 ----------

def _three_materials(img=None):
    """在三个区域里各画一个物料：红、蓝、绿。"""
    img = _blank() if img is None else img
    cv2.circle(img, (120, 240), 25, (0, 0, 255), -1)     # 区域 1：红
    cv2.circle(img, (320, 240), 25, (255, 0, 0), -1)     # 区域 2：蓝
    cv2.circle(img, (520, 240), 25, (0, 255, 0), -1)     # 区域 3：绿
    return img


def test_turntable_reports_each_region_colour():
    """三个区域各报各的颜色，顺序就是区域号。"""
    per = _perceive(_three_materials())
    readings, motion = per.turntable()
    assert [r.index for r in readings] == [1, 2, 3]
    assert [r.color for r in readings] == [1, 3, 4]
    assert motion == 0.0, "第一帧没有上一帧可比"


def test_turntable_reports_zero_for_an_empty_region():
    """区域里没有物料是正常状态，报 0（没认出来），不是 None。"""
    img = _blank()
    cv2.circle(img, (320, 240), 25, (255, 0, 0), -1)
    readings, _motion = _perceive(img).turntable()
    assert readings[0].color == 0 and readings[2].color == 0
    assert readings[1].color == 3


def test_turntable_returns_none_without_a_frame():
    per = VisionPerceive(_ScriptedCamera([]), _cfg(), calib=CameraCalib(CALIB))
    assert per.turntable() is None


def test_motion_grows_when_the_picture_changes():
    """帧差是「画面变没变」，与颜色分割无关：换一张图它就变大。"""
    first = _three_materials()
    second = _three_materials()
    cv2.circle(second, (320, 120), 40, (0, 255, 255), -1)   # 多一块东西
    per = VisionPerceive(_ScriptedCamera([first, second]), _cfg(),
                         calib=CameraCalib(CALIB))
    _r0, m0 = per.turntable()
    _r1, m1 = per.turntable()
    assert m0 == 0.0
    assert m1 > m0


def test_repeating_the_same_frame_does_not_look_like_motion():
    """相机没给出新帧时不能把帧差算成 0 再当成「静止」——那等于白捡一次停止。"""
    img = _three_materials()
    per = VisionPerceive(_ScriptedCamera([img]), _cfg(),
                         calib=CameraCalib(CALIB))
    _r0, m0 = per.turntable()
    _r1, m1 = per.turntable()
    assert m1 == m0


def test_turntable_no_longer_needs_extrinsics():
    """任务 2 整条路都在像素域：没有外参也照常给读数。

    区域是画面上的固定圆，颜色判定只看圆里的像素，与尺度无关。
    """
    per = _perceive(_three_materials(), calib=None)
    assert per.has_extrinsics() is False
    readings, _motion = per.turntable()
    assert [r.color for r in readings] == [1, 3, 4]


def test_regions_come_from_the_config():
    per = _perceive(_blank())
    assert [r.index for r in per.regions] == [1, 2, 3]
    assert per.regions[0].center == (120.0, 240.0)
    assert per.regions[0].radius == 40.0


# ---------- 装配 ----------

def test_vision_perceive_exposes_the_three_keys():
    per = _perceive(_blank())
    for key in ("qr", "turntable", "ring"):
        assert callable(per[key]), f"perceive 缺少可调用键 {key}"


def test_old_pose_keys_are_gone():
    """旧的位姿通道已下架；任务 3 现在要的是「全部同心圆靶」这一条。"""
    per = _perceive(_blank())
    for dead in ("pose", "region", "arm_target", "solutions"):
        assert not hasattr(per, dead), f"感知层仍暴露 {dead}"
    assert callable(per.targets), "任务 3 要三个圆，必须能从感知层拿到全部靶"


def test_multi_camera_routes_qr_to_second_camera():
    """qr_index 生效：扫码走第二台相机，主圆识别走主摄。"""
    from src.devices.camera import MultiCamera

    main = _ScriptedCamera([np.zeros((4, 4, 3), np.uint8)])
    qr = _ScriptedCamera([np.full((4, 4, 3), 7, np.uint8)])
    cam = MultiCamera(main, qr)
    ok, frame = cam.read()
    assert ok and frame.max() == 0          # 主摄
    ok, frame = cam.qr_read()
    assert ok and frame.max() == 7          # 扫码相机


def test_multi_camera_falls_back_to_main():
    from src.devices.camera import MultiCamera

    main = _ScriptedCamera([np.full((4, 4, 3), 3, np.uint8)])
    cam = MultiCamera(main, None)
    ok, frame = cam.qr_read()
    assert ok and frame.max() == 3
