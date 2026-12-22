"""Radius prediction and plane rotations for circle-pose solving."""
import math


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
