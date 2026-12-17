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

解算的中间量（预测/实测半径、尺度偏差、间距、共线偏差、候选 yaw）只由调用方
摘要写进运行日志；不收集多行 trace 文本。叠加图按 ``judged`` 把留下的圆画绿、
舍去的画红，并画出 circle sys 的 O / X / Y 与算出的 body 原点。
**记录过程不改变任何判定**。
"""
from .model import (
    GRADE_BAD, GRADE_BEST, GRADE_GOOD, GRADE_MID,
    MAX_CANDIDATES, MAX_LISTED_COMBOS, CirclePose,
)
from .selection import _fmt_target, _select_triple
from .solver import solve_circle_pose
from .transforms import (
    _norm_deg, _project, _unproject, filter_by_radius, predict_radius_px,
)

__all__ = [
    "GRADE_BAD", "GRADE_MID", "GRADE_GOOD", "GRADE_BEST",
    "MAX_CANDIDATES", "MAX_LISTED_COMBOS",
    "CirclePose",
    "predict_radius_px", "filter_by_radius",
    "solve_circle_pose",
]
