"""按 HSV 颜色表分割画面。

两个入口，回答两个不同的问题：

- ``detect_colors``：整幅画面里有哪些色块（质心与面积）。只给调试叠加图用。
- ``measure_regions``：**某个圆里**各是什么颜色、占多少。任务 2 要的是这个——
  电控问的是「1、2、3 号区域此刻各是什么颜色」，不是「画面里有什么」。

## 颜色表可以给多个区间

红色在 OpenCV 的色相环上跨 0，物料的红又偏洋红（实测色相 165~179），所以一个
色号要允许两段区间。``hsv_table`` 的值既可以是单段 ``[[lo],[hi]]``，也可以是
多段 ``[[[lo],[hi]], [[lo],[hi]]]``，两种写法都认。
"""
import cv2
import numpy as np

from .types import Blob, RegionReading, RegionSpec


def iter_ranges(entry):
    """把颜色表的一项规整成「若干段 (lo, hi)」。单段与多段两种写法都认。"""
    if not entry:
        return []
    first = entry[0]
    if isinstance(first, (list, tuple)) and first and isinstance(first[0],
                                                                  (list, tuple)):
        return [(tuple(lo), tuple(hi)) for lo, hi in entry]
    return [(tuple(entry[0]), tuple(entry[1]))]


def color_mask(hsv, entry):
    """一个色号在整幅画面上的掩膜（多段区间取并集）。"""
    out = None
    for lo, hi in iter_ranges(entry):
        m = cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
        out = m if out is None else cv2.bitwise_or(out, m)
    return out


def detect_colors(img_bgr, hsv_table, min_area):
    """按 HSV 颜色表检测色块，返回面积 >= min_area 的 Blob 列表。

    hsv_table: {color_id: [[h_lo, s_lo, v_lo], [h_hi, s_hi, v_hi]]} 或多段写法。
    """
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    blobs = []
    for color_id, entry in hsv_table.items():
        mask = color_mask(hsv, entry)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        contours, *_ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                        cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            area = cv2.contourArea(c)
            if area >= min_area:
                m = cv2.moments(c)
                blobs.append(Blob(center=(m["m10"] / m["m00"],
                                          m["m01"] / m["m00"]),
                                  area=area, color=int(color_id)))
    return blobs


def measure_regions(img_bgr, regions, hsv_table, pad_ratio=1.5):
    """量每个区域里各是什么颜色。

    返回与 ``regions`` 等长、顺序相同的 ``RegionReading``：

    - ``color`` / ``fraction``：圆内占比最大的那个色号及其占整个圆面积的比例；
    - ``runner_up`` / ``runner_up_fraction``：第二名。判据用它挡「两种颜色各占
      一半」的情形——那种情况说明物料正压在区域边界上，不能当成读数；
    - ``blob_center`` / ``inside_ratio``：该色最大连通块的质心，以及它落在圆内
      的比例。给「整个物料都在圆里」那一类判据用。

    圆里什么都没认出来时 ``color`` 是 0：调用方必须据此判「不成立」，绝不能把
    0 当成一种颜色报出去。

    只在三个区域的外接矩形里做分割：整幅画面 6 个色号各扫一遍太慢，而区域之外
    的像素对读数没有任何贡献。
    """
    if not regions:
        return ()
    shape = img_bgr.shape
    pad = pad_ratio * max(float(r.radius) for r in regions)
    x0 = max(0, int(min(r.center[0] - r.radius for r in regions) - pad))
    y0 = max(0, int(min(r.center[1] - r.radius for r in regions) - pad))
    x1 = min(shape[1], int(max(r.center[0] + r.radius for r in regions) + pad) + 1)
    y1 = min(shape[0], int(max(r.center[1] + r.radius for r in regions) + pad) + 1)
    if x1 <= x0 or y1 <= y0:
        return tuple(RegionReading(index=r.index) for r in regions)

    crop = img_bgr[y0:y1, x0:x1]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    masks = {cid: color_mask(hsv, entry) for cid, entry in hsv_table.items()}

    out = []
    for region in regions:
        cx = int(round(region.center[0])) - x0
        cy = int(round(region.center[1])) - y0
        rad = max(1, int(round(region.radius)))
        # 每个区域只在自己的小窗口里算：连通块那一遍最贵，整幅裁剪图算三次太浪费
        wx0 = max(0, cx - rad - int(pad_ratio * rad))
        wy0 = max(0, cy - rad - int(pad_ratio * rad))
        wx1 = min(crop.shape[1], cx + rad + int(pad_ratio * rad) + 1)
        wy1 = min(crop.shape[0], cy + rad + int(pad_ratio * rad) + 1)
        if wx1 <= wx0 or wy1 <= wy0:
            out.append(RegionReading(index=region.index))
            continue
        win = (slice(wy0, wy1), slice(wx0, wx1))
        circle = np.zeros((wy1 - wy0, wx1 - wx0), np.uint8)
        cv2.circle(circle, (cx - wx0, cy - wy0), rad, 255, -1)
        area = float((circle > 0).sum())
        if area <= 0:
            out.append(RegionReading(index=region.index))
            continue

        best, best_f, second, second_f = 0, 0.0, 0, 0.0
        for cid, mask in masks.items():
            f = float(((mask[win] > 0) & (circle > 0)).sum()) / area
            if f > best_f:
                best, best_f, second, second_f = cid, f, best, best_f
            elif f > second_f:
                second, second_f = cid, f

        if best == 0 or best_f <= 0.0:
            out.append(RegionReading(index=region.index))
            continue

        # 该色在区域附近的连通块：取与圆相交最大的那一块，量它有多少落在圆内。
        # 用 bincount 一次数完所有连通块落在圆里的像素——逐块遍历的话，掩膜里
        # 几千个噪点块会让这一段慢到几百毫秒一帧。
        blob_mask = masks[best][win]
        n, labels, stats, cents = cv2.connectedComponentsWithStats(blob_mask, 8)
        if n <= 1:
            out.append(RegionReading(index=region.index, color=int(best),
                                     fraction=best_f, runner_up=int(second),
                                     runner_up_fraction=second_f))
            continue
        inside_counts = np.bincount(labels[circle > 0], minlength=n)
        inside_counts[0] = 0                       # 0 号是背景
        chosen = int(np.argmax(inside_counts))
        chosen_in = int(inside_counts[chosen])
        if chosen_in <= 0:
            out.append(RegionReading(index=region.index, color=int(best),
                                     fraction=best_f, runner_up=int(second),
                                     runner_up_fraction=second_f))
            continue
        total = float(stats[chosen, cv2.CC_STAT_AREA])
        out.append(RegionReading(
            index=region.index, color=int(best), fraction=best_f,
            runner_up=int(second), runner_up_fraction=second_f,
            blob_center=(float(cents[chosen][0]) + x0 + wx0,
                         float(cents[chosen][1]) + y0 + wy0),
            inside_ratio=(chosen_in / total) if total > 0 else 0.0))
    return tuple(out)


def region_specs(cfg):
    """把配置里的 ``turntable.regions`` 规整成 ``RegionSpec`` 列表（按区域号排）。"""
    out = []
    for i, item in enumerate(cfg or [], 1):
        if isinstance(item, dict):
            idx = int(item.get("index", i))
            center = tuple(item.get("center") or (0.0, 0.0))
            radius = float(item.get("radius", 0.0))
        else:                       # 简写：[x, y, r]
            idx = i
            center = (float(item[0]), float(item[1]))
            radius = float(item[2])
        if radius <= 0:
            raise ValueError(f"turntable.regions 第 {i} 项的半径必须为正")
        out.append(RegionSpec(index=idx, center=(float(center[0]),
                                                 float(center[1])),
                              radius=radius))
    return tuple(sorted(out, key=lambda r: r.index))
