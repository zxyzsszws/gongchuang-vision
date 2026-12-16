"""live/replay 视觉感知：相机帧 → 检测 → 三件测量结果。

## 只做三件事

视觉不主动上报任何东西，也不解车身位姿。电控问什么就答什么：

| 任务码 | 要什么 | 这一层提供什么 |
|---|---|---|
| 1 | 扫码 | ``qr()`` |
| 2 | 转盘三个区域此刻的颜色 | ``turntable()``（三个区域的读数 + 帧差） |
| 3 | 车身位姿 | ``targets()``（画面里全部同心圆靶，像素域） |

## 任务 2 不需要毫米

三个区域是画在**画面**上的固定圆，颜色判定只看圆里的像素，所以任务 2 整条路
都在像素域，不再依赖相机外参。外参里真正起作用的只剩 ``focal_px``——任务 3
用它按相机高度预测圆的像素半径并校验尺度。

## 无外参时的行为

| 任务 | 无外参时 | 为什么 |
|---|---|---|
| 1 扫码 | 正常 | 扫码与尺度无关 |
| 2 转盘颜色 | 正常 | 区域是像素域的圆，不涉及尺度 |
| 3 车身位姿 | 回 `ST_NOT_READY` | 认三个圆要靠 `focal_px` 预测像素半径并校验尺度，没有它就无从下手 |

## 调试叠加图

``preview()`` 把这一层已经算过的帧与检出交出去，供 ``devices/debugview.py`` 组成
叠加数据（配了 ``--port`` 时推到网页，本地不弹窗口）。它与 ``ring`` / ``turntable`` 共用同一份
检出缓存，所以调参时看到的就是主流程判的那一份，不会各挑各的。

叠加图**只读不写**：画在帧的副本上。若画到原帧，绿圈会留在下一帧的输入里，被
当成真的同心圆检出，参数就越调越偏——这种错不会抛异常，只会让现场觉得「越调
越奇怪」。
"""
import time

import cv2
import numpy as np

from ..algorithms.color_detect import (detect_colors, measure_regions,
                                       region_specs)
from ..algorithms.ring_detect import detect_targets, pick_main

# 叠加图上「这个区域没在动」的位移门限（像素）。相位相关量出来的位移在静止时
# 是零点几像素的噪声，1px 以上才算真的动了。只给叠加图显示用，不参与任何判定。
OVERLAY_STILL_PX = 1.0


class VisionPerceive:
    """把相机帧包装成 FSM 需要的 ``qr / turntable / ring`` 三个可调用键。"""

    KEYS = ("qr", "turntable", "ring")

    def __init__(self, cam, cfg, calib=None, color_cfg=None):
        self._cam = cam
        self._cfg = cfg
        self._calib = calib
        self._color_cfg = color_cfg or (cfg.get("color") or {})
        self._frame = None
        self._frame_new = False
        self._targets_cache = None
        self._blobs_cache = None
        target_cfg = cfg.get("target") or {}
        self._target_cfg = target_cfg
        # 任务 2 的三个区域（像素域）与帧差用的缩小尺寸
        self._regions = region_specs((cfg.get("turntable") or {}).get("regions"))
        self._motion_roi = (cfg.get("turntable") or {}).get("motion_roi")
        self._prev_small = None
        self._last_motion = 0.0
        # 最近一次的区域读数：只为调试叠加图显示，不参与任何判定
        self.last_readings = ()
        # 最近一次解出的二维码文本：只为调试叠加图显示，不参与任何判定
        self.last_qr_text = None
        # 最近一次在叠加图那一帧上检出的二维码 (文本, 角点)：只为画框，不参与判定
        self.last_qr_boxes = ()
        # 叠加图专用：每个区域相对上一张叠加图帧的位移 (dx, dy) 与已经静止了多久
        self.overlay_shift = {}
        self.overlay_still_s = {}
        self._ov_prev_readings = None
        self._ov_still_since = {}

    # ---------- 帧与检出 ----------

    def _read(self):
        """取最新帧；新帧才让检测缓存失效（ring/turntable 共享一次检出）。"""
        ok, img = self._cam.read()
        if ok and img is not None:
            self._frame_new = img is not self._frame
            self._frame = img
            self._targets_cache = None
            self._blobs_cache = None
        return self._frame

    def _read_qr(self):
        """扫码相机的最新帧；没有独立扫码相机时回落到主摄。

        不碰主摄的检出缓存：两路画面不能混着算，否则同心圆与色块会对着一张根本
        不是主摄的画面检出。
        """
        reader = getattr(self._cam, "qr_read", None)
        if reader is None:
            return self._read()
        ok, img = reader()
        return img if ok and img is not None else None

    @property
    def has_qr_camera(self) -> bool:
        """是否配了独立的扫码相机（``camera.qr_index`` 与主摄不同）。"""
        return getattr(self._cam, "qr_read", None) is not None

    @property
    def qr_from_main(self) -> bool:
        """最近一次读扫码相机是不是回落到主摄（没配，或那一帧没读到）。"""
        return bool(getattr(self._cam, "qr_from_main", False))

    @property
    def qr_boxes(self):
        """叠加图那一帧上检出的二维码 ``[(文本, 角点 (N,2)), ...]``。"""
        return self.last_qr_boxes

    def _detect(self):
        img = self._read()
        if img is None:
            return []
        if self._targets_cache is None:
            self._targets_cache = detect_targets(img, self._target_cfg)
        return self._targets_cache

    def _detect_blobs(self):
        img = self._read()
        if img is None:
            return []
        if self._blobs_cache is None:
            self._blobs_cache = detect_colors(
                img,
                self._color_cfg.get("hsv_table") or {},
                float(self._color_cfg.get("min_area", 200.0)))
        return self._blobs_cache

    @property
    def mm_per_px(self):
        """像素 → 毫米的**标定**尺度；没有外参时返回 ``None``。

        任务 3 的尺度来自三个圆的实测半径（见 ``circle_pose``），不用这个值；
        任务 2 已经整条路都在像素域，也不依赖它。它现在只给调试叠加图与
        标定工具用。

        没有外参时返回 ``None`` 而不是 1.0：凭空假设的尺度会让毫米坐标大小全错，
        而形状与方向都正常——电控照着挪会越挪越偏，且不报错。调用方据此回
        「没准备好」，比发一个看着正常的错数安全得多。
        """
        if self._calib is None:
            return None
        scale = getattr(self._calib.image_to_robot, "scale", None)
        if scale is None or float(scale) <= 0:
            return None
        return float(scale)

    @property
    def focal_px(self):
        """焦距换算到像素后的值；没有标定时返回 ``None``。

        任务 3 在量不到主圆外圈时用它按相机高度换算尺度（``mm/px = h / focal_px``）。
        它只跟镜头与分辨率有关，与相机高度无关，所以标定一次即可长期使用——
        这正是「报高度比报尺度好」的地方：电控只需报一个装上去就在变的量，视觉
        这边把不变量标定下来。
        """
        if self._calib is None:
            return None
        return getattr(self._calib, "focal_px", None)

    def frame_size(self):
        """画面尺寸 ``(w, h)``；还没读到帧时返回 None。"""
        img = self._read()
        if img is None:
            return None
        return (int(img.shape[1]), int(img.shape[0]))

    # ---------- FSM 接口 ----------

    def qr(self):
        from ..algorithms.qr_decode import decode_qr
        # 扫码走独立相机（若装配了 MultiCamera），否则回落主摄
        reader = getattr(self._cam, "qr_read", None)
        ok, img = reader() if reader is not None else self._cam.read()
        if not ok or img is None:
            return None
        model_dir = (self._cfg.get("camera") or {}).get("qr_model_dir")
        text = decode_qr(img, model_dir)
        self.last_qr_text = text      # 供调试叠加图显示，不影响返回值
        return text

    def has_extrinsics(self) -> bool:
        return self._calib is not None

    @property
    def regions(self):
        """任务 2 的三个区域（像素域）。叠加图照着画的就是这一份。"""
        return self._regions

    def targets(self):
        """画面里**全部**同心圆靶（像素域观测），按外圈半径从大到小。

        任务 3 要的是三个共线圆，所以这里不做「挑主圆」，把候选全交给
        ``circle_pose`` 去筛半径、验共线与间距。
        """
        return list(self._detect())

    def ring(self):
        """画面里**离中心最近**的那个同心圆（主圆），像素域观测；没有返回 None。

        只给调试叠加图与旧日志用：任务 3 已经改成认三个圆，不再依赖「挑一个」。
        """
        obs = self._detect()
        if not obs:
            return None
        size = self.frame_size()
        if size is None:
            return None
        center_px = (size[0] / 2.0, size[1] / 2.0)
        return pick_main(obs, center_px,
                         min_rings=int(self._target_cfg.get("min_rings", 2)))

    def turntable(self):
        """转盘那一帧：三个区域此刻的读数 + 这一帧相对上一帧的帧差。

        返回 ``(readings, motion)``；相机没帧时返回 ``None``。

        **不需要毫米尺度**：区域是画在画面上的固定圆，颜色判定只看圆里的像素，
        所以任务 2 不再依赖相机外参——没有外参也能答。

        帧差只看画面变没变，与颜色分割无关：认不出某个物料的颜色时，它照样
        知道转盘在不在转。``turntable.motion_roi`` 配了 ``[x1, y1, x2, y2]``
        就只算那块区域（转盘），把机械臂之类的无关运动排除在外。
        """
        img = self._read()
        if img is None:
            return None
        readings = measure_regions(img, self._regions,
                                   self._color_cfg.get("hsv_table") or {})
        self.last_readings = readings      # 只给叠加图显示，不影响返回值
        return readings, self._motion(img)

    def _motion(self, img):
        """这一帧相对上一帧的平均绝对差（灰度、缩小后算，省时间）。

        相机没给出新帧时返回上一次的帧差：把「同一帧重复读」当成 0 会让转盘
        看起来一直停着，等于白捡一个停止事件。
        """
        if not self._frame_new:
            return self._last_motion
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        roi = self._motion_roi
        if roi:
            x1, y1, x2, y2 = (int(v) for v in roi)
            gray = gray[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
        if gray.size == 0:
            return self._last_motion
        small = cv2.resize(gray, (400, 325), interpolation=cv2.INTER_AREA)
        if self._prev_small is None or self._prev_small.shape != small.shape:
            self._prev_small = small
            self._last_motion = 0.0
            return 0.0
        diff = float(cv2.absdiff(small, self._prev_small).mean())
        self._prev_small = small
        self._last_motion = diff
        return diff

    def _track_overlay_motion(self, readings):
        """每个区域相对**上一张叠加图帧**动了多少像素、已经静止了多久。

        只给调试叠加图看，**不参与任何判定**：任务 2 的「刚刚停止」由 ``turntable``
        的帧差门判。这里量的是物料本身在画面上挪了多少，现场能一眼看出「到底是
        没动，还是动了但没到门限」。

        位移取该区域主导色最大连通块的质心差——比在区域里做相位相关可靠：区域
        里大部分是静止的卡座和背景，相位相关会锁在不动的那部分上，物料动它也报 0。
        只有前后两帧认出的**同一个色号**、且都真的量到了连通块时才给位移；颜色变
        了说明有东西经过，按「动过」处理并重新计时。
        """
        now = time.monotonic()
        prev = self._ov_prev_readings or {}
        self._ov_prev_readings = {r.index: r for r in readings}
        shift, still = {}, {}
        for r in readings:
            p = prev.get(r.index)
            d = None
            if (p is not None and r.color > 0 and p.color == r.color
                    and r.inside_ratio > 0 and p.inside_ratio > 0):
                d = (float(r.blob_center[0] - p.blob_center[0]),
                     float(r.blob_center[1] - p.blob_center[1]))
            shift[r.index] = d
            if d is None:
                # 量不出来（第一帧、颜色变了、区域里没物料）：如实留空，不猜
                still[r.index] = None
                self._ov_still_since.pop(r.index, None)
                continue
            if float(np.hypot(d[0], d[1])) >= OVERLAY_STILL_PX:
                self._ov_still_since[r.index] = now
            else:
                self._ov_still_since.setdefault(r.index, now)
            still[r.index] = now - self._ov_still_since[r.index]
        self.overlay_shift, self.overlay_still_s = shift, still

    def __getitem__(self, key):
        return getattr(self, key)

    # ---------- 调试叠加图 ----------

    def preview(self, with_targets=True, with_blobs=True, source="main"):
        """给调试叠加图取一帧：``(画面, 同心圆靶列表, 原始色块)``。

        与 ``ring`` / ``turntable`` 共用同一份检出缓存，所以**同一帧**只算一次：
        主流程刚算完的那一帧可以直接画出来，反过来叠加图算过的也不会白算。

        ``with_targets=False`` 时**不跑同心圆检出**、返回空列表：只调任务 1/2 时
        那些圆既不会画也不参与判定。
        ``with_blobs=False`` 时不跑整幅画面的色块检出：只调一条任务时那些色块圈
        不是判据，画上去只会盖住要看的东西。
        ``source="qr"`` 时读**扫码相机**的画面并原样返回：调任务 1 时要看的是
        扫码相机拍到什么，主摄那张图对它毫无意义。这一路不跑同心圆、不跑色块、
        不碰主摄的缓存，只在**这一帧**上检一次二维码（结果放在 ``qr_boxes``）——
        框必须画在正在显示的这张图上，框与文本都得是同一帧的。

        主摄这一路还会顺带量出每个区域相对上一张叠加图帧的位移与静止时长
        （``overlay_shift`` / ``overlay_still_s``），只给叠加图写在区域旁边。

        这里会主动读一帧新画面（调参时想看到的是"现在"）。代价是这一帧之后
        主流程的检测会重算一次——所以只在 ``debug_view.enabled`` 打开时才会调用，
        而且刷新间隔是 100ms 而不是每帧。

        相机没帧时返回 ``None``（不是空元组）：调用方要区分「没有画面」与
        「画面里什么都没有」，前者要提示相机没开。
        """
        if source == "qr":
            from ..algorithms.qr_decode import locate_qr

            img = self._read_qr()
            if img is None:
                return None
            model_dir = (self._cfg.get("camera") or {}).get("qr_model_dir")
            self.last_qr_boxes = tuple(locate_qr(img, model_dir))
            return img, [], ()
        img = self._read()
        if img is None:
            return None
        targets = []
        if with_targets:
            if self._targets_cache is None:
                self._targets_cache = detect_targets(img, self._target_cfg)
            targets = list(self._targets_cache)
        blobs = ()
        if with_blobs:
            if self._blobs_cache is None:
                self._blobs_cache = detect_colors(
                    img,
                    self._color_cfg.get("hsv_table") or {},
                    float(self._color_cfg.get("min_area", 200.0)))
            blobs = tuple(self._blobs_cache)
        # 区域读数按「这一帧」重算一遍：叠加图画的是新帧，读数不能是上一帧的
        self.last_readings = measure_regions(
            img, self._regions, self._color_cfg.get("hsv_table") or {})
        self._track_overlay_motion(self.last_readings)
        return img, targets, blobs
