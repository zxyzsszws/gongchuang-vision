"""sim 场景：纯合成的 perceive（不依赖相机/cv2 采集），供端到端联测与 CI。

它按「东西相对相机光轴在哪」直接合成三件测量，不依赖电控的真值位姿——V2.2.0 的
视觉不解位姿，也就不需要知道车在哪。

## 三件测量各自合成什么

- ``qr``：第 ``qr_at_frame`` 次调用之后返回固定码；
- ``turntable``：转盘按 ``omega01`` 匀速转动，工位颜色固定；``stop_after_s``
  之后停住，模拟赛场上「转一会儿就停一段时间」；
- ``targets``：三个**共线、等距、等半径**的同心圆靶（像素域），中间那个是
  circle sys 的原点。

## 三个圆怎么摆

四个坐标系朝向相同（X = 画面左、Y = 画面下、Z = 朝上），所以「中间圆相对光轴
的毫米位置 + 连线方向」就足以把三个圆摆出来：

    两侧圆心 = 中间圆心 ± spacing · (cos yaw, sin yaw)

``yaw`` 是连线（circle 的 X 轴）相对画面左的夹角，逆时针为正——与视觉解出来的
``yaw`` 是同一个量，于是「摆进去什么、就该解出什么」可以直接对账。

像素换算：``u = cx − X/k``、``v = cy + Y/k``（X 朝画面左所以 u 减，Y 朝画面下
所以 v 加）。

## 转盘为什么会正好停在取料点

赛场上的转盘是间歇机构：它转到位才停，停下时总有一个工位正对取料点。合成场景
照这个事实建模——起点角度由 ``stop_angle01 - omega01 * stop_after_s`` 反推，于是
停机那一刻角度恰好是 ``stop_angle01``（缺省 0），0 号工位正好落在取料点上。

这样「停稳判定」测的是真实情形：先转一阵，停住，然后被认出来；而不是一开始就
静止，让判定器白捡一个结果。

## 坐标系约定

三个圆的圆心用**毫米**给出（``circle_origin_mm``，相对相机光轴），再按
``mm_per_px`` 折算成像素。转盘色块同理，用毫米给出（相对光轴），因为颜色判定
只用到距离。
"""
import math
import random

from ..algorithms.ring_detect import TargetObs
from ..algorithms.types import Blob, TurntableFrame
from ..algorithms.turntable import blobs_in_mm

QR_TEXT = "452+321+254+312"

# 物料直径（mm）。赛题物料是直径约 50mm 的圆柱，取 50 作为缺省。
MATERIAL_DIAMETER_MM = 50.0

# 合成画面的尺寸（与 config/default.yaml 的 camera 段一致）
FRAME_W, FRAME_H = 640, 480


class SimScene:
    """合成感知：``qr`` / ``turntable`` / ``targets`` 三个可调用键。

    ``focal_px`` 与 ``mm_per_px`` 必须自洽：合成画面按 ``mm_per_px`` 渲染，
    而视觉用 ``高度 / focal_px`` 预测圆的像素半径并校验尺度。默认高度 600mm
    时两者相等，于是 sim 里的三圆既过得了半径过滤，也过得了尺度一致性校验。
    """

    KEYS = ("qr", "turntable", "targets")

    def __init__(self, qr_at_frame=3, jitter_mm=0.3, seed=42,
                 station_colors=(4, 5, 2), omega01=600, angle01=0,
                 station_radius_mm=150.0, stop_after_s=None, stop_angle01=0,
                 circle_origin_mm=(0.0, 0.0), circle_yaw_deg=0.0,
                 circle_spacing_mm=200.0, circle_radius_mm=60.0,
                 circle_rings=4, mm_per_px=1.0, camera_height_mm=600.0):
        self._qr_at = qr_at_frame
        self._sigma = jitter_mm
        self._rng = random.Random(seed)
        self._qr_calls = 0
        self.station_colors = list(station_colors)
        self.omega01 = float(omega01)          # 0.1°/s
        self.station_radius_mm = float(station_radius_mm)
        self.stop_after_s = stop_after_s       # None = 一直转
        # 转盘圆心放在光轴一侧，于是「角度为 0 的工位」正好落在光轴（取料点）上
        self.center = (-self.station_radius_mm, 0.0)
        if stop_after_s is None:
            self._angle01 = float(angle01)
        else:
            # 反推起点，使停机时角度恰好是 stop_angle01
            self._angle01 = float(stop_angle01 - self.omega01 * stop_after_s)
        # 三个圆：中间圆圆心（相对相机光轴，mm）；None = 画面里没有圆
        self.circle_origin_mm = circle_origin_mm
        self.circle_yaw_deg = float(circle_yaw_deg)
        self.circle_spacing_mm = float(circle_spacing_mm)
        self.circle_radius_mm = float(circle_radius_mm)
        self.circle_rings = int(circle_rings)
        self.mm_per_px = float(mm_per_px)
        # 焦距与渲染尺度自洽：mm/px = 高度 / focal_px，所以 focal_px = 高度 / mm/px。
        self.camera_height_mm = float(camera_height_mm)
        self.focal_px = self.camera_height_mm / self.mm_per_px
        self.now = 0.0
        self.frame_size = lambda: (FRAME_W, FRAME_H)
        # 最近一次解出的二维码文本：只为调试叠加图显示，不参与任何判定
        self.last_qr_text = None

    # ---------- 内部 ----------

    def _jitter(self, preview=False):
        """合成观测的高斯抖动。

        ``preview=True`` 时返回 0 且**不消耗随机序列**：调试叠加图只是为了看
        画面，不该改变被观察的那次运行。否则开着窗口跑出来的结果与关着窗口跑
        出来的不一样，sim 的「完全可复现」就没了。
        """
        if preview:
            return 0.0
        return self._rng.gauss(0.0, self._sigma)

    def _to_px(self, x_mm, y_mm, preview=False):
        """地面毫米（X 画面左、Y 画面下，相对光轴）→ 像素。"""
        k = self.mm_per_px
        u = FRAME_W / 2.0 - (float(x_mm) + self._jitter(preview)) / k
        v = FRAME_H / 2.0 + (float(y_mm) + self._jitter(preview)) / k
        return (u, v)

    # ---------- perceive 三键 ----------

    def qr(self):
        self._qr_calls += 1
        text = QR_TEXT if self._qr_calls >= self._qr_at else None
        self.last_qr_text = text      # 供调试叠加图显示，不影响返回值
        return text

    def targets(self, preview=False):
        """三个共线圆的像素域观测；``circle_origin_mm`` 为 None 表示画面里没有圆。

        ``preview=True`` 供调试叠加图使用：不加抖动、不消耗随机序列，因此看
        画面不会改变本次运行的结果。
        """
        if self.circle_origin_mm is None:
            return []
        ox, oy = float(self.circle_origin_mm[0]), float(self.circle_origin_mm[1])
        th = math.radians(self.circle_yaw_deg)
        ax, ay = math.cos(th), math.sin(th)     # circle 的 X 轴（body 口径）
        s = self.circle_spacing_mm
        r_px = self.circle_radius_mm / self.mm_per_px
        out = []
        for sign in (1.0, 0.0, -1.0):
            out.append(TargetObs(
                self._to_px(ox + sign * s * ax, oy + sign * s * ay, preview),
                r_px, self.circle_rings))
        return out

    def ring(self, preview=False):
        """离画面中心最近的那个圆，只给调试叠加图与旧日志用。"""
        obs = self.targets(preview=preview)
        if not obs:
            return None
        cx, cy = FRAME_W / 2.0, FRAME_H / 2.0
        return min(obs, key=lambda t: math.hypot(t.center[0] - cx,
                                                t.center[1] - cy))

    def turntable(self, preview=False):
        """转盘那一帧的色块（毫米，原点在相机光轴落点）与尺度。

        转盘停住后位置不再变化，「连续几帧不动」这条策略自然能判出停稳。
        ``preview=True`` 同 ``ring``：不加抖动、不消耗随机序列。
        """
        out = []
        r = self.station_radius_mm
        for k, color in enumerate(self.station_colors):
            ang01 = (self._angle01 + 1200 * k) % 3600
            a = math.radians(ang01 / 10.0)
            out.append(Blob(center=(self.center[0] + r * math.cos(a)
                                    + self._jitter(preview),
                                    self.center[1] + r * math.sin(a)
                                    + self._jitter(preview)),
                            area=math.pi * (MATERIAL_DIAMETER_MM / 2.0) ** 2,
                            color=color))
        # 合成场景里色块本来就在毫米域，换算比例取 1
        return tuple(blobs_in_mm(out, 1.0, origin_px=(0.0, 0.0))), 1.0

    # ---------- 场景推进 ----------

    def advance(self, dt):
        """推进虚拟时钟与转盘角度；过了 ``stop_after_s`` 就停住。

        跨过停机时刻的那一步只按**剩下的那段时间**转：``min(dt, 剩余)``。
        写成 ``stop_after_s - before`` 会把整段停机前的角度一次性补上，转盘等于
        在第一步就跳到终点——那样「先转后停」根本没被测到。
        """
        before = self.now
        self.now += float(dt)
        if self.stop_after_s is None:
            eff = float(dt)
        elif before >= self.stop_after_s:
            eff = 0.0
        else:
            eff = max(0.0, min(float(dt), self.stop_after_s - before))
        self._angle01 = (self._angle01 + self.omega01 * eff) % 3600

    def frame(self):
        """把当前转盘状态打成一帧 ``TurntableFrame``，供停稳判定使用。"""
        blobs, _k = self.turntable()
        return TurntableFrame(t=self.now, blobs=blobs)

    def __getitem__(self, key):
        return getattr(self, key)
