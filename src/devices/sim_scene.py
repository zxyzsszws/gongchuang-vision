"""sim 场景：纯合成的 perceive（不依赖相机/cv2 采集），供端到端联测与 CI。

它按「东西相对相机光轴在哪」直接合成三件测量，不依赖电控的真值位姿——视觉
不解位姿，也就不需要知道车在哪。

## 三件测量各自合成什么

- ``qr``：第 ``qr_at_frame`` 次调用之后返回固定码；
- ``turntable``：转盘按 ``omega01`` 匀速转动，三个工位各带一个颜色；``stop_after_s``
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

## 转盘为什么会正好停在三个区域上

赛场上的转盘是间歇机构：它转到位才停，停下时三个物料正好落在 1、2、3 号区域。
合成场景照这个事实建模——每个工位绕转盘中心转，**半径与相位按「停机那一刻
正好落在自己的区域上」反推**，于是停机时三个区域各有一个物料。

三个区域在画面里并不等距（相机斜着看，近大远小），所以每个工位用各自的半径：
刚体转动、但半径不同，这正是透视下的真实样子。
"""
import math
import random

from ..algorithms.color_detect import region_specs
from ..algorithms.ring_detect import TargetObs
from ..algorithms.types import Blob, RegionReading, TurntableFrame

QR_TEXT = "452+321+254+312"

# 物料在画面里的半径（像素）。实测杯子约 90px，比区域半径（85px）略大——
# 与真实现场一致：「整个物料都在圆里」判不出来，只能判「圆里大部分是它」。
MATERIAL_RADIUS_PX = 90.0

# 合成画面的尺寸（与 config/default.yaml 的 camera 段一致）
FRAME_W, FRAME_H = 640, 480

# 没给区域时用的缺省（与 config/default.yaml 的 turntable.regions 一致）
DEFAULT_REGIONS = ((770.0, 644.0, 85.0), (495.0, 231.0, 85.0),
                   (997.0, 205.0, 85.0))

# 合成帧差：转着 3.0、停着 0.3。真实帧差要现场标定，这里只要能把「转」与
# 「停」分开、并且落在判定器的两个门限（motion_on / motion_off）两侧即可。
MOTION_MOVING = 3.0
MOTION_STILL = 0.3


class SimScene:
    """合成感知：``qr`` / ``turntable`` / ``targets`` 三个可调用键。

    ``focal_px`` 与 ``mm_per_px`` 必须自洽：合成画面按 ``mm_per_px`` 渲染，
    而视觉用 ``高度 / focal_px`` 预测圆的像素半径并校验尺度。默认高度 600mm
    时两者相等，于是 sim 里的三圆既过得了半径过滤，也过得了尺度一致性校验。
    """

    KEYS = ("qr", "turntable", "targets")

    def __init__(self, qr_at_frame=3, jitter_px=0.3, seed=42,
                 station_colors=(4, 5, 2), omega01=600, angle01=0,
                 stop_after_s=None, stop_angle01=0, regions=None,
                 material_radius_px=MATERIAL_RADIUS_PX,
                 circle_origin_mm=(0.0, 0.0), circle_yaw_deg=0.0,
                 circle_spacing_mm=200.0, circle_radius_mm=60.0,
                 circle_rings=4, mm_per_px=1.0, camera_height_mm=600.0):
        self._qr_at = qr_at_frame
        self._sigma = float(jitter_px)
        self._rng = random.Random(seed)
        self._qr_calls = 0
        self.station_colors = list(station_colors)
        self.omega01 = float(omega01)          # 0.1°/s
        self.stop_after_s = stop_after_s       # None = 一直转
        self.material_radius_px = float(material_radius_px)

        # 三个区域与转盘中心（缺省取三个区域圆心的平均）
        if regions is None:
            regions = DEFAULT_REGIONS
        self.regions = region_specs(
            [list(r) if not isinstance(r, dict) else r for r in regions])
        self.center = (sum(r.center[0] for r in self.regions) / len(self.regions),
                       sum(r.center[1] for r in self.regions) / len(self.regions))
        # 每个工位：半径与相位按「停机时正好落在自己的区域上」反推
        self._stop01 = float(stop_angle01)
        self._rho, self._phase = [], []
        for region in self.regions:
            dx = region.center[0] - self.center[0]
            dy = region.center[1] - self.center[1]
            self._rho.append(math.hypot(dx, dy))
            # 画面 y 朝下：逆时针（看上去）对应角度取负的 dy
            self._phase.append(math.atan2(-dy, dx) - math.radians(self._stop01 / 10.0))

        if stop_after_s is None:
            self._angle01 = float(angle01)
        else:
            # 反推起点，使停机时角度恰好是 stop_angle01
            self._angle01 = float(stop_angle01 - self.omega01 * stop_after_s)
        self._angle_at_last_read = self._angle01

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
        self.last_readings = ()

    # ---------- 内部 ----------

    def _jitter(self, preview=False):
        """合成观测的高斯抖动（像素）。

        ``preview=True`` 时返回 0 且**不消耗随机序列**：调试叠加图只是为了看
        画面，不该改变被观察的那次运行。否则开着窗口跑出来的结果与关着窗口跑
        出来的不一样，sim 的「完全可复现」就没了。
        """
        if preview:
            return 0.0
        return self._rng.gauss(0.0, self._sigma)

    def _to_px(self, x_mm, y_mm, preview=False):
        """地面毫米（X 画面左、Y 画面下，相对光轴）→ 像素。抖动直接加在像素上。"""
        k = self.mm_per_px
        u = FRAME_W / 2.0 - float(x_mm) / k - self._jitter(preview)
        v = FRAME_H / 2.0 + float(y_mm) / k + self._jitter(preview)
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

    def _station_px(self, k, preview=False):
        """第 k 个工位此刻的像素位置（绕转盘中心，刚体转动）。"""
        a = math.radians(self._angle01 / 10.0) + self._phase[k]
        return (self.center[0] + self._rho[k] * math.cos(a) + self._jitter(preview),
                self.center[1] - self._rho[k] * math.sin(a) + self._jitter(preview))

    def turntable(self, preview=False):
        """三个区域此刻的读数与帧差。

        返回 ``(readings, motion)``，与 ``VisionPerceive.turntable`` 同形。
        ``preview=True`` 同 ``ring``：不加抖动、不消耗随机序列，也不推进帧差状态。
        """
        readings = []
        for region in self.regions:
            best = None
            for k in range(len(self.regions)):
                if k >= len(self.station_colors):
                    break
                pos = self._station_px(k, preview)
                d = math.hypot(pos[0] - region.center[0],
                               pos[1] - region.center[1])
                r_m, r_r = self.material_radius_px, region.radius
                if d >= r_r + r_m:
                    continue
                full = min(1.0, (r_m / r_r) ** 2)
                if d + r_m <= r_r:
                    frac, inside = full, 1.0
                else:
                    t = (r_r + r_m - d) / (2.0 * r_m)      # 1 → 0
                    frac, inside = full * t, t
                if best is None or frac > best[1]:
                    best = (k, frac, inside, pos)
            if best is None:
                readings.append(RegionReading(index=region.index))
            else:
                k, frac, inside, pos = best
                readings.append(RegionReading(
                    index=region.index, color=int(self.station_colors[k]),
                    fraction=frac, runner_up=0, runner_up_fraction=0.0,
                    blob_center=pos, inside_ratio=inside))

        if preview:
            motion = MOTION_STILL if self._angle01 == self._angle_at_last_read \
                else MOTION_MOVING
        else:
            moving = self._angle01 != self._angle_at_last_read
            self._angle_at_last_read = self._angle01
            motion = MOTION_MOVING if moving else MOTION_STILL
            self.last_readings = tuple(readings)
        return tuple(readings), motion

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
        """把当前转盘状态打成一帧 ``TurntableFrame``，供判定使用。"""
        readings, motion = self.turntable()
        return TurntableFrame(t=self.now, readings=readings, motion=motion)

    def blobs_px(self, preview=True):
        """各工位此刻的像素色块：只给调试叠加图用。"""
        out = []
        for k in range(min(len(self.regions), len(self.station_colors))):
            out.append(Blob(center=self._station_px(k, preview),
                            area=math.pi * self.material_radius_px ** 2,
                            color=int(self.station_colors[k])))
        return tuple(out)

    def __getitem__(self, key):
        return getattr(self, key)
