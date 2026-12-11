"""视觉侧的领域数据类型。

视觉只回答三件事：任务计划、转盘三个区域此刻各是什么颜色、车身相对三个圆构成
的坐标系在哪。因此这里的类型只承载这三件事的输入输出，不再有「三个共线靶 →
位姿」那一套。
"""
from dataclasses import dataclass


class QrFormatError(ValueError):
    pass


@dataclass(frozen=True)
class Pose:
    """一个位姿（mm / 度）。sim 里表示电控的真值与估计，不参与协议。"""

    x: float
    y: float
    heading: float  # deg


@dataclass(frozen=True)
class Blob:
    """一个颜色块（像素域），color_detect 的输出。"""

    center: tuple
    area: float
    color: int


@dataclass(frozen=True)
class RegionSpec:
    """转盘上的一个固定区域（像素域）。

    区域画在**画面**上而不是转盘上：取料时相机悬停不动，所以「1 号区域」永远是
    画面里同一个圆。转盘停下时三个区域各有一个物料，视觉按 ``index`` 的顺序
    把颜色报给电控。
    """

    index: int
    center: tuple          # (x, y)，像素
    radius: float          # 像素

    def contains(self, point):
        dx = point[0] - self.center[0]
        dy = point[1] - self.center[1]
        return dx * dx + dy * dy <= self.radius * self.radius


@dataclass(frozen=True)
class RegionReading:
    """一个区域此刻的读数（像素域，与 ``RegionSpec`` 一一对应）。

    ``fraction`` 是**圆内**该色像素占整个圆面积的比例；``inside_ratio`` 是该色
    最大连通块落在圆内的比例。两者回答的是不同的问题——前者「圆里装了多少」，
    后者「这块物料是不是整个都在圆里」——到位判据按需挑一个用，见
    ``algorithms/turntable.py``。

    ``color`` 为 0 表示圆里没认出任何颜色：绝不能拿它当「空位」报出去。
    """

    index: int
    color: int = 0
    fraction: float = 0.0
    runner_up: int = 0
    runner_up_fraction: float = 0.0
    blob_center: tuple = (0.0, 0.0)
    inside_ratio: float = 0.0


@dataclass(frozen=True)
class TurntableFrame:
    """转盘的一帧观测，供「刚刚停止」判定使用。

    ``motion`` 是这一帧相对上一帧的**帧差**（与颜色分割无关）：转盘在转时它大，
    停住时只剩传感器噪声。``readings`` 按区域号排好，判定只认这个结构，不关心
    数据来自相机还是合成场景。
    """

    t: float
    readings: tuple        # tuple[RegionReading, ...]
    motion: float = 0.0

    def __len__(self):
        return len(self.readings)

    def colors(self):
        """各区域此刻的主导色号（0 = 没认出来）。"""
        return tuple(r.color for r in self.readings)


@dataclass(frozen=True)
class TaskPlanRaw:
    """二维码四组数字解析出的原始值（未做码垛配对）。"""

    batch1_colors: tuple
    batch1_positions: tuple
    batch2_colors: tuple
    batch2_positions: tuple
