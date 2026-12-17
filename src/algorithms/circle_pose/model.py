"""Result value objects for three-circle pose solving."""
from dataclasses import dataclass, field

from ...core.protocol import ST_OK

# 质量档 0~3，只进日志，不进协议（结果体里没有质量位域）。
GRADE_BAD, GRADE_MID, GRADE_GOOD, GRADE_BEST = 0, 1, 2, 3

# 候选圆上限：超过就不做全组合枚举，免得噪声圆一多就把帧时间吃掉。
MAX_CANDIDATES = 12
# 日志里最多列出多少组被淘汰的三圆组合——组合多了刷屏，反而看不清。
MAX_LISTED_COMBOS = 6


@dataclass(frozen=True)
class CirclePose:
    """一次三圆位姿解算的结果。

    ``status`` 取协议状态码；``x_mm`` / ``y_mm`` / ``yaw_deg`` 只在 ``ST_OK``
    时有意义，失败时一律 0——失败帧长度不变但正文不得使用。

    ``judged`` / ``body_px`` 只为诊断和叠加图存在，不参与任何判定。
    解算过程不再收集 trace 文本；中间量由调用方摘要写入结构化日志。
    """

    x_mm: float = 0.0
    y_mm: float = 0.0
    yaw_deg: float = 0.0
    status: int = ST_OK
    grade: int = GRADE_GOOD
    # 诊断量，只进日志
    origin_px: tuple = (0.0, 0.0)
    mm_per_px: float = 0.0
    cam_in_circle: tuple = (0.0, 0.0)
    detail: dict = field(default_factory=dict)
    judged: tuple = ()          # ((TargetObs, kept: bool, why: str), ...)
    body_px: tuple = None       # body 原点在画面里的像素位置；没解出来时为 None

    @property
    def ok(self) -> bool:
        return self.status == ST_OK
