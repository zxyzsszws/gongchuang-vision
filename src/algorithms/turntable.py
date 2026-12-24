"""转盘三个区域：判定「刚刚停止」并找出目标颜色所在区域（纯函数层，不碰 cv2）。

## 要回答的问题

电控问的是「转盘**刚刚停稳**的那一刻，当前 target 颜色在 1、2、3 号哪个区域」。
这里的 ``target`` 来自扫码后暂存的两批颜色顺序（见 ``core/taskplan.py``）。
这句话里有两个要求，缺一不可：

1. **刚刚停止**——不是「此刻静止」。请求到达时转盘可能已经停了一阵，那一次
   停止要舍弃，等它再转、再停。
2. **目标色所在区域成立**——该区域必须通过到位判据；其他两个区域空着或认不出
   都不影响。但目标色找不到，或同时出现在多个通过判据的区域里，不能猜，按未
   找到处理，由调用方回 ``ST_NOT_READY``。

## 为什么不需要单独写「舍弃本次停止」

判定被拆成两个状态：**先必须在 move 状态，再切到 still 状态**。请求到达时转盘
如果已经停着，就永远等不到「move → still」这个跳变，自然不会作答——「舍弃」
是这两道门的推论，不是另一条分支。

状态初始为 still（还没见过运动）。状态切换有回差和保持时间：

- **still → move**：``motion >= motion_on`` 连续维持 ``move_hold_s`` 秒才切到 move；
  短于这个时间的单帧尖峰不切换。
- **move → still**：``motion < motion_off`` 连续维持 ``hold_s`` 秒且读数颜色不变才
  切到 still；处于 ``[motion_off, motion_on)`` 回差带时保持当前状态。

## 运动信号用三区域主色块色号掩膜差

``VisionPerceive`` 每帧把三个区域圆内各自主色块（只取满足到位判据的主色，
占比/第二名/完整度不达标的杂色不进掩膜）置为该色号（1~6）、其余置 0，缩成
色号图 ``small``，再算它与上一帧 ``prev_small`` 色号或有无不同的
像素占「当前或上一帧存在物料的区域面积之和（等半径即区域个数 × 单个区域
面积，单个区域面积按 π·(radius·缩小比例)² 计算）」的百分比作为
``motion``（0~100）。转盘在转时主色块
位置或颜色变化，``motion`` 大；停住时色号图基本不变，``motion`` 接近 0。
三个区域都认不出主色时保留上一帧 ``motion``，不把「没看到主色块」当成静止；
重新识别到主色块且色号已变时按整区变化计（100），避免旧掩膜只剩边缘时新物料
刚进入 motion 突然掉下去。颜色读数同时作为停止时的第二道确认。

## 结果取静止段第一帧

``hold_s`` 只用来**确认**它真的停了，读数取静止段第一帧那一份，不是等满
``hold_s`` 之后那一帧。所以 ``hold_s`` 调大不会让「刚刚停止」变成「停了一会儿」。

## 认不出就返回 None

``None`` 表示「此刻还判断不出」，不是「没有物料」。FSM 会继续等，等到自己的
超时上限再回一帧「没准备好」。绝不能返回一个猜的颜色：取错颜色整个码垛都错，
而且不会报任何错。
"""
from .types import RegionReading, RegionSpec, TurntableFrame

# 到位判据的缺省值。实测（1600×1300 素材）停稳时圆内占比：红 0.84、绿 0.56、
# 蓝在取料座里被白色卡座挡住一部分只有 0.28~0.54，第二名全是 0.00。所以占比
# 下限不能高于 0.25，而第二名必须远小于它。
DEFAULT_MIN_FRACTION = 0.25
DEFAULT_MAX_RUNNER_UP = 0.10
DEFAULT_MIN_INSIDE_RATIO = 0.95
# motion 门限，单位是有物料区域的主色块色号掩膜相对上一帧的变化百分比（0~100）。
# 5 帧/秒录像上转着大约 9~27、停着大约 0.1~1.8（停稳切换瞬间偶有接近 2），
# 真机 20ms 一帧时停留更长，门限必须现场用折线图重新标定。
DEFAULT_MOTION_ON = 2.0
DEFAULT_MOTION_OFF = 1.0
DEFAULT_HOLD_S = 0.25
DEFAULT_MOVE_HOLD_S = 0.1

# 判定结果的三种状态
WAIT = "wait"                 # 还没判出停止，继续等
OK = "ok"                     # 停稳且目标色恰好出现在一个通过到位判据的区域
INCOMPLETE = "incomplete"     # 停稳了，但目标色没找到或出现在多个区域


class Verdict:
    """一次判定的结果。

    ``state == OK`` 时 ``region`` 是目标色所在区域号；``colors`` 是停稳时三个
    区域的读数颜色。``state == INCOMPLETE`` 时 ``matches`` 是通过到位判据的目标
    色区域号（空=没找到，多个=不唯一）。
    """

    __slots__ = ("state", "colors", "region", "matches")

    def __init__(self, state, colors=(), region=None, matches=()):
        self.state = state
        self.colors = tuple(colors)
        self.region = region
        self.matches = tuple(matches)

    def __repr__(self):
        return ("Verdict(%r, colors=%r, region=%r, matches=%r)"
                % (self.state, self.colors, self.region, self.matches))

    def __eq__(self, other):
        return (isinstance(other, Verdict) and self.state == other.state
                and self.colors == other.colors
                and self.region == other.region
                and self.matches == other.matches)


# ---------- 到位判据（接口固定，实现可换） ----------
#
# 三种判据回答同一个问题——「这个区域里此刻确实有一个物料」——但口径不同，
# 现场哪种稳就用哪种，用配置项 ``turntable.presence`` 切换。它们的差别只在
# 「物料要占到什么程度才算到位」，运动门与静止确认对三者完全一样。


class FractionPresence:
    """圆内主导色占比够高，且第二名几乎没有（``presence: fraction``）。

    最宽松，也最接近现场实际：杯子比画的圆还大，「整个物料都在圆里」永远不
    成立，能判的只有「圆里绝大部分是这一种颜色」。
    """

    name = "fraction"

    def __init__(self, min_fraction=DEFAULT_MIN_FRACTION,
                 max_runner_up=DEFAULT_MAX_RUNNER_UP):
        self.min_fraction = float(min_fraction)
        self.max_runner_up = float(max_runner_up)

    def ok(self, reading: RegionReading, region: RegionSpec) -> bool:
        return (reading.color > 0
                and reading.fraction >= self.min_fraction
                and reading.runner_up_fraction <= self.max_runner_up)


class ContainmentPresence:
    """该色最大连通块整个落在圆里（``presence: containment``）。

    直接检查「物料是不是整个都在区域里」，不关心它占了圆的多大。口径最严，
    要求区域半径比物料大；按现在量到的半径（区域 85px、物料约 90px）它永远
    判不过——留着是为了现场把圆放大之后能直接切过去。
    """

    name = "containment"

    def __init__(self, min_inside_ratio=DEFAULT_MIN_INSIDE_RATIO):
        self.min_inside_ratio = float(min_inside_ratio)

    def ok(self, reading: RegionReading, region: RegionSpec) -> bool:
        return (reading.color > 0
                and reading.inside_ratio >= self.min_inside_ratio)


class CentroidPresence:
    """该色最大连通块的质心落在圆里（``presence: centroid``）。

    比 ``fraction`` 宽松：只看物料中心有没有进区域，不看它占了多少。转盘停位
    偏一点也不会误判，代价是物料只有一小半压进区域时也会算到位。
    """

    name = "centroid"

    def ok(self, reading: RegionReading, region: RegionSpec) -> bool:
        return reading.color > 0 and region.contains(reading.blob_center)


def make_presence(cfg):
    """按配置造一个到位判据；配置不合法时抛 ValueError（早暴露好过静默取错）。"""
    cfg = cfg or {}
    name = cfg.get("presence", "fraction")
    if name == "fraction":
        return FractionPresence(
            min_fraction=cfg.get("min_fraction", DEFAULT_MIN_FRACTION),
            max_runner_up=cfg.get("max_runner_up", DEFAULT_MAX_RUNNER_UP))
    if name == "containment":
        return ContainmentPresence(
            min_inside_ratio=cfg.get("min_inside_ratio",
                                     DEFAULT_MIN_INSIDE_RATIO))
    if name == "centroid":
        return CentroidPresence()
    raise ValueError(
        f"turntable.presence 只能是 fraction / containment / centroid，"
        f"收到 {name!r}")


# ---------- 运动门 + 静止确认 ----------


class TurntableJudge:
    """先看到运动、再确认静止，然后找出目标色所在且通过到位判据的区域。

    状态是 ``_moving``（当前 move / still）以及 ``_move_since`` / ``_still_since``
    （当前状态切换条件从哪一刻开始满足）、``_snapshot``（静止段第一帧的读数）。
    ``_seen_motion`` 表示本次请求是否真正进入过 move。新请求必须 ``reset()``——
    同一个 FSM 会复用同一个判定器，上一次的结论不能带过来。
    """

    def __init__(self, regions, presence, motion_on=DEFAULT_MOTION_ON,
                 motion_off=DEFAULT_MOTION_OFF, hold_s=DEFAULT_HOLD_S,
                 move_hold_s=DEFAULT_MOVE_HOLD_S):
        self.regions = tuple(regions)
        self.presence = presence
        self.motion_on = float(motion_on)
        self.motion_off = float(motion_off)
        self.hold_s = float(hold_s)
        self.move_hold_s = float(move_hold_s)
        if self.motion_off >= self.motion_on:
            raise ValueError(
                "motion_off 必须小于 motion_on，否则没有回差，"
                "motion 在门限附近抖动时会一直判成在转")
        if self.hold_s < 0 or self.move_hold_s < 0:
            raise ValueError("hold_s / move_hold_s 不能为负数")
        self.reset()

    def reset(self):
        self._moving = False
        self._seen_motion = False
        self._move_since = None
        self._still_since = None
        self._snapshot = None

    @property
    def seen_motion(self):
        return self._seen_motion

    @property
    def state(self):
        """Current gate state: ``still`` (waiting for motion) or ``move``."""
        return "move" if self._moving else "still"

    def feed(self, frame: TurntableFrame, target) -> Verdict:
        """喂一帧，返回 ``Verdict``；``target`` 是当前要查找的颜色号。"""
        t = float(frame.t)

        # 门一：当前是 still，motion 必须连续维持 move_hold_s 才算进入 move。
        if not self._moving:
            if frame.motion >= self.motion_on:
                if self._move_since is None:
                    self._move_since = t
                if t - self._move_since < self.move_hold_s - 1e-9:
                    return Verdict(WAIT)
                self._moving = True
                self._seen_motion = True
                self._move_since = None
                self._still_since = None
                self._snapshot = None
                return Verdict(WAIT)
            self._move_since = None
            return Verdict(WAIT)

        # 门二：当前是 move，motion 回落到静止门限以下才开始计时。
        if frame.motion >= self.motion_off:
            self._still_since = None
            self._snapshot = None
            return Verdict(WAIT)

        colors = tuple(r.color for r in frame.readings)
        if self._still_since is None:
            self._still_since = t
            self._snapshot = frame.readings
        elif colors != tuple(r.color for r in self._snapshot):
            # motion 停了但读数还在变：转盘在爬行，或者物料正在进出区域。重新计时。
            self._still_since = t
            self._snapshot = frame.readings

        if t - self._still_since < self.hold_s - 1e-9:
            return Verdict(WAIT)

        # 停稳确认，状态切到 still。读数取静止段第一帧那一份（见模块说明）。
        self._moving = False
        self._move_since = None
        # 只要求目标色所在区域通过到位判据；其他区域不参与判断。
        if not self.regions:
            return Verdict(INCOMPLETE, colors=colors)
        by_index = {region.index: region for region in self.regions}
        matches = tuple(
            r.index for r in self._snapshot
            if r.color == target
            and r.index in by_index
            and self.presence.ok(r, by_index[r.index]))
        if len(matches) != 1:
            return Verdict(INCOMPLETE, colors=colors, matches=matches)
        return Verdict(OK, colors=colors, region=matches[0], matches=matches)

    def describe_frame(self, frame, verdict=None):
        """Actual values next to configured thresholds, for tuning logs."""
        p = self.presence
        if isinstance(p, FractionPresence):
            presence = ("fraction min_fraction=%.3f max_runner_up=%.3f"
                        % (p.min_fraction, p.max_runner_up))
        elif isinstance(p, ContainmentPresence):
            presence = "containment min_inside_ratio=%.3f" % p.min_inside_ratio
        else:
            presence = "centroid"
        still_s = (0.0 if self._still_since is None
                   else max(0.0, float(frame.t) - self._still_since))
        move_s = (0.0 if self._move_since is None
                  else max(0.0, float(frame.t) - self._move_since))
        state = self.state
        regions_txt = " ".join(
            "R%d:color=%d frac=%.3f runner_up=%d/%.3f inside=%.3f"
            % (r.index, r.color, r.fraction, r.runner_up,
               r.runner_up_fraction, r.inside_ratio)
            for r in frame.readings)
        verdict_state = "wait" if verdict is None else verdict.state
        return ("turntable t=%.2f motion=%.3f [motion_on=%.3f motion_off=%.3f] "
                "state=%s move_s=%.2f [move_hold_s=%.2f] seen_motion=%s "
                "still_s=%.2f [hold_s=%.2f] presence=%s "
                "regions=[%s] verdict=%s"
                % (frame.t, frame.motion, self.motion_on, self.motion_off,
                   state, move_s, self.move_hold_s, self._seen_motion,
                   still_s, self.hold_s, presence,
                   regions_txt, verdict_state))


def make_judge(cfg, regions):
    """按配置造一个判定器。``regions`` 是 ``RegionSpec`` 序列。"""
    cfg = cfg or {}
    return TurntableJudge(
        regions,
        make_presence(cfg),
        motion_on=cfg.get("motion_on", DEFAULT_MOTION_ON),
        motion_off=cfg.get("motion_off", DEFAULT_MOTION_OFF),
        hold_s=cfg.get("hold_s", DEFAULT_HOLD_S),
        move_hold_s=cfg.get("move_hold_s", DEFAULT_MOVE_HOLD_S))
