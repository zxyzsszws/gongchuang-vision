"""Shared defaults, data objects and radial sampler for ring detection."""
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

DEFAULT_SEARCH_RADIUS = (10.0, 120.0)
DEFAULT_MIN_RINGS = 3
DEFAULT_ROI_MIN_PX = 32
DEFAULT_GAUSSIAN_KSIZE = 5
DEFAULT_GAUSSIAN_SIGMA = 0.0
DEFAULT_OPEN_KSIZE = 3
DEFAULT_OPEN_ITER = 1
DEFAULT_THRESHOLD_BLOCK = 25
DEFAULT_THRESHOLD_C = 10.0
DEFAULT_MIN_DARK = 0.70
DEFAULT_MIN_DROP = 0.30
DEFAULT_ARC_MIN_AREA = 8.0
DEFAULT_ARC_MAX_AREA = 2500.0
DEFAULT_ARC_MIN_ASPECT = 1.6
DEFAULT_ARC_MAX_LEN = 70.0
DEFAULT_SEED_TOP = 6
DEFAULT_SEED_SEP_PX = 40.0
DEFAULT_PROFILE_ANGLE = 120
DEFAULT_PROFILE_BANDS = (-1.5, 0.0, 1.5)
DEFAULT_VOTE_BLUR = 9
DEFAULT_PEAK_REL = 0.35
DEFAULT_REFINE_STEP = 2.0
DEFAULT_REFINE_ROUNDS = 5
DEFAULT_REFINE_TOP_K = 6
DEFAULT_PROFILE_MARGIN = 7
DEFAULT_RING_MERGE_PX = 3.0
SHOW_TIMING = True
PALETTE = [(80, 220, 80), (240, 180, 60), (220, 120, 220), (60, 220, 220),
           (200, 200, 80), (120, 160, 255)]


@dataclass(frozen=True)
class TargetObs:
    """一个同心圆靶的像素域观测。"""

    center: tuple
    radius_px: float
    ring_count: int

    @property
    def spread_px(self) -> float:
        return self.radius_px / self.ring_count if self.ring_count else 0.0


@dataclass
class Context:
    """黑板对象：链上所有步骤共享的唯一状态容器。"""

    path: str = ""
    stepper: Optional[object] = None

    src: Optional[np.ndarray] = None
    img: Optional[np.ndarray] = None
    roi_rect: Tuple[int, int, int, int] = (0, 0, 0, 0)
    offset: Tuple[int, int] = (0, 0)

    gray: Optional[np.ndarray] = None
    blurred: Optional[np.ndarray] = None
    binary_raw: Optional[np.ndarray] = None
    binary: Optional[np.ndarray] = None
    removed_px: int = 0

    arcs: List[dict] = field(default_factory=list)
    acc: Optional[np.ndarray] = None
    vote_peak: float = 0.0
    peaks: List[tuple] = field(default_factory=list)

    centers: List[dict] = field(default_factory=list)
    profiles: List[dict] = field(default_factory=list)
    final: List[dict] = field(default_factory=list)
    targets: List[TargetObs] = field(default_factory=list)
    main: Optional[TargetObs] = None
    targets_full: List[TargetObs] = field(default_factory=list)
    main_full: Optional[TargetObs] = None

    timings: dict = field(default_factory=dict)

    @property
    def size(self) -> Tuple[int, int]:
        return self.img.shape[:2]

    @property
    def full_size(self) -> Tuple[int, int]:
        return self.src.shape[:2]

    def to_full(self, c) -> tuple:
        return (c[0] + self.offset[0], c[1] + self.offset[1])


class ProfileSampler:
    """沿圆周采样，给出每个半径上「暗」的占比。精修与认环共用。"""

    def __init__(self, radius_range=DEFAULT_SEARCH_RADIUS,
                 angle_count=DEFAULT_PROFILE_ANGLE,
                 bands=DEFAULT_PROFILE_BANDS):
        self.r_lo, self.r_hi = float(radius_range[0]), float(radius_range[1])
        ang = np.linspace(0, 2 * np.pi, int(angle_count), endpoint=False)
        self.cos_a, self.sin_a = np.cos(ang), np.sin(ang)
        self.bands = tuple(float(b) for b in bands)
        self.radii_fine = np.arange(self.r_lo, self.r_hi + 1e-6, 1.0)
        self.radii_coarse = np.arange(self.r_lo, self.r_hi + 1e-6, 2.0)

    def sample(self, binary, cx, cy, radii):
        h, w = binary.shape
        best = np.zeros((len(radii), len(self.cos_a)), np.uint8)
        for off in self.bands:
            rr = radii[:, None] + off
            xs = np.round(cx + rr * self.cos_a[None, :]).astype(np.int32)
            ys = np.round(cy + rr * self.sin_a[None, :]).astype(np.int32)
            ok = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
            val = binary[np.clip(ys, 0, h - 1), np.clip(xs, 0, w - 1)]
            best = np.maximum(best, np.where(ok, val, 0))
        return best.mean(axis=1) / 255.0
