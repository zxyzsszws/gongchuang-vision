"""Target assembly, main-target selection and full-image mapping."""
import math

from .base import AlgorithmStep
from .context import DEFAULT_MIN_RINGS, Context, TargetObs


class BuildTargets(AlgorithmStep):
    name = "build_targets"

    def __init__(self, min_rings=DEFAULT_MIN_RINGS):
        self.min_rings = int(min_rings)

    def process(self, ctx: Context) -> None:
        ctx.targets = [
            TargetObs(row["center"], max(r for r, _d in row["rings"]),
                      len(row["rings"]))
            for row in ctx.profiles
            if len(row["rings"]) >= self.min_rings]
        ctx.targets.sort(key=lambda t: -t.radius_px)


class MapResultsToFullImage(AlgorithmStep):
    name = "map_results_to_full_image"

    def process(self, ctx: Context) -> None:
        ctx.targets_full = [TargetObs(ctx.to_full(t.center), t.radius_px,
                                      t.ring_count) for t in ctx.targets]


def pick_main(obs, center_px, min_rings=2):
    """Pick the target closest to center_px; prefer more rings on equal distance."""
    cand = [t for t in obs if t.ring_count >= min_rings]
    if not cand:
        return None
    cx, cy = float(center_px[0]), float(center_px[1])
    return min(cand, key=lambda t: (math.hypot(t.center[0] - cx,
                                               t.center[1] - cy),
                                    -t.ring_count))
