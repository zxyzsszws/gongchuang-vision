"""Target assembly, main-target selection and full-image mapping."""
import math

import cv2

from .base import AlgorithmStep
from .context import DEFAULT_MIN_RINGS, PALETTE, Context, TargetObs
from .drawing import circle, cross, label


class BuildTargets(AlgorithmStep):
    name = "build_targets"

    def __init__(self, min_rings=DEFAULT_MIN_RINGS):
        self.min_rings = int(min_rings)

    def process(self, ctx: Context) -> None:
        ctx.final = [{"center": row["center"],
                      "radii": [r for r, _d in row["rings"]]}
                     for row in ctx.profiles
                     if len(row["rings"]) >= self.min_rings]
        ctx.targets = [TargetObs(m["center"], max(m["radii"]), len(m["radii"]))
                       for m in ctx.final]
        ctx.targets.sort(key=lambda t: -t.radius_px)

    def views(self, ctx):
        vis = ctx.img.copy()
        for i, m in enumerate(ctx.final):
            color = PALETTE[i % len(PALETTE)]
            cross(vis, m["center"], color, 10, 2)
            for r in m["radii"]:
                circle(vis, m["center"], r, color, 1)
            label(vis, "rings=%d r=%.1f" % (len(m["radii"]), max(m["radii"])),
                  (m["center"][0] + 12, m["center"][1] - 10), color)
        return (("final targets", vis,
                 ["candidates=%d  kept(>=%d rings)=%d"
                  % (len(ctx.profiles), self.min_rings, len(ctx.targets))]),)


class PickMainTarget(AlgorithmStep):
    name = "pick_main_target"

    def __init__(self, min_rings=DEFAULT_MIN_RINGS):
        self.min_rings = int(min_rings)

    def _center(self, ctx):
        h, w = ctx.size
        return (w / 2.0, h / 2.0)

    def process(self, ctx: Context) -> None:
        ctx.main = pick_main(ctx.targets, self._center(ctx),
                             min_rings=self.min_rings)

    def views(self, ctx):
        vis = ctx.img.copy()
        cross(vis, self._center(ctx), (255, 255, 255), 14, 1)
        for t in ctx.targets:
            if ctx.main is not None and t is ctx.main:
                continue
            circle(vis, t.center, t.radius_px, (110, 110, 110), 1)
            cross(vis, t.center, (110, 110, 110), 8, 1)
        if ctx.main is not None:
            m = ctx.main
            circle(vis, m.center, m.radius_px, (80, 220, 80), 3)
            cross(vis, m.center, (80, 220, 80), 12, 2)
            label(vis, "MAIN roi=(%.1f, %.1f) r=%.1f rings=%d"
                  % (m.center[0], m.center[1], m.radius_px, m.ring_count),
                  (m.center[0] + 14, m.center[1] + 16), (80, 220, 80))
        text = ("none" if ctx.main is None
                else "(%.1f, %.1f) r=%.1f rings=%d"
                     % (ctx.main.center[0], ctx.main.center[1],
                        ctx.main.radius_px, ctx.main.ring_count))
        return (("main target (in ROI)", vis,
                 ["targets=%d" % len(ctx.targets), "main roi=%s" % text]),)


class MapResultsToFullImage(AlgorithmStep):
    name = "map_results_to_full_image"

    def process(self, ctx: Context) -> None:
        ctx.targets_full = [TargetObs(ctx.to_full(t.center), t.radius_px,
                                      t.ring_count) for t in ctx.targets]
        ctx.main_full = (None if ctx.main is None
                         else TargetObs(ctx.to_full(ctx.main.center),
                                        ctx.main.radius_px, ctx.main.ring_count))

    def views(self, ctx):
        x0, y0, x1, y1 = ctx.roi_rect
        vis = ctx.src.copy()
        cv2.rectangle(vis, (x0, y0), (x1 - 1, y1 - 1), (0, 220, 255), 2)
        for t in ctx.targets_full:
            if ctx.main_full is not None and t is ctx.main_full:
                continue
            circle(vis, t.center, t.radius_px, (110, 110, 110), 1)
            cross(vis, t.center, (110, 110, 110), 8, 1)
        text = "none"
        if ctx.main_full is not None:
            m = ctx.main_full
            circle(vis, m.center, m.radius_px, (80, 220, 80), 3)
            cross(vis, m.center, (80, 220, 80), 12, 2)
            label(vis, "MAIN full=(%.1f, %.1f) r=%.1f rings=%d"
                  % (m.center[0], m.center[1], m.radius_px, m.ring_count),
                  (m.center[0] + 14, m.center[1] + 16), (80, 220, 80))
            text = "(%.1f, %.1f)" % (m.center[0], m.center[1])
        return (("results mapped back to full image", vis,
                 ["offset=(%d, %d)  full coord = roi coord + offset"
                  % (ctx.offset[0], ctx.offset[1]),
                  "main full=%s" % text]),)


def pick_main(obs, center_px, min_rings=2):
    """Pick the target closest to center_px; prefer more rings on equal distance."""
    cand = [t for t in obs if t.ring_count >= min_rings]
    if not cand:
        return None
    cx, cy = float(center_px[0]), float(center_px[1])
    return min(cand, key=lambda t: (math.hypot(t.center[0] - cx,
                                               t.center[1] - cy),
                                    -t.ring_count))
