"""Short-arc extraction, normal voting, peak selection, refinement and profiles."""
import math

import cv2
import numpy as np

from .base import AlgorithmStep
from .context import (DEFAULT_ARC_MAX_AREA, DEFAULT_ARC_MAX_LEN,
                      DEFAULT_ARC_MIN_AREA, DEFAULT_ARC_MIN_ASPECT,
                      DEFAULT_PEAK_REL, DEFAULT_PROFILE_MARGIN,
                      DEFAULT_REFINE_ROUNDS, DEFAULT_REFINE_STEP,
                      DEFAULT_REFINE_TOP_K, DEFAULT_RING_MERGE_PX,
                      DEFAULT_SEARCH_RADIUS, DEFAULT_SEED_SEP_PX,
                      DEFAULT_SEED_TOP, DEFAULT_VOTE_BLUR,
                      DEFAULT_MIN_DARK, DEFAULT_MIN_DROP, PALETTE, Context,
                      ProfileSampler)
from .drawing import circle, cross, label, plot_profiles, vote_heatmap


class ExtractShortArcs(AlgorithmStep):
    name = "extract_short_arcs"

    def __init__(self, min_area=DEFAULT_ARC_MIN_AREA,
                 max_area=DEFAULT_ARC_MAX_AREA,
                 min_aspect=DEFAULT_ARC_MIN_ASPECT,
                 max_len=DEFAULT_ARC_MAX_LEN):
        self.min_area = float(min_area)
        self.max_area = float(max_area)
        self.min_aspect = float(min_aspect)
        self.max_len = float(max_len)

    def process(self, ctx: Context) -> None:
        contours, _ = cv2.findContours(ctx.binary, cv2.RETR_LIST,
                                       cv2.CHAIN_APPROX_NONE)
        out = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if not self.min_area <= area <= self.max_area:
                continue
            (_cx, _cy), (w, h), ang = cv2.minAreaRect(cnt)
            long_, short_ = max(w, h), min(w, h)
            if (short_ <= 0 or long_ / short_ < self.min_aspect
                    or long_ > self.max_len):
                continue
            m = cv2.moments(cnt)
            if m["m00"] <= 0:
                continue
            theta = math.radians(ang if w >= h else ang + 90.0)
            out.append({"c": (m["m10"] / m["m00"], m["m01"] / m["m00"]),
                        "theta": theta, "cnt": cnt})
        ctx.arcs = out

    def views(self, ctx):
        vis = ctx.img.copy()
        cv2.drawContours(vis, [a["cnt"] for a in ctx.arcs], -1, (0, 220, 255), 1)
        for a in ctx.arcs:
            cx, cy = a["c"]
            nx, ny = -math.sin(a["theta"]), math.cos(a["theta"])
            cv2.line(vis, (int(cx - 40 * nx), int(cy - 40 * ny)),
                     (int(cx + 40 * nx), int(cy + 40 * ny)),
                     (255, 160, 60), 1, cv2.LINE_AA)
        return (("short arcs + normals", vis,
                 ["arcs=%d  area in [%g, %g]  aspect>=%g  len<=%g"
                  % (len(ctx.arcs), self.min_area, self.max_area,
                     self.min_aspect, self.max_len)]),)


class VoteCenters(AlgorithmStep):
    name = "vote_centers"

    def __init__(self, r_max=DEFAULT_SEARCH_RADIUS[1] + 10.0,
                 blur=DEFAULT_VOTE_BLUR):
        self.r_max = float(r_max)
        self.blur = int(blur)

    def process(self, ctx: Context) -> None:
        h, w = ctx.binary.shape
        ctx.acc = np.zeros((h, w), np.float32)
        ctx.vote_peak = 0.0
        if not ctx.arcs:
            return
        d = np.arange(0.0, self.r_max, 1.0)
        idx = []
        for a in ctx.arcs:
            cx, cy = a["c"]
            nx, ny = -math.sin(a["theta"]), math.cos(a["theta"])
            for sgn in (1.0, -1.0):
                px = cx + sgn * d * nx
                py = cy + sgn * d * ny
                ok = (px >= 0) & (px < w - 1) & (py >= 0) & (py < h - 1)
                idx.append((py[ok].astype(np.int32) * w
                            + px[ok].astype(np.int32)).astype(np.int64))
        if not idx:
            return
        flat = np.concatenate(idx)
        acc = np.bincount(flat, minlength=h * w).astype(np.float32).reshape(h, w)
        if self.blur:
            acc = cv2.GaussianBlur(acc, (self.blur, self.blur), 0)
        ctx.acc = acc
        ctx.vote_peak = float(acc.max())

    def views(self, ctx):
        return (("normal vote heatmap", vote_heatmap(ctx),
                 ["arcs=%d  r_max=%g  blur=%d  peak=%.1f"
                  % (len(ctx.arcs), self.r_max, self.blur, ctx.vote_peak)]),)


class SelectPeaks(AlgorithmStep):
    name = "select_peaks"

    def __init__(self, rel=DEFAULT_PEAK_REL, sep=DEFAULT_SEED_SEP_PX,
                 top=DEFAULT_SEED_TOP):
        self.rel = float(rel)
        self.sep = float(sep)
        self.top = int(top)

    def process(self, ctx: Context) -> None:
        acc = ctx.acc
        ctx.peaks = []
        if acc is None or not acc.size or ctx.vote_peak <= 0:
            return
        ys, xs = np.where(acc >= ctx.vote_peak * self.rel)
        if not ys.size:
            return
        vals = acc[ys, xs]
        order = np.argsort(vals)[::-1]
        out = []
        for i in order:
            x, y, v = int(xs[i]), int(ys[i]), float(vals[i])
            if any(math.hypot(x - a, y - b) < self.sep for a, b, _v in out):
                continue
            out.append((x, y, v))
            if len(out) >= self.top:
                break
        ctx.peaks = out

    def views(self, ctx):
        vis = vote_heatmap(ctx)
        for x, y, v in ctx.peaks:
            cross(vis, (x, y), (255, 255, 255), 10, 2)
            label(vis, "%.0f" % v, (x + 12, y - 8))
        return (("seed peaks (relative threshold + NMS)", vis,
                 ["peaks=%d  top=%d  sep=%g  rel=%g  peak=%.1f"
                  % (len(ctx.peaks), self.top, self.sep, self.rel,
                     ctx.vote_peak)]),)


class RefineCenters(AlgorithmStep):
    name = "refine_centers"

    def __init__(self, sampler: ProfileSampler, step=DEFAULT_REFINE_STEP,
                 rounds=DEFAULT_REFINE_ROUNDS, top_k=DEFAULT_REFINE_TOP_K):
        self.sampler = sampler
        self.step = float(step)
        self.rounds = int(rounds)
        self.top_k = int(top_k)

    def _score(self, binary, x, y):
        prof = self.sampler.sample(binary, x, y, self.sampler.radii_coarse)
        return float(np.sort(prof)[-self.top_k:].sum())

    def _refine(self, binary, cx, cy):
        best = self._score(binary, cx, cy)
        step = self.step
        for _ in range(self.rounds):
            moved = False
            for dy in (-step, 0.0, step):
                for dx in (-step, 0.0, step):
                    if dx == 0.0 and dy == 0.0:
                        continue
                    v = self._score(binary, cx + dx, cy + dy)
                    if v > best:
                        best, cx, cy, moved = v, cx + dx, cy + dy, True
            if not moved:
                break
            step = max(1.0, step / 2.0)
        return cx, cy

    def process(self, ctx: Context) -> None:
        ctx.centers = []
        for x, y, _v in ctx.peaks:
            sx, sy = float(x), float(y)
            cx, cy = self._refine(ctx.binary, sx, sy)
            ctx.centers.append({"seed": (sx, sy), "center": (cx, cy)})

    def views(self, ctx):
        vis = ctx.img.copy()
        for item in ctx.centers:
            cross(vis, item["seed"], (60, 60, 220), 8, 1)
            cross(vis, item["center"], (80, 220, 80), 10, 2)
        return (("refined centers (hill climbing)", vis,
                 ["seeds=%d  step=%g  rounds=%d  top_k=%d"
                  % (len(ctx.centers), self.step, self.rounds, self.top_k)]),)


class SampleProfiles(AlgorithmStep):
    name = "sample_profiles"

    def __init__(self, sampler: ProfileSampler):
        self.sampler = sampler

    def process(self, ctx: Context) -> None:
        ctx.profiles = []
        for item in ctx.centers:
            cx, cy = item["center"]
            radii = self.sampler.radii_fine
            prof = self.sampler.sample(ctx.binary, cx, cy, radii)
            ctx.profiles.append({"center": (cx, cy), "radii": radii,
                                 "prof": prof, "rings": []})

    def plots(self, ctx):
        return (("profiles", plot_profiles(ctx.profiles)),)


class DetectRings(AlgorithmStep):
    name = "detect_rings"

    def __init__(self, min_dark=DEFAULT_MIN_DARK, min_drop=DEFAULT_MIN_DROP,
                 margin=DEFAULT_PROFILE_MARGIN,
                 merge_px=DEFAULT_RING_MERGE_PX):
        self.min_dark = float(min_dark)
        self.min_drop = float(min_drop)
        self.margin = int(margin)
        self.merge_px = float(merge_px)

    def _rings(self, prof, radii):
        out = []
        n = len(prof)
        m = self.margin
        for i in range(m, n - m):
            if prof[i] < self.min_dark:
                continue
            if not (prof[i] >= prof[i - 1] and prof[i] > prof[i + 1]):
                continue
            left = prof[i - 6:i - 1].min()
            right = prof[i + 2:i + 7].min()
            if prof[i] - left < self.min_drop or prof[i] - right < self.min_drop:
                continue
            out.append((float(radii[i]), float(prof[i])))
        merged = []
        for r, d in sorted(out, key=lambda t: -t[1]):
            if all(abs(r - a) > self.merge_px for a, _b in merged):
                merged.append((r, d))
        return sorted(merged, key=lambda t: -t[0])

    def process(self, ctx: Context) -> None:
        for row in ctx.profiles:
            row["rings"] = self._rings(row["prof"], row["radii"])

    def views(self, ctx):
        vis = ctx.img.copy()
        for i, row in enumerate(ctx.profiles):
            color = PALETTE[i % len(PALETTE)]
            cross(vis, row["center"], color, 10, 2)
            for r, _d in row["rings"]:
                circle(vis, row["center"], r, color, 1)
            label(vis, "rings=%d" % len(row["rings"]),
                  (row["center"][0] + 12, row["center"][1] - 10), color)
        return (("rings from profiles", vis,
                 ["candidates=%d" % len(ctx.profiles),
                  "min_dark=%g  min_drop=%g  margin=%d  merge_px=%g"
                  % (self.min_dark, self.min_drop, self.margin, self.merge_px)]),)

    def plots(self, ctx):
        return (("profiles", plot_profiles(ctx.profiles, self.min_dark)),)
