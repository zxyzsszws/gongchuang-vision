"""Image loading, ROI crop and threshold preprocessing steps."""
import cv2
import numpy as np

from .base import AlgorithmStep
from .context import (DEFAULT_GAUSSIAN_KSIZE, DEFAULT_GAUSSIAN_SIGMA,
                      DEFAULT_OPEN_ITER, DEFAULT_OPEN_KSIZE,
                      DEFAULT_ROI_MIN_PX, DEFAULT_THRESHOLD_BLOCK,
                      DEFAULT_THRESHOLD_C, Context)


class LoadImage(AlgorithmStep):
    name = "load_image"

    def process(self, ctx: Context) -> None:
        img = cv2.imread(ctx.path, cv2.IMREAD_COLOR)
        if img is None:
            raise SystemExit("cannot read image: %s" % ctx.path)
        ctx.src = img


class CropROI(AlgorithmStep):
    name = "crop_roi"

    def __init__(self, enable=False, rect=None, relative=True,
                 min_px=DEFAULT_ROI_MIN_PX):
        self.enable = bool(enable)
        self.rect = rect
        self.relative = bool(relative)
        self.min_px = int(min_px)

    def _rect(self, ctx):
        h, w = ctx.full_size
        full = (0, 0, w, h)
        if not self.enable or not self.rect:
            return full
        if len(self.rect) != 4:
            raise SystemExit("roi.rect must be (x, y, w, h)")
        rx, ry, rw, rh = (float(v) for v in self.rect)
        if self.relative:
            box = (rx * w, ry * h, (rx + rw) * w, (ry + rh) * h)
        else:
            box = (rx, ry, rx + rw, ry + rh)
        box = tuple(int(round(v)) for v in box)
        x0 = max(0, min(w, box[0]))
        y0 = max(0, min(h, box[1]))
        x1 = max(0, min(w, box[2]))
        y1 = max(0, min(h, box[3]))
        if x1 - x0 < self.min_px or y1 - y0 < self.min_px:
            print("ROI too small (<%dpx): use full image" % self.min_px)
            return full
        return (x0, y0, x1, y1)

    def process(self, ctx: Context) -> None:
        x0, y0, x1, y1 = self._rect(ctx)
        ctx.roi_rect = (x0, y0, x1, y1)
        ctx.offset = (x0, y0)
        ctx.img = ctx.src[y0:y1, x0:x1].copy()

    def views(self, ctx):
        H, W = ctx.full_size
        h, w = ctx.size
        x0, y0, x1, y1 = ctx.roi_rect
        vis = ctx.src.copy()
        cv2.rectangle(vis, (x0, y0), (x1 - 1, y1 - 1), (0, 220, 255), 2)
        return (
            ("input image + ROI", vis,
             ["full=%dx%d  roi=%dx%d" % (W, H, w, h),
              "roi rect=(%d, %d)-(%d, %d)  offset=(%d, %d)"
              % (x0, y0, x1, y1, ctx.offset[0], ctx.offset[1]),
              "file: %s" % (ctx.path or "<array>")]),
            ("roi crop (working image)", ctx.img,
             ["%dx%d  offset=(%d, %d)" % (w, h, ctx.offset[0], ctx.offset[1]),
              "all following steps run inside this ROI"]),
        )


class GaussianBlur(AlgorithmStep):
    name = "gaussian_blur"

    def __init__(self, ksize=DEFAULT_GAUSSIAN_KSIZE,
                 sigma=DEFAULT_GAUSSIAN_SIGMA):
        self.ksize = int(ksize)
        self.sigma = float(sigma)

    def process(self, ctx: Context) -> None:
        ctx.gray = cv2.cvtColor(ctx.img, cv2.COLOR_BGR2GRAY)
        if self.ksize < 3:
            ctx.blurred = ctx.gray
            return
        k = self.ksize | 1
        ctx.blurred = cv2.GaussianBlur(ctx.gray, (k, k), self.sigma)

    def views(self, ctx):
        k_disp = (self.ksize | 1) if self.ksize >= 3 else 0
        lines = ["ksize=%d  sigma=%g" % (k_disp, self.sigma)]
        if k_disp == 0:
            lines.append("blur disabled (gaussian_ksize<=1)")
        return (("gaussian blur (before binary)",
                 cv2.cvtColor(ctx.blurred, cv2.COLOR_GRAY2BGR), lines),)


class AdaptiveThreshold(AlgorithmStep):
    name = "adaptive_threshold"

    def __init__(self, block=DEFAULT_THRESHOLD_BLOCK, c=DEFAULT_THRESHOLD_C):
        self.block = int(block) | 1
        self.c = float(c)

    def process(self, ctx: Context) -> None:
        ctx.binary_raw = cv2.adaptiveThreshold(
            ctx.blurred, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.THRESH_BINARY_INV, self.block, self.c)

    def views(self, ctx):
        return (("adaptive threshold (binary)",
                 cv2.cvtColor(ctx.binary_raw, cv2.COLOR_GRAY2BGR),
                 ["block=%d  c=%g" % (self.block, self.c)]),)


class MorphOpen(AlgorithmStep):
    name = "morph_open"

    def __init__(self, ksize=DEFAULT_OPEN_KSIZE, iterations=DEFAULT_OPEN_ITER):
        self.ksize = int(ksize)
        self.iterations = int(iterations)

    @property
    def enabled(self):
        return self.ksize >= 2 and self.iterations > 0

    def process(self, ctx: Context) -> None:
        if not self.enabled:
            ctx.binary = ctx.binary_raw
        else:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                               (self.ksize, self.ksize))
            ctx.binary = cv2.morphologyEx(ctx.binary_raw, cv2.MORPH_OPEN,
                                          kernel, iterations=self.iterations)
        ctx.removed_px = int(np.count_nonzero(ctx.binary_raw)
                             - np.count_nonzero(ctx.binary))

    def views(self, ctx):
        lines = ["ksize=%d  iter=%d  removed_px=%d"
                 % (self.ksize, self.iterations, ctx.removed_px)]
        if not self.enabled:
            lines.append("open disabled (open_ksize<=1 or open_iter<=0)")
        return (("morphology open (before contours)",
                 cv2.cvtColor(ctx.binary, cv2.COLOR_GRAY2BGR), lines),)
