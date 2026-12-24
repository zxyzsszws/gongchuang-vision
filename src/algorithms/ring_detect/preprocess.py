"""ROI crop and threshold preprocessing steps."""
import cv2

from .base import AlgorithmStep
from .context import (DEFAULT_GAUSSIAN_KSIZE, DEFAULT_GAUSSIAN_SIGMA,
                      DEFAULT_OPEN_ITER, DEFAULT_OPEN_KSIZE,
                      DEFAULT_ROI_MIN_PX, DEFAULT_THRESHOLD_BLOCK,
                      DEFAULT_THRESHOLD_C, Context)


class CropROI(AlgorithmStep):
    name = "crop_roi"

    def __init__(self, enable=False, rect=None, relative=True,
                 min_px=DEFAULT_ROI_MIN_PX):
        self.enable = bool(enable)
        self.rect = rect
        self.relative = bool(relative)
        self.min_px = int(min_px)

    def resolve(self, width, height):
        """Return ``((x0, y0, x1, y1), fallback_reason)`` for an image size."""
        w, h = int(width), int(height)
        full = (0, 0, w, h)
        if not self.enable or not self.rect:
            return full, None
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
            return full, "too_small"
        return (x0, y0, x1, y1), None

    def _rect(self, ctx):
        h, w = ctx.full_size
        rect, fallback = self.resolve(w, h)
        if fallback == "too_small":
            print("ROI too small (<%dpx): use full image" % self.min_px)
        return rect

    def process(self, ctx: Context) -> None:
        x0, y0, x1, y1 = self._rect(ctx)
        ctx.offset = (x0, y0)
        ctx.img = ctx.src[y0:y1, x0:x1].copy()


def roi_options(roi_cfg):
    """Normalise ``target.roi`` to ``(enable, rect, relative, min_px)``.

    Accepted forms:
    - ``null`` / empty: disabled (full frame).
    - ``[x, y, w, h]``: absolute pixel rectangle.
    - ``{rect: [x, y, w, h], relative: bool, min_px: int}``: detailed form.
    """
    if not roi_cfg:
        return False, None, True, DEFAULT_ROI_MIN_PX
    if isinstance(roi_cfg, dict):
        return (True, roi_cfg.get("rect"), roi_cfg.get("relative", True),
                roi_cfg.get("min_px", DEFAULT_ROI_MIN_PX))
    if isinstance(roi_cfg, (list, tuple)):
        return True, roi_cfg, False, DEFAULT_ROI_MIN_PX
    raise ValueError(
        "target.roi must be null, [x, y, w, h] or a {rect: ..., relative: ...} mapping")


def resolve_roi_rect(roi_cfg, width, height):
    """Effective ``(x0, y0, x1, y1)`` for ``target.roi``; full frame if disabled."""
    w, h = int(width), int(height)
    enable, rect, relative, min_px = roi_options(roi_cfg)
    crop = CropROI(enable, rect, relative, min_px)
    resolved, _fallback = crop.resolve(w, h)
    return resolved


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


class AdaptiveThreshold(AlgorithmStep):
    name = "adaptive_threshold"

    def __init__(self, block=DEFAULT_THRESHOLD_BLOCK, c=DEFAULT_THRESHOLD_C):
        self.block = int(block) | 1
        self.c = float(c)

    def process(self, ctx: Context) -> None:
        ctx.binary_raw = cv2.adaptiveThreshold(
            ctx.blurred, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.THRESH_BINARY_INV, self.block, self.c)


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
