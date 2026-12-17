"""Pure drawing helpers used by optional algorithm step previews."""
import cv2
import numpy as np

from .context import DEFAULT_MIN_DARK


def cross(canvas, pt, color, size=10, thick=2):
    x, y = int(round(pt[0])), int(round(pt[1]))
    cv2.line(canvas, (x - size, y), (x + size, y), color, thick, cv2.LINE_AA)
    cv2.line(canvas, (x, y - size), (x, y + size), color, thick, cv2.LINE_AA)


def circle(canvas, c, r, color, thick=1):
    if r <= 0:
        return
    cv2.circle(canvas, (int(round(c[0])), int(round(c[1]))), int(round(r)),
               color, thick, cv2.LINE_AA)


def label(canvas, text, org, color=(255, 255, 255), scale=0.55):
    thick = max(1, int(round(scale * 1.4)))
    cv2.putText(canvas, text, (int(org[0]), int(org[1])),
                cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def vote_heatmap(ctx):
    if ctx.vote_peak > 0:
        norm = (ctx.acc / ctx.vote_peak * 255).astype(np.uint8)
    else:
        norm = np.zeros_like(ctx.binary)
    heat = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
    return cv2.addWeighted(ctx.img, 0.55, heat, 0.45, 0)


def plot_profiles(rows, min_dark=DEFAULT_MIN_DARK, width=980, row_h=150):
    if not rows:
        return np.zeros((row_h, width, 3), np.uint8)
    canvas = np.full((row_h * len(rows), width, 3), 24, np.uint8)
    for i, row in enumerate(rows):
        y0 = i * row_h
        radii = np.asarray(row["radii"], np.float32)
        prof = np.asarray(row["prof"], np.float32)
        if not radii.size:
            continue
        x_lo, x_hi = float(radii.min()), float(radii.max())
        span = max(x_hi - x_lo, 1.0)
        pad_t, pad_b = 26, 10
        hgt = row_h - pad_t - pad_b
        to_x = lambda r: int(40 + (r - x_lo) / span * (width - 60))
        to_y = lambda v: int(y0 + pad_t + (1.0 - min(max(v, 0.0), 1.0)) * hgt)
        cv2.rectangle(canvas, (40, y0 + pad_t), (width - 20, y0 + row_h - pad_b),
                      (60, 60, 60), 1)
        cv2.line(canvas, (40, to_y(min_dark)), (width - 20, to_y(min_dark)),
                 (120, 120, 120), 1, cv2.LINE_AA)
        pts = np.array([[to_x(r), to_y(v)] for r, v in zip(radii, prof)],
                       np.int32).reshape(-1, 1, 2)
        cv2.polylines(canvas, [pts], False, (240, 200, 80), 1, cv2.LINE_AA)
        for r, _d in row.get("rings", ()):
            cv2.line(canvas, (to_x(r), y0 + pad_t), (to_x(r), y0 + row_h - pad_b),
                     (80, 220, 80), 1, cv2.LINE_AA)
        text = "c=(%.1f, %.1f)  rings=%d" % (row["center"][0], row["center"][1],
                                             len(row.get("rings", ())))
        cv2.putText(canvas, text, (40, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return canvas
