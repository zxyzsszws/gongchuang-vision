"""Pure drawing helpers for the web debug stream's structured overlay data.

The frontend draws the actual overlay from the JSON coordinates; these helpers
remain useful for offline verification and produce a copy-safe annotated image.
"""
import math

import cv2
import numpy as np

# Overlay colours (BGR).
WHITE = (245, 245, 245)
DIM = (80, 80, 80)
GREEN = (60, 220, 60)
CYAN = (230, 200, 60)
YELLOW = (60, 220, 255)
RED = (60, 60, 240)
MAGENTA = (230, 60, 230)

BASE_FONT = 0.42
MIN_FONT_SCALE = 0.12

# Colour id -> BGR (1 red, 2 yellow, 3 blue, 4 green, 5 black, 6 light blue).
BLOB_COLORS = {
    1: (60, 60, 240),
    2: (60, 200, 250),
    3: (250, 120, 60),
    4: (60, 220, 60),
    5: (200, 200, 200),
    6: (230, 200, 60),
}


def _text(img, text, org, color=WHITE, scale=0.42, thick=1, avoid=None):
    w, h = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0]
    x, y = int(org[0]), int(org[1])
    x = max(2, min(x, img.shape[1] - w - 4))
    y = max(12, min(y, img.shape[0] - 4))
    if avoid is not None:
        ax1, ay1, ax2, ay2 = avoid
        if x < ax2 and x + w > ax1 and y - h < ay2 and y > ay1:
            below = ay2 + h + 6
            if below < img.shape[0] - 4:
                y = below
            else:
                x = min(img.shape[1] - w - 4, ax2 + 8)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
                color, thick, cv2.LINE_AA)


def _panel(img, x, y, w, h, alpha=0.55):
    x2 = min(x + w, img.shape[1])
    y2 = min(y + h, img.shape[0])
    if x2 <= x or y2 <= y:
        return
    roi = img[y:y2, x:x2]
    box = np.zeros_like(roi)
    cv2.addWeighted(box, alpha, roi, 1.0 - alpha, 0.0, roi)


def hud_rect(img, lines, scale=0.42):
    if not lines:
        return None
    sizes = [cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0]
             for s in lines]
    line_h = max(12, int(round(max(h for _w, h in sizes) * 1.7)))
    width = min(max(w for w, _h in sizes) + 16, img.shape[1] - 4)
    return 2, 2, 2 + width, 2 + line_h * len(lines) + 8


def draw_hud(img, lines, scale=0.42):
    if not lines:
        return img
    rect = hud_rect(img, lines, scale)
    x1, y1, x2, y2 = rect
    _panel(img, x1, y1, x2 - x1, y2 - y1)
    line_h = max(12, int(round(
        max(cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][1]
            for s in lines) * 1.7)))
    for i, text in enumerate(lines):
        _text(img, text, (8, 6 + line_h * (i + 1) - 4), WHITE, scale)
    return img


def _same_target(a, b):
    if a is b:
        return True
    try:
        return (abs(a.center[0] - b.center[0]) < 0.5
                and abs(a.center[1] - b.center[1]) < 0.5
                and abs(a.radius_px - b.radius_px) < 0.5)
    except (AttributeError, TypeError, IndexError):
        return False


def region_motion_text(shift, still):
    move = "-" if shift is None else "%.1fpx" % math.hypot(shift[0], shift[1])
    rest = "-" if still is None else "%.2fs" % still
    return "move %s  still %s" % (move, rest)


def draw(img, data, avoid=None, font_scale=1.0):
    """Draw the structured preview data onto a copy of ``img``."""
    h, w = img.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    fs = float(font_scale)

    cv2.drawMarker(img, (int(round(cx)), int(round(cy))), WHITE,
                   cv2.MARKER_CROSS, 16, 1, cv2.LINE_AA)

    m = data.main
    for i, t in enumerate(data.targets, 1):
        if m is not None and _same_target(t, m):
            continue
        c = (int(round(t.center[0])), int(round(t.center[1])))
        cv2.circle(img, c, max(1, int(round(t.radius_px))), CYAN, 1, cv2.LINE_AA)
        _text(img, "T%d r=%.0f n=%d" % (i, t.radius_px, t.ring_count),
              (c[0] + 5, c[1] - 5), CYAN, 0.40 * fs)

    if m is not None:
        c = (int(round(m.center[0])), int(round(m.center[1])))
        r = max(1, int(round(m.radius_px)))
        cv2.circle(img, c, r, GREEN, 2, cv2.LINE_AA)
        cv2.drawMarker(img, c, GREEN, cv2.MARKER_CROSS, 20, 2, cv2.LINE_AA)
        cv2.arrowedLine(img, (int(round(cx)), int(round(cy))), c, GREEN, 1,
                        cv2.LINE_AA, tipLength=0.12)
        dx, dy = m.center[0] - cx, -(m.center[1] - cy)
        label = "MAIN r=%.1fpx n=%d off=(%+.0f,%+.0f)px" % (
            m.radius_px, m.ring_count, dx, dy)
        if data.mm_per_px:
            label += " (%+.0f,%+.0f)mm" % (dx * data.mm_per_px,
                                           dy * data.mm_per_px)
        _text(img, label, (c[0] - r, c[1] - r - 8), GREEN, BASE_FONT * fs,
              avoid=avoid)

    by_index = {r.index: r for r in data.readings}
    for region in data.regions:
        c = (int(round(region.center[0])), int(round(region.center[1])))
        r = max(1, int(round(region.radius)))
        reading = by_index.get(region.index)
        ok = reading is not None and reading.color > 0
        col = BLOB_COLORS.get(reading.color, WHITE) if ok else DIM
        cv2.circle(img, c, r, col, 2, cv2.LINE_AA)
        label = "R%d" % region.index
        label += (" c%d %.2f" % (reading.color, reading.fraction)) if ok else " -"
        _text(img, label, (c[0] - r, c[1] - r - 6), col, BASE_FONT * fs,
              avoid=avoid)
        _text(img, region_motion_text((data.region_shift or {}).get(region.index),
                                      (data.region_still_s or {}).get(region.index)),
              (c[0] - r, c[1] + r + 16), col, BASE_FONT * fs, avoid=avoid)

    for b in data.blobs_px:
        c = (int(round(b.center[0])), int(round(b.center[1])))
        col = BLOB_COLORS.get(int(b.color), MAGENTA)
        rr = max(1, int(round(math.sqrt(max(float(b.area), 0.0) / math.pi))))
        cv2.circle(img, c, rr, col, 1, cv2.LINE_AA)
        label = "c%d" % int(b.color)
        lw = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                             0.40 * fs, 1)[0][0]
        _text(img, label, (c[0] - lw // 2, c[1] + rr + 14), col, 0.40 * fs,
              avoid=avoid)

    for i, box in enumerate(data.qr_boxes, 1):
        try:
            text, pts = box
            if pts is None:
                continue
            poly = np.round(np.asarray(pts, dtype=float)).astype(np.int32)
        except (TypeError, ValueError):
            continue
        if poly.shape[0] < 3:
            continue
        cv2.polylines(img, [poly.reshape(-1, 1, 2)], True, YELLOW, 2, cv2.LINE_AA)
        x1 = int(poly[:, 0].min())
        y1 = int(poly[:, 1].min())
        label = "QR%d" % i
        if isinstance(text, str) and text and text.isascii():
            label += " " + text
        elif isinstance(text, str) and not text:
            label += " (not decoded)"
        _text(img, label, (x1, y1 - 6), YELLOW, BASE_FONT * fs, avoid=avoid)

    if data.pose is not None:
        draw_pose_trace(img, data.pose, avoid=avoid, font_scale=fs)
    return img


def draw_pose_trace(img, pose, avoid=None, font_scale=1.0):
    if pose is None:
        return img
    fs = float(font_scale)
    for t, kept, why in getattr(pose, "judged", ()):
        c = (int(round(t.center[0])), int(round(t.center[1])))
        r = max(1, int(round(t.radius_px)))
        if kept:
            cv2.circle(img, c, r, GREEN, 2, cv2.LINE_AA)
            _text(img, "KEEP r=%.1f" % t.radius_px, (c[0] + 5, c[1] - r - 6),
                  GREEN, 0.40 * fs, avoid=avoid)
        else:
            cv2.circle(img, c, r, RED, 1, cv2.LINE_AA)
            _text(img, "DROP r=%.1f" % t.radius_px, (c[0] + 5, c[1] - r - 6),
                  RED, 0.40 * fs, avoid=avoid)
    if not getattr(pose, "ok", False):
        return img
    ox, oy = pose.origin_px
    o = (int(round(ox)), int(round(oy)))
    th = math.radians(pose.yaw_deg)
    axes = (("X", (-math.cos(th), math.sin(th)), MAGENTA),
            ("Y", (math.sin(th), math.cos(th)), MAGENTA))
    for name, (ux, uy), col in axes:
        tip = (int(round(ox + ux * 70.0)), int(round(oy + uy * 70.0)))
        cv2.arrowedLine(img, o, tip, col, 2, cv2.LINE_AA, tipLength=0.18)
        _text(img, name, (tip[0] + 4, tip[1] + 4), col, 0.46 * fs)
    cv2.drawMarker(img, o, MAGENTA, cv2.MARKER_TILTED_CROSS, 14, 2,
                   cv2.LINE_AA)
    _text(img, "O", (o[0] + 6, o[1] + 16), MAGENTA, 0.46 * fs)
    bp = getattr(pose, "body_px", None)
    if bp is not None:
        b = (int(round(bp[0])), int(round(bp[1])))
        cv2.drawMarker(img, b, YELLOW, cv2.MARKER_CROSS, 18, 2, cv2.LINE_AA)
        _text(img, "BODY (%.0f,%.0f)mm yaw=%+.1f" % (pose.x_mm, pose.y_mm,
                                                    pose.yaw_deg),
              (b[0] + 8, b[1] - 8), YELLOW, BASE_FONT * fs, avoid=avoid)
    return img
