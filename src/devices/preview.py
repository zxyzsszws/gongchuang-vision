"""Structured debug preview data and its periodic producer.

``PreviewData`` is built from the same cached detections used by the task
entries, so tuning shows exactly what the main process measured. The data is
delivered to the configured web debug stream; no local window is opened.
"""
from dataclasses import dataclass, field

import numpy as np

from ..algorithms.ring_detect import pick_main


@dataclass
class PreviewData:
    """Everything needed to serialise one debug frame."""

    canvas: object
    targets: list = field(default_factory=list)
    main: object = None
    blobs_px: tuple = ()
    regions: tuple = ()
    readings: tuple = ()
    mm_per_px: float | None = None
    focal_px: float | None = None
    frame_size: tuple = (0, 0)
    qr_text: str | None = None
    hud: list = field(default_factory=list)
    pose: object = None
    qr_boxes: tuple = ()
    region_shift: dict = field(default_factory=dict)
    region_still_s: dict = field(default_factory=dict)
    note: str | None = None


def hud_lines(config, data: PreviewData, fsm=None, fps=0.0):
    """ASCII HUD lines shown in the top-left corner by the web frontend."""
    w, h = data.frame_size
    lines = []

    counts = getattr(fsm, "counts", None)
    if counts:
        body = "/".join("%s:%s" % (k, v) for k, v in sorted(counts.items()))
        lines.append("fsm=%s task1/2/3=%s bad=%s resend=%s" % (
            getattr(fsm, "state", "-"), body,
            getattr(fsm, "bad_requests", 0), getattr(fsm, "resends", 0)))
    else:
        lines.append("fsm=%s" % getattr(fsm, "state", "-"))

    lines.append("%dx%d  fps=%.1f" % (w, h, fps))

    focal = "-" if data.focal_px is None else "%.1f" % data.focal_px
    if data.mm_per_px:
        lines.append("mm/px=%.3f  focal_px=%s" % (data.mm_per_px, focal))
    else:
        lines.append("mm/px=- (no calib)  focal_px=%s" % focal)

    m = data.main
    if m is not None:
        cx, cy = w / 2.0, h / 2.0
        dx, dy = m.center[0] - cx, -(m.center[1] - cy)
        text = "MAIN r=%.1fpx n=%d off=(%+.1f,%+.1f)px" % (
            m.radius_px, m.ring_count, dx, dy)
        if data.mm_per_px:
            text += " (%+.0f,%+.0f)mm" % (dx * data.mm_per_px,
                                          dy * data.mm_per_px)
        lines.append(text)
    else:
        lines.append("MAIN none  targets=%d" % len(data.targets))

    if data.readings:
        parts = ["R%d:c%d/%.2f" % (r.index, r.color, r.fraction)
                 for r in data.readings]
        lines.append("regions " + " ".join(parts))
    else:
        lines.append("regions none")

    if data.qr_text:
        lines.append("qr=%s" % data.qr_text)

    t = config.target
    sr = t.get("search_radius") or ["-", "-"]
    lines.append("target r=[%s,%s] n>=%s dark=%s drop=%s thr_c=%s" % (
        sr[0], sr[1], t.get("min_rings", "-"), t.get("min_dark", "-"),
        t.get("min_drop", "-"), t.get("threshold_c", "-")))
    lines.append("color min_area=%s" % config.color.min_area)
    return lines


def data_from_perceive(perceive, config, fsm=None, fps=0.0):
    """Build one preview frame from the perception layer."""
    got = perceive.preview()
    if got is None:
        return None
    canvas, targets, blobs_px = got
    h, w = canvas.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    min_rings = int(config.target.get("min_rings", 3))
    targets = list(targets)
    main = pick_main(targets, (cx, cy), min_rings=min_rings) if targets else None
    data = PreviewData(
        canvas=canvas, targets=targets, main=main,
        blobs_px=tuple(blobs_px),
        regions=tuple(perceive.regions or ()),
        readings=tuple(perceive.last_readings or ()),
        mm_per_px=perceive.mm_per_px,
        focal_px=perceive.focal_px,
        frame_size=(w, h),
        qr_text=perceive.last_qr_text,
        pose=getattr(fsm, "last_pose", None),
        qr_boxes=tuple(perceive.qr_boxes or ()),
        region_shift=dict(perceive.overlay_shift or {}),
        region_still_s=dict(perceive.overlay_still_s or {}),
    )
    data.hud = hud_lines(config, data, fsm, fps)
    return data


class DebugView:
    """Periodically produce one ``PreviewData`` and hand it to the web stream."""

    def __init__(self, config, interval_ms=None):
        self.config = config
        interval = config.web.interval_ms if interval_ms is None else interval_ms
        self.interval = max(1.0, float(interval)) / 1000.0
        self.available = True
        self._last = None
        self._prev_t = None
        self._fps = 0.0
        self._sink = None

    def attach_sink(self, sink):
        self._sink = sink

    def due(self, now):
        if self._last is not None and now - self._last < self.interval - 1e-9:
            return False
        self._last = now
        return True

    def update(self, source, fsm=None, now=0.0):
        if self._sink is None:
            return True
        if self._prev_t is not None and now > self._prev_t:
            inst = 1.0 / (now - self._prev_t)
            self._fps = inst if self._fps == 0.0 else 0.7 * self._fps + 0.3 * inst
        self._prev_t = now
        data = data_from_perceive(source, self.config, fsm, self._fps)
        if data is None:
            data = PreviewData(
                canvas=np.zeros((480, 640, 3), np.uint8),
                frame_size=(640, 480),
                note="no frame from camera")
        self._sink(data, self._fps, fsm, now)
        return True

    def close(self):
        """No local window to close; kept for symmetric shutdown."""
