"""Structured debug frame data built from already-solved request frames.

There is no independent preview loop: every ``PreviewData`` comes from the
exact frame that a vision request just decoded/measured, so the web view shows
the same image and readings the task used. The data is delivered to the
configured web debug stream; no local window is opened.
"""
import math
from dataclasses import dataclass, field

from ..algorithms.ring_detect import pick_main, resolve_roi_rect


@dataclass
class PreviewData:
    """Everything needed to serialise one debug frame."""

    canvas: object
    targets: list = field(default_factory=list)
    main: object = None
    regions: tuple = ()
    readings: tuple = ()
    focal_px: float | None = None
    frame_size: tuple = (0, 0)
    qr_text: str | None = None
    hud: list = field(default_factory=list)
    pose: object = None
    qr_boxes: tuple = ()
    note: str | None = None
    source: str = "main"
    task: int | None = None
    motion: float | None = None
    motion_regions: tuple = ()
    motion_contours: tuple = ()
    roi: tuple | None = None
    capture_fps: float | None = None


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

    cap = "-" if data.capture_fps is None else "%.1f" % data.capture_fps
    lines.append("%dx%d  push_fps=%.1f  capture_fps=%s  src=%s" % (
        w, h, fps, cap, data.source))

    focal = "-" if data.focal_px is None else "%.1f" % data.focal_px
    lines.append("focal_px=%s" % focal)

    m = data.main
    if m is not None:
        cx, cy = w / 2.0, h / 2.0
        dx, dy = m.center[0] - cx, -(m.center[1] - cy)
        lines.append("MAIN r=%.1fpx n=%d off=(%+.1f,%+.1f)px" % (
            m.radius_px, m.ring_count, dx, dy))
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

    if data.roi:
        rx, ry, rw, rh = data.roi
        lines.append("roi=(%d,%d) %dx%d" % (rx, ry, rw, rh))

    t = config.target
    sr = t.get("search_radius") or ["-", "-"]
    lines.append("target r=[%s,%s] n>=%s dark=%s drop=%s thr_c=%s" % (
        sr[0], sr[1], t.get("min_rings", "-"), t.get("min_dark", "-"),
        t.get("min_drop", "-"), t.get("threshold_c", "-")))
    return lines


def data_from_solved(config, solved, fsm=None, fps=0.0, pose=None,
                     capture_fps=None):
    """Build one preview frame from a solved request frame (no new I/O)."""
    canvas = solved.frame
    h, w = canvas.shape[:2]
    source = getattr(solved, "source", "main")
    is_main = source == "main"
    task = getattr(solved, "task", None)
    if not isinstance(task, int) or isinstance(task, bool):
        task = None
    # motion 是任务 2 的判据；其它任务的帧不把它当任务 2 的 motion 展示。
    motion = getattr(solved, "motion", None) if is_main and task in (None, 2) else None
    motion_regions = (tuple(getattr(solved, "motion_regions", ()) or ())
                      if is_main and task in (None, 2) else ())
    motion_contours = (tuple(getattr(solved, "motion_contours", ()) or ())
                       if is_main and task in (None, 2) else ())
    targets = list(solved.targets) if is_main else []
    cx, cy = w / 2.0, h / 2.0
    min_rings = int(config.target.get("min_rings", 3))
    main = pick_main(targets, (cx, cy), min_rings=min_rings) if targets else None
    roi = None
    if is_main and task == 3:
        try:
            x0, y0, x1, y1 = resolve_roi_rect(config.target.get("roi"), w, h)
            roi = (x0, y0, x1 - x0, y1 - y0)
        except (SystemExit, TypeError, ValueError):
            roi = None
    data = PreviewData(
        canvas=canvas,
        source=source,
        targets=targets,
        main=main,
        regions=tuple(solved.regions) if is_main else (),
        readings=tuple(solved.readings) if is_main else (),
        focal_px=solved.focal_px,
        frame_size=(int(w), int(h)),
        qr_text=solved.qr_text,
        pose=(pose if pose is not None else
              (getattr(fsm, "last_pose", None) if is_main else None)),
        qr_boxes=tuple(solved.qr_boxes or ()),
        note=solved.note,
        task=task,
        motion=motion,
        motion_regions=motion_regions,
        motion_contours=motion_contours,
        roi=roi,
        capture_fps=capture_fps,
    )
    data.hud = hud_lines(config, data, fsm, fps)
    return data


class DebugView:
    """Hand one solved request frame to the web stream (never reads a camera)."""

    def __init__(self, config, camera=None):
        self.config = config
        self._camera = camera
        self._prev_t = None
        self._fps = 0.0
        self._sink = None

    def attach_sink(self, sink):
        self._sink = sink

    def _capture_fps(self, source):
        reader = getattr(self._camera, "capture_fps", None)
        if reader is None:
            return None
        try:
            value = reader(source)
        except TypeError:
            try:
                value = reader()
            except Exception:
                return None
        except Exception:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        value = float(value)
        return value if math.isfinite(value) else None

    def publish(self, solved, fsm=None, now=0.0, pose=None):
        if self._sink is None or solved is None:
            return
        if self._prev_t is not None and now > self._prev_t:
            inst = 1.0 / (now - self._prev_t)
            self._fps = inst if self._fps == 0.0 else 0.7 * self._fps + 0.3 * inst
        self._prev_t = now
        source = getattr(solved, "source", "main")
        data = data_from_solved(
            self.config, solved, fsm, self._fps, pose=pose,
            capture_fps=self._capture_fps(source))
        self._sink(data, self._fps, fsm, now)

    def close(self):
        """No local window to close; kept for symmetric shutdown."""
