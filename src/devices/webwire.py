"""Wire-format builders for the read-only web debug stream.

The layout is documented in ``docs/debug-stream.md``; the frontend depends only
on that document. Keep the field names here and there in sync.
"""
import json
import threading
import struct

import cv2

from ..core.labels import COLOR_NAMES, TASK_LABELS, TASK_NAMES
from ..core.protocol import ST_OK, STATUS_NAMES

PROTOCOL = "vision-debug-stream"
VERSION = 1

# Binary frame header: magic(2) version(1) kind(1) stream(1) reserved(1) seq(4).
IMG_MAGIC = b"GV"
IMG_HEADER = struct.Struct("<2sBBBBI")
IMG_KIND_JPEG = 1
# Picture sources on the binary channel.
IMG_STREAM_FRAME = 0       # main-camera preview
IMG_STREAM_QR = 1          # QR camera preview


def json_bytes(msg):
    return json.dumps(msg, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def finite(value):
    """Return finite numeric values unchanged; NaN/inf/None/other types -> None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if value == value and abs(value) != float("inf") else None


def pair(value):
    """``(x, y)`` -> ``[x, y]``; None when missing or not finite."""
    try:
        x, y = finite(value[0]), finite(value[1])
    except (TypeError, ValueError, IndexError):
        return None
    return None if x is None or y is None else [x, y]


def _same_target(a, b):
    try:
        return (abs(a.center[0] - b.center[0]) < 0.5
                and abs(a.center[1] - b.center[1]) < 0.5
                and abs(a.radius_px - b.radius_px) < 0.5)
    except (AttributeError, TypeError, IndexError):
        return False


# ---------- PreviewData -> frame message ----------


def _region_entry(region, reading, shift, still):
    reading = reading or None
    ok = reading is not None and reading.color > 0
    inside = float(reading.inside_ratio or 0.0) if ok else 0.0
    if shift is None:
        move = None
    else:
        try:
            move = finite((float(shift[0]) ** 2 + float(shift[1]) ** 2) ** 0.5)
        except (TypeError, ValueError, IndexError):
            move = None
    return {
        "index": int(region.index),
        "center": pair(region.center),
        "radius": finite(getattr(region, "radius", None)),
        "color": int(reading.color) if ok else 0,
        "fraction": float(reading.fraction) if ok else 0.0,
        "runner_up": int(reading.runner_up or 0) if ok else 0,
        "runner_up_fraction": float(reading.runner_up_fraction or 0.0) if ok else 0.0,
        "inside_ratio": inside,
        "blob_center": pair(reading.blob_center) if ok and inside > 0 else None,
        "shift_px": pair(shift) if shift is not None else None,
        "move_px": move,
        "still_s": still if isinstance(still, (int, float)) and not isinstance(
            still, bool) and still >= 0 else None,
    }


def _target_entry(target, is_main):
    return {"center": pair(getattr(target, "center", None)),
            "radius_px": finite(getattr(target, "radius_px", None)),
            "rings": int(getattr(target, "ring_count", 0) or 0),
            "main": bool(is_main)}


def _pose_entry(pose):
    if pose is None:
        return None
    judged = [{"center": pair(getattr(t, "center", None)),
               "radius_px": finite(getattr(t, "radius_px", None)),
               "kept": bool(kept), "why": why if isinstance(why, str) else ""}
              for t, kept, why in getattr(pose, "judged", ()) or ()]
    return {"ok": bool(getattr(pose, "ok", False)) and pose.status == ST_OK,
            "status": int(pose.status), "grade": int(pose.grade),
            "x_mm": finite(pose.x_mm), "y_mm": finite(pose.y_mm),
            "yaw_deg": finite(pose.yaw_deg), "mm_per_px": finite(pose.mm_per_px),
            "origin_px": pair(getattr(pose, "origin_px", None)),
            "body_px": pair(getattr(pose, "body_px", None)),
            "judged": judged}


def _boxes(boxes):
    out = []
    for text, pts in boxes or ():
        try:
            points = [[float(p[0]), float(p[1])] for p in pts]
        except (TypeError, ValueError, IndexError):
            continue
        out.append({"text": text if isinstance(text, str) else "",
                    "points": points})
    return out


def build_frame(data, seq, t, fps):
    """``PreviewData`` -> ``frame`` message (fields in docs/debug-stream.md)."""
    canvas = data.canvas
    if hasattr(canvas, "shape"):
        h, w = int(canvas.shape[0]), int(canvas.shape[1])
    else:
        h = w = 0
    note = data.note or None
    has_image = note is None
    by_index = {r.index: r for r in data.readings}
    shift, still = data.region_shift or {}, data.region_still_s or {}
    qr_boxes = _boxes(data.qr_boxes)
    return {
        "type": "frame",
        "seq": int(seq),
        "t": finite(t),
        "fps": finite(fps),
        "has_image": has_image,
        "note": note if not has_image else None,
        "frame_size": [w, h] if (w and h and has_image) else None,
        "scale": {"mm_per_px": None,
                  "focal_px": finite(data.focal_px)},
        "hud": [s for s in data.hud if isinstance(s, str)],
        "targets": [_target_entry(target, data.main is not None
                                  and _same_target(target, data.main))
                    for target in data.targets],
        "regions": [_region_entry(region, by_index.get(region.index),
                                  shift.get(region.index),
                                  still.get(region.index))
                    for region in data.regions],
        "qr": {"text": data.qr_text if isinstance(data.qr_text, str) else None,
               "boxes": qr_boxes},
        "pose": _pose_entry(data.pose),
    }


# ---------- QR preview (second camera) ----------

def build_qr_frame(qr_data):
    """``QrPreviewData`` -> ``qr_frame`` message (fields in docs/debug-stream.md)."""
    image = qr_data.image
    if hasattr(image, "shape"):
        h, w = int(image.shape[0]), int(image.shape[1])
    else:
        h = w = 0
    note = qr_data.note or None
    has_image = note is None and bool(w and h)
    boxes = _boxes(qr_data.boxes)
    decoded = qr_data.text if isinstance(qr_data.text, str) else None
    return {
        "type": "qr_frame",
        "available": bool(getattr(qr_data, "available", True)),
        "from_main": bool(getattr(qr_data, "from_main", False)),
        "has_image": has_image,
        "note": note if not has_image else None,
        "frame_size": [w, h] if has_image else None,
        "text": decoded,
        "boxes": boxes,
    }


def build_qr_unavailable(reason="QR camera unavailable"):
    return {"type": "qr_frame", "available": False, "from_main": False,
            "has_image": False, "note": reason, "frame_size": None,
            "text": None, "boxes": []}


# ---------- FSM log_events -> events message ----------


def event_entry(entry):
    """Convert one ``fsm.log_events`` tuple to ``(kind, fields, text, time)``."""
    def colors_text(values):
        return " ".join(COLOR_NAMES.get(int(v), str(v)) for v in values or ())

    kind = entry[0] if entry else ""
    # Transition tuple is (old_state, "->", new_state, time).
    if len(entry) == 4 and entry[1] == "->" and isinstance(entry[2], str):
        return "TRANSITION", {}, "状态 %s → %s" % (entry[0], entry[2]), entry[3]
    tail = entry[-1] if entry and isinstance(entry[-1], (int, float)) \
        and not isinstance(entry[-1], bool) else None
    extra = {}
    if kind == "RESULT":
        _k, task, status, echo = entry[:4]
        extra = {"task": int(task), "status": int(status), "echo_seq": int(echo)}
        text = "任务 %d %s → %s（echo_seq=%d）" % (
            task, TASK_LABELS.get(task, ""), STATUS_NAMES.get(status, status), echo)
    elif kind == "RESULT_RESEND":
        extra = {"echo_seq": int(entry[1])}
        text = "同一个请求又来了一次，原样重发上次的结果（echo_seq=%d）" % entry[1]
    elif kind == "DUPLICATE_WHILE_BUSY":
        _k, task, seq = entry[:3]
        extra = {"task": int(task), "echo_seq": int(seq)}
        text = "任务 %d 还在处理，又收到同一条请求（seq=%d），没有重新计时" % (
            task, seq)
    elif kind == "BAD_REQUEST":
        text = "请求不合法：%s" % (entry[1],)
    elif kind == "PROTOCOL_MISMATCH":
        text = "连续 %d 个不合法请求，进入安全停止" % (entry[1],)
    elif kind == "PLAN":
        text = "任务计划：%s" % (entry[1],)
    elif kind == "PLAN_REJECTED":
        text = "任务计划内容不合法：%s" % (entry[1],)
    elif kind == "PLAN_UNUSABLE":
        text = "任务计划自检没过，不下发：%s" % (entry[1],)
    elif kind == "SCAN_TIMEOUT":
        text = "扫码等到超时，没读到码"
    elif kind == "PICK_COLORS":
        extra = {"task": 2, "status": 0}
        text = "转盘停稳，三个区域的颜色：%s" % colors_text(entry[1])
    elif kind == "TURNTABLE_INCOMPLETE":
        extra = {"task": 2, "status": 1}
        text = "转盘停稳，但这些区域没有物料或认不出颜色：%s" % (
            " ".join("%d 号" % int(i) for i in entry[1] or ()),)
    elif kind == "TURNTABLE_TIMEOUT":
        extra = {"task": 2, "status": 1}
        text = "等到超时也没等到转盘的下一次停止"
    elif kind == "POSE":
        _k, x, y, yaw, grade = entry[:5]
        extra = {"x_mm": finite(x), "y_mm": finite(y), "yaw_deg": finite(yaw)}
        text = "三圆位姿解算成功：x=%smm y=%smm yaw=%s°（质量 %d/3）" % (
            x, y, yaw, grade)
    elif kind == "POSE_FAIL":
        _k, status, why = entry[:3]
        extra = {"task": 3, "status": int(status)}
        text = "三圆位姿解算失败（%s）：%s" % (
            STATUS_NAMES.get(status, status), why)
    elif kind == "POSE_NO_HEIGHT":
        extra = {"task": 3, "status": 1}
        text = "三圆位姿没有解：请求里的相机高度 h 为 0"
    elif kind == "POSE_NO_FOCAL":
        extra = {"task": 3, "status": 1}
        text = "三圆位姿没有解：配置里没有 focal_px"
    else:
        text = " ".join(str(v) for v in entry[:-1]) if tail is not None else str(entry)
    return kind, extra, text, tail


def build_hello(interval_ms, config, qr=None):
    """First message after connecting: version, label table, config and QR info."""
    from .overlay_draw import BLOB_COLORS

    colors = {}
    for cid, name in COLOR_NAMES.items():
        b, g, r = BLOB_COLORS.get(cid, (80, 80, 80))
        colors[str(cid)] = {"name": name, "hex": "#%02x%02x%02x" % (r, g, b)}
    qr_info = {"available": bool((qr or {}).get("available", False)),
               "from_main": bool((qr or {}).get("from_main", False))}
    return {"type": "hello", "protocol": PROTOCOL, "version": VERSION,
            "interval_ms": int(interval_ms),
            "labels": {"colors": colors,
                       "tasks": {str(k): {"id": v, "name": TASK_LABELS[k]}
                                 for k, v in TASK_NAMES.items()},
                       "statuses": {str(k): v for k, v in STATUS_NAMES.items()}},
            "qr": qr_info,
            "config": config}


def build_events(events, replay):
    return {"type": "events", "replay": bool(replay), "events": list(events)}


# ---------- one picture shared by all connected clients ----------


class FramePayload:
    """A pending picture (main frame or QR frame); encoding happens once."""

    def __init__(self, frame, image, jpeg_quality, max_width,
                 stream=IMG_STREAM_FRAME, seq=None):
        self.frame = frame
        self._image = image
        self._quality = int(jpeg_quality)
        self._max_width = int(max_width)
        self._stream = int(stream)
        self._seq = seq
        self._lock = threading.Lock()
        self.text = None
        self.image = None

    def set_text(self, text):
        self.text = text
        return self

    def encode(self):
        with self._lock:
            if self.text is None:
                image = self._encode_image()
                if image is None and self.frame.get("has_image"):
                    self.frame["has_image"] = False
                    self.frame["note"] = "image encoding failed"
                self.text = json_bytes(self.frame)
                self.image = image
                self._image = None
        return self.text, self.image

    def _encode_image(self):
        img = self._image
        if img is None or not hasattr(img, "shape"):
            return None
        try:
            w = int(img.shape[1])
            if self._max_width > 0 and w > self._max_width:
                k = self._max_width / float(w)
                img = cv2.resize(img, None, fx=k, fy=k,
                                 interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", img, [
                int(cv2.IMWRITE_JPEG_QUALITY), self._quality])
        except cv2.error:
            return None
        if not ok:
            return None
        seq = int(self._seq if self._seq is not None else self.frame.get("seq", 0))
        head = IMG_HEADER.pack(IMG_MAGIC, VERSION, IMG_KIND_JPEG,
                               self._stream, 0, seq)
        return head + buf.tobytes()
