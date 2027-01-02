"""Wire-format builders for the read-only web debug stream.

The layout is documented in ``docs/debug-stream.md``; the frontend depends only
on that document. Keep the field names here and there in sync.
"""
import json
import threading
import struct

import cv2

from ..core.labels import COLOR_NAMES, TASK_LABELS
from ..core.protocol import ST_OK, STATUS_NAMES

PROTOCOL = "vision-debug-stream"
VERSION = 1

# 颜色编号 -> 前端配色（与 frontend/overlay.js 的缺省表一致）。
COLOR_HEX = {
    1: "#f03c3c", 2: "#fac83c", 3: "#3c78fa",
    4: "#3cdc3c", 5: "#c8c8c8", 6: "#3cc8e6",
}

# Binary frame header: magic(2) version(1) kind(1) stream(1) reserved(1) seq(4).
IMG_MAGIC = b"GV"
IMG_HEADER = struct.Struct("<2sBBBBI")
IMG_KIND_JPEG = 1
IMG_STREAM_FRAME = 0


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


def _region_entry(region, reading):
    reading = reading or None
    ok = reading is not None and reading.color > 0
    inside = float(reading.inside_ratio or 0.0) if ok else 0.0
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
    }


def _target_entry(target, is_main):
    return {"center": pair(getattr(target, "center", None)),
            "radius_px": finite(getattr(target, "radius_px", None)),
            "rings": int(getattr(target, "ring_count", 0) or 0),
            "main": bool(is_main)}


def _roi_entry(roi):
    if not roi:
        return None
    try:
        values = [finite(v) for v in roi[:4]]
    except (TypeError, ValueError, IndexError):
        return None
    if len(values) != 4 or any(v is None for v in values):
        return None
    return values


def _motion_regions_entry(values):
    out = []
    for value in values or ():
        try:
            out.append(int(value))
        except (TypeError, ValueError):
            continue
    return out


def _motion_contours_entry(values):
    out = []
    for item in values or ():
        if not isinstance(item, dict):
            continue
        try:
            index = int(item.get("index"))
            color = int(item.get("color", 0))
        except (TypeError, ValueError):
            continue
        polygons = []
        for polygon in item.get("contours", ()) or ():
            points = []
            for point in polygon or ():
                try:
                    x, y = finite(point[0]), finite(point[1])
                except (TypeError, ValueError, IndexError):
                    continue
                if x is None or y is None:
                    continue
                points.append([int(round(x)), int(round(y))])
            if len(points) >= 3:
                polygons.append(points)
        if polygons:
            out.append({"index": index, "color": color, "contours": polygons})
    return out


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
    boxes = []
    for text, pts in data.qr_boxes or ():
        try:
            points = [[float(p[0]), float(p[1])] for p in pts]
        except (TypeError, ValueError, IndexError):
            continue
        boxes.append({"text": text if isinstance(text, str) else "",
                      "points": points})
    source = getattr(data, "source", "main")
    if source not in ("main", "qr"):
        source = "main"
    task = getattr(data, "task", None)
    if not isinstance(task, int) or isinstance(task, bool):
        task = None
    return {
        "type": "frame",
        "seq": int(seq),
        "t": finite(t),
        "fps": finite(fps),
        "capture_fps": finite(getattr(data, "capture_fps", None)),
        "source": source,
        "task": task,
        "has_image": has_image,
        "note": note if not has_image else None,
        "frame_size": [w, h] if (w and h and has_image) else None,
        "scale": {"mm_per_px": None,
                  "focal_px": finite(data.focal_px)},
        "motion": finite(getattr(data, "motion", None)),
        "motion_regions": _motion_regions_entry(
            getattr(data, "motion_regions", None)),
        "motion_contours": _motion_contours_entry(
            getattr(data, "motion_contours", None)),
        "hud": [s for s in data.hud if isinstance(s, str)],
        "targets": [_target_entry(target, data.main is not None
                                  and _same_target(target, data.main))
                    for target in data.targets],
        "roi": _roi_entry(getattr(data, "roi", None)),
        "regions": [_region_entry(region, by_index.get(region.index))
                    for region in data.regions],
        "qr": {"text": data.qr_text if isinstance(data.qr_text, str) else None,
               "boxes": boxes},
        "pose": _pose_entry(data.pose),
    }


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
        if len(entry) >= 4:
            extra["task"] = int(entry[2])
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
    elif kind == "PICK_REGION":
        _k, target, region, colors = entry[:4]
        extra = {"task": 2, "status": 0}
        text = "转盘停稳，目标色 %d（%s）在 %d 号区域（区域颜色：%s）" % (
            int(target), COLOR_NAMES.get(int(target), "未知"),
            int(region), colors_text(colors))
    elif kind == "TURNTABLE_INCOMPLETE":
        _k, target, matches = entry[:3]
        extra = {"task": 2, "status": 1}
        name = COLOR_NAMES.get(int(target), "未知")
        if matches:
            text = "转盘停稳，但目标色 %d（%s）同时出现在多个区域：%s，不猜" % (
                int(target), name,
                " ".join("%d 号" % int(i) for i in matches))
        else:
            text = "转盘停稳，但目标色 %d（%s）没有出现在通过到位判据的区域" % (
                int(target), name)
    elif kind == "TURNTABLE_NO_TARGETS":
        _k, batch, item = entry[:3]
        extra = {"task": 2, "status": 1}
        text = "任务 2 请求第 %d 批第 %d 件，但还没有成功扫码得到的 targets" % (
            int(batch), int(item))
    elif kind == "TURNTABLE_TIMEOUT":
        extra = {"task": 2, "status": 1}
        target = entry[1] if len(entry) >= 3 else None
        if isinstance(target, int) and not isinstance(target, bool):
            text = "等到超时也没等到转盘停稳并出现目标色 %d（%s）" % (
                target, COLOR_NAMES.get(target, "未知"))
        else:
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


def build_hello(interval_ms, config):
    """First message after connecting: version, label table and config."""
    colors = {}
    for cid, name in COLOR_NAMES.items():
        colors[str(cid)] = {"name": name,
                            "hex": COLOR_HEX.get(cid, "#505050")}
    return {"type": "hello", "protocol": PROTOCOL, "version": VERSION,
            "interval_ms": int(interval_ms),
            "labels": {"colors": colors,
                       "statuses": {str(k): v for k, v in STATUS_NAMES.items()}},
            "config": config}


def build_events(events, replay):
    return {"type": "events", "replay": bool(replay), "events": list(events)}


# ---------- one picture shared by all connected clients ----------


class FramePayload:
    """A pending ``frame``; JSON/JPEG encoding happens lazily exactly once."""

    def __init__(self, frame, image, jpeg_quality, max_width):
        self.frame = frame
        self._image = image
        self._quality = int(jpeg_quality)
        self._max_width = int(max_width)
        self._lock = threading.Lock()
        self.text = None
        self.image = None

    def encode(self):
        with self._lock:
            if self.text is None:
                image = self._encode_image()
                if image is None and self.frame["has_image"]:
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
        head = IMG_HEADER.pack(IMG_MAGIC, VERSION, IMG_KIND_JPEG,
                               IMG_STREAM_FRAME, 0, int(self.frame["seq"]))
        return head + buf.tobytes()
