"""把运行时的画面与调试信息推到一个端口上，供网页显示（只读）。

## 它是另一条出口，不是另一个观察者

OpenCV 调试窗口和网页看的是**同一份数据**：``DebugView`` 每刷一帧得到一个
``PreviewData``，交给 ``WebStream.push()``，网页就拿到这一帧的结构化信息与原始
画面。这里不重新取帧、不重新检出——否则会与主流程抢相机，而且两边看到的检出
可能不是同一帧的。

## 两类消息

- **文本帧**：JSON。``hello``、``frame``、``events``、``config``，字段见
  ``docs/debug-stream-v1.md``。那份文档是网页唯一依赖的东西，改字段先改文档。
- **二进制帧**：10 字节头加一张 JPEG。图片单独发而不塞进 JSON 的 base64：
  同样一张图 base64 要多三分之一的大小，浏览器还得再解一遍。

## 画面丢旧帧，事件不丢

网页收得慢时画面可以跳帧——人看的是「现在」，旧画面没有价值。事件不能丢：一个
请求什么时候到的、回了什么结果，是排查问题时唯一的线索。所以每个连接有两级
队列：画面只留最新一条，事件按顺序全部送达。

## 线程

握手、发送、编码都在这里自己的线程里做。``push()`` 只是把数据放进队列，
不等任何网络操作——主循环每 20ms 走一圈，不能被一个卡住的浏览器拖住。

## 零依赖

只用标准库（``socket`` + ``http`` 解析自己写）实现 WebSocket 服务端，不引入新的
第三方包：目标机 Jetson 上的环境来之不易，不为一个调试功能再加依赖。
"""
import base64
import copy
import hashlib
import json
import queue
import socket
import struct
import threading
from collections import deque

import cv2

PROTOCOL = "vision-debug-stream"
VERSION = 1
WS_MAGIC = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

# 二进制帧头：magic(2) version(1) kind(1) stream(1) reserved(1) seq(4) = 10 字节
IMG_MAGIC = b"GV"
IMG_HEADER = struct.Struct("<2sBBBBI")
IMG_KIND_JPEG = 1
IMG_STREAM_FRAME = 0

# 每个连接最多积压多少条还没送出去的事件；超过就断开这个连接
MAX_PENDING_EVENTS = 1000
# 重新连上时补发多少条历史事件
REPLAY_EVENTS = 300
# 最多同时连几个网页（同一个浏览器多开标签页时用得上）
MAX_CLIENTS = 8
# 一次发送最多等这么久（秒）。等不到就断开这个连接——网页慢不能拖住视觉
SEND_TIMEOUT = 2.0
# 网页发来的单帧上限。本版本不使用网页发来的数据，只是为了解析时不被撑爆
MAX_INBOUND_BYTES = 64 * 1024


def _finite(value):
    """有限的数值原样返回；NaN、无穷大、None 与其它类型都返回 None。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if value == value and abs(value) != float("inf") else None


def _pair(value):
    """``(x, y)`` → ``[x, y]``；量不出来或含非有限数时返回 None。"""
    try:
        x, y = _finite(value[0]), _finite(value[1])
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


# ---------- 把一帧调试数据变成 frame 消息 ----------


def _region_entry(region, reading, shift, still):
    """一个区域的读数。``color`` 为 0 表示没认出颜色，不是一种颜色。"""
    reading = reading or None
    ok = reading is not None and reading.color > 0
    inside = float(reading.inside_ratio or 0.0) if ok else 0.0
    if shift is None:
        move = None
    else:
        try:
            move = _finite((float(shift[0]) ** 2 + float(shift[1]) ** 2) ** 0.5)
        except (TypeError, ValueError, IndexError):
            move = None
    return {
        "index": int(region.index),
        "center": _pair(region.center),
        "radius": _finite(getattr(region, "radius", None)),
        "color": int(reading.color) if ok else 0,
        "fraction": float(reading.fraction) if ok else 0.0,
        "runner_up": int(reading.runner_up or 0) if ok else 0,
        "runner_up_fraction": float(reading.runner_up_fraction or 0.0) if ok else 0.0,
        "inside_ratio": inside,
        "blob_center": _pair(reading.blob_center) if ok and inside > 0 else None,
        "shift_px": _pair(shift) if shift is not None else None,
        "move_px": move,
        "still_s": still if isinstance(still, (int, float)) and not isinstance(
            still, bool) and still >= 0 else None,
    }


def _pose_entry(pose):
    if pose is None:
        return None
    from ..core.protocol import ST_OK

    judged = [{"center": _pair(getattr(t, "center", None)),
               "radius_px": _finite(getattr(t, "radius_px", None)),
               "kept": bool(kept), "why": why if isinstance(why, str) else ""}
              for t, kept, why in getattr(pose, "judged", ()) or ()]
    trace = [{"stage": str(step.stage), "ok": bool(step.ok),
              "lines": [s for s in step.lines if isinstance(s, str)]}
             for step in getattr(pose, "trace", ()) or ()]
    return {"ok": bool(getattr(pose, "ok", False)) and pose.status == ST_OK,
            "status": int(pose.status), "grade": int(pose.grade),
            "x_mm": _finite(pose.x_mm), "y_mm": _finite(pose.y_mm),
            "yaw_deg": _finite(pose.yaw_deg), "mm_per_px": _finite(pose.mm_per_px),
            "origin_px": _pair(getattr(pose, "origin_px", None)),
            "body_px": _pair(getattr(pose, "body_px", None)),
            "judged": judged, "trace": trace}


def build_frame(data, seq, t, fps, mode):
    """``PreviewData`` → ``frame`` 消息（字段见 ``docs/debug-stream-v1.md`` §4.2）。"""
    canvas = data.canvas
    if hasattr(canvas, "shape"):
        h, w = int(canvas.shape[0]), int(canvas.shape[1])
    else:
        h = w = 0
    has_image = data.note is None and data.source != "sim"
    by_index = {r.index: r for r in data.readings}
    shift, still = data.region_shift or {}, data.region_still_s or {}
    boxes = []
    for text, pts in data.qr_boxes or ():
        try:
            points = [[float(p[0]), float(p[1])] for p in pts]
        except (TypeError, ValueError, IndexError):
            continue
        boxes.append({"text": text if isinstance(text, str) else "",
                      "points": points})
    return {
        "type": "frame",
        "seq": int(seq),
        "t": _finite(t),
        "fps": _finite(fps),
        "mode": mode,
        "focus": int(data.focus) if data.focus is not None else None,
        "source": data.source,
        "has_image": bool(has_image),
        "note": data.note or (None if has_image else
                              "sim scene has no camera image"),
        "frame_size": [w, h] if w and h else None,
        "scale": {"mm_per_px": _finite(data.mm_per_px),
                  "focal_px": _finite(data.focal_px)},
        "hud": [s for s in data.hud if isinstance(s, str)],
        "targets": [_target_entry(t, data.main is not None
                                  and _same_target(t, data.main))
                    for t in data.targets],
        "blobs": [{"center": _pair(b.center), "area": _finite(b.area),
                   "color": int(b.color or 0)} for b in data.blobs_px],
        "regions": [_region_entry(region, by_index.get(region.index),
                                  shift.get(region.index),
                                  still.get(region.index))
                    for region in data.regions],
        "qr": {"text": data.qr_text if isinstance(data.qr_text, str) else None,
               "boxes": boxes},
        "pose": _pose_entry(data.pose),
    }


def _target_entry(t, is_main):
    return {"center": _pair(getattr(t, "center", None)),
            "radius_px": _finite(getattr(t, "radius_px", None)),
            "rings": int(getattr(t, "ring_count", 0) or 0),
            "main": bool(is_main)}


# ---------- 把状态机的事件变成 events 消息 ----------


def event_entry(entry):
    """``fsm.log_events`` 的一条 → ``(kind, 额外字段, 说明, 时刻)``。

    每种事件的元组形状见 ``core/fsm.py`` 里 ``log_events.append`` 的那一行。
    ``说明`` 是给网页直接显示的一行中文，网页不自己拼文案。
    """
    from ..core.protocol import STATUS_NAMES
    from .selfdrive import COLOR_NAMES, TASK_LABELS

    def colors_text(values):
        return " ".join(COLOR_NAMES.get(int(v), str(v)) for v in values or ())

    kind = entry[0] if entry else ""
    # 状态迁移那条是 (旧状态, "->", 新状态, 时刻)：第一个元素是状态名，不是事件类型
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
        extra = {"x_mm": _finite(x), "y_mm": _finite(y), "yaw_deg": _finite(yaw)}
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
        text = "三圆位姿没有解：外参里没有 focal_px"
    else:
        text = " ".join(str(v) for v in entry[:-1]) if tail is not None else str(entry)
    return kind, extra, text, tail


def selfdrive_entry(rec, text):
    """自驱调试一轮的结果：文案沿用终端里打印的那一行。"""
    return "SELFDRIVE", {"task": int(rec.get("task", 0)),
                         "status": int(rec.get("status", 0)),
                         "echo_seq": int(rec.get("echo", 0))}, text, \
        rec.get("t")


def build_hello(mode, focus, interval_ms, config):
    """连上后的第一条消息：版本、模式、名字表与当前配置。"""
    from ..core.protocol import STATUS_NAMES
    from .debugview import BLOB_COLORS
    from .selfdrive import COLOR_NAMES, TASK_LABELS, TASK_NAMES

    colors = {}
    for cid, name in COLOR_NAMES.items():
        b, g, r = BLOB_COLORS.get(cid, (80, 80, 80))
        colors[str(cid)] = {"name": name, "hex": "#%02x%02x%02x" % (r, g, b)}
    return {"type": "hello", "protocol": PROTOCOL, "version": VERSION,
            "mode": mode, "focus": focus, "interval_ms": int(interval_ms),
            "labels": {"colors": colors,
                       "tasks": {str(k): {"id": v, "name": TASK_LABELS[k]}
                                 for k, v in TASK_NAMES.items()},
                       "statuses": {str(k): v for k, v in STATUS_NAMES.items()}},
            "config": config}


def build_events(events, replay):
    return {"type": "events", "replay": bool(replay), "events": list(events)}


def _json_bytes(msg):
    return json.dumps(msg, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


# ---------- 一帧画面：多个网页共用一次编码 ----------


class _FramePayload:
    """一条还没发出去的 ``frame``。编码推迟到第一个要发它的线程，且只做一次。"""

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
                    # 图片编不出来就不能让网页等一张不存在的图
                    self.frame["has_image"] = False
                    self.frame["note"] = "image encoding failed"
                self.text = _json_bytes(self.frame)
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


# ---------- 一个网页连接 ----------


class _Client:
    FRAME, TEXT, EVENTS, CONFIG = 0, 1, 2, 3

    def __init__(self, sock, addr):
        self._sock = sock
        self.addr = addr
        self._send_lock = threading.Lock()
        self._mu = threading.Lock()
        self._q = queue.Queue()
        self._latest_frame = None
        self._frame_queued = False
        self._pending_events = 0
        self._latest_config = None
        self._config_queued = False
        self._dead = threading.Event()
        self._threads = 0
        self.sent_frames = 0

    # ---------- 主循环那一侧调用 ----------

    def enqueue_text(self, payload):
        """连接刚建立时排队一条文本消息（hello、历史事件）。"""
        self._q.put((self.TEXT, payload))

    def offer_frame(self, payload):
        """留最新的一条画面。返回 False 表示这个连接该断开了。"""
        with self._mu:
            if self._dead.is_set():
                return False
            self._latest_frame = payload
            if not self._frame_queued:
                self._frame_queued = True
                self._q.put((self.FRAME, None))
            return True

    def offer_events(self, text, count):
        with self._mu:
            if self._dead.is_set():
                return False
            self._pending_events += count
            if self._pending_events > MAX_PENDING_EVENTS:
                return False
            self._q.put((self.EVENTS, text, count))
            return True

    def offer_config(self, text):
        with self._mu:
            if self._dead.is_set():
                return False
            if text == self._latest_config:
                return True
            self._latest_config = text
            if not self._config_queued:
                self._config_queued = True
                self._q.put((self.CONFIG, None))
            return True

    # ---------- 发送线程 ----------

    def send_frame(self, opcode, payload):
        with self._send_lock:
            try:
                self._sock.sendall(_ws_frame(opcode, payload))
                return True
            except OSError:
                return False

    def run(self):
        """发送循环：在属于自己的线程里跑，直到连接断开。"""
        self._enter()
        try:
            while not self._dead.is_set():
                try:
                    item = self._q.get(timeout=0.5)
                except queue.Empty:
                    continue
                kind = item[0]
                if kind == self.FRAME:
                    with self._mu:
                        payload, self._latest_frame = self._latest_frame, None
                        self._frame_queued = False
                    if payload is None:
                        continue
                    text, image = payload.encode()
                    ok = self.send_frame(0x1, text) and (
                        image is None or self.send_frame(0x2, image))
                    self.sent_frames += 1
                elif kind == self.EVENTS:
                    with self._mu:
                        self._pending_events -= item[2]
                    ok = self.send_frame(0x1, item[1])
                elif kind == self.CONFIG:
                    with self._mu:
                        text = self._latest_config
                        self._config_queued = False
                    ok = text is None or self.send_frame(0x1, text)
                else:
                    ok = self.send_frame(0x1, item[1])
                if not ok:
                    break
        finally:
            self._leave()

    def read_loop(self):
        """读网页发来的帧：只回应 ping 与关闭，数据帧一律忽略。"""
        self._enter()
        try:
            while not self._dead.is_set():
                try:
                    opcode, payload = _read_ws_frame(self._sock)
                except socket.timeout:
                    continue
                except (ConnectionError, OSError, ValueError):
                    break
                if opcode == 0x8:
                    self.send_frame(0x8, payload[:2])
                    break
                if opcode == 0x9:
                    self.send_frame(0xA, payload)
        finally:
            self._leave()

    # ---------- 生命周期 ----------

    def _enter(self):
        with self._mu:
            self._threads += 1

    def _leave(self):
        """一个线程退出。两个线程都走了才真正关掉套接字。"""
        self._dead.set()
        try:
            self._sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        with self._mu:
            self._threads -= 1
            last = self._threads <= 0
        if last:
            try:
                self._sock.close()
            except OSError:
                pass

    def close(self):
        """主动断开：先回一个关闭帧，再唤醒还阻塞在读写上的线程。"""
        if self._dead.is_set():
            return
        self._dead.set()
        self.send_frame(0x8, struct.pack(">H", 1000))
        try:
            self._sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass


# ---------- WebSocket 最小实现 ----------


def _ws_frame(opcode, payload):
    n = len(payload)
    head = bytearray((0x80 | opcode,))
    if n < 126:
        head.append(n)
    elif n < 65536:
        head.append(126)
        head += struct.pack(">H", n)
    else:
        head.append(127)
        head += struct.pack(">Q", n)
    return bytes(head) + payload


def _recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("peer closed")
        buf += chunk
    return bytes(buf)


def _read_ws_frame(sock):
    b1, b2 = _recv_exact(sock, 2)
    opcode = b1 & 0x0F
    n = b2 & 0x7F
    if n == 126:
        n = struct.unpack(">H", _recv_exact(sock, 2))[0]
    elif n == 127:
        n = struct.unpack(">Q", _recv_exact(sock, 8))[0]
    if n > MAX_INBOUND_BYTES:
        raise ValueError("inbound frame too large")
    mask = _recv_exact(sock, 4) if b2 & 0x80 else None
    payload = bytearray(_recv_exact(sock, n))
    if mask:
        payload = bytearray(b ^ mask[i % 4] for i, b in enumerate(payload))
    return opcode, bytes(payload)


def _read_http_head(sock, limit=16384):
    buf = bytearray()
    while b"\r\n\r\n" not in buf:
        chunk = sock.recv(1024)
        if not chunk:
            return None
        buf += chunk
        if len(buf) > limit:
            return None
    return bytes(buf)


def _parse_http(head):
    lines = head.decode("latin-1").split("\r\n")
    parts = lines[0].split()
    headers = {}
    for line in lines[1:]:
        if ":" in line:
            key, value = line.split(":", 1)
            headers[key.strip().lower()] = value.strip()
    method = parts[0] if parts else ""
    path = parts[1].split("?")[0] if len(parts) > 1 else ""
    return method, path, headers


def _http_response(status, reason, body, content_type):
    return ("HTTP/1.1 %d %s\r\nContent-Type: %s\r\n"
            "Access-Control-Allow-Origin: *\r\nContent-Length: %d\r\n"
            "Connection: close\r\n\r\n" % (
                status, reason, content_type, len(body))).encode("latin-1") + body


def _lan_ip():
    """本机在局域网里的地址。不发包，只是让系统选一张能出去的网卡。"""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("10.255.255.255", 1))
            return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"


# ---------- 对外的那一个类 ----------


class WebStream:
    """把调试数据推给所有连上来的网页。``start()`` 之后才开始监听。

    外部契约只有三个：``push()`` 交一帧调试数据、``push_config()`` 交当前参数、
    ``close()`` 收尾。任何一个都不抛异常：这是调试的旁路，不能把主流程带倒。
    """

    def __init__(self, port, host="0.0.0.0", mode="sim", focus=None,
                 interval_ms=100, cfg=None, jpeg_quality=80, max_width=1280):
        self.port = None
        self.host = str(host or "0.0.0.0")
        self.mode = mode
        self.focus = focus
        self.interval_ms = int(interval_ms)
        self.jpeg_quality = int(jpeg_quality)
        self.max_width = int(max_width)
        self._want_port = int(port)
        self._sock = None
        self._thread = None
        self._closing = threading.Event()
        self._closing.set()             # 还没 start()
        self._lock = threading.Lock()
        self._clients = []
        self._seq = 0
        self._next_event_id = 1
        self._history = deque(maxlen=REPLAY_EVENTS * 4 // 3)
        self._seen_events = 0
        self._seen_results = 0
        self._config_text, self._config_obj = self._freeze_config(cfg)
        self._warned = False

    # ---------- 生命周期 ----------

    def start(self):
        """开始监听。端口被占用时返回 False，并说明原因。"""
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                # Windows 上 SO_REUSEADDR 允许两个进程绑同一个端口，会把「端口被占用」
                # 悄悄吞掉；用独占才能发现冲突
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            else:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((self.host, self._want_port))
            sock.listen(16)
        except OSError as exc:
            sock.close()
            self._fail("端口 %d 无法监听（%s）" % (self._want_port, exc))
            return False
        self._sock = sock
        self.port = sock.getsockname()[1]
        self._closing.clear()
        self._thread = threading.Thread(target=self._accept_loop,
                                        name="webstream-accept", daemon=True)
        self._thread.start()
        return True

    def close(self):
        self._closing.set()
        sock, self._sock = self._sock, None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        with self._lock:
            clients, self._clients = list(self._clients), []
        for client in clients:
            client.close()
        if self._thread is not None:
            self._thread.join(timeout=SEND_TIMEOUT + 1.0)
            self._thread = None

    @property
    def running(self):
        return self._sock is not None and not self._closing.is_set()

    def urls(self):
        """给人口述的地址。监听所有网卡时列出本机地址与回环地址。"""
        if self.port is None:
            return []
        hosts = ([_lan_ip(), "127.0.0.1"]
                 if self.host in ("", "0.0.0.0", "::") else [self.host])
        return ["ws://%s:%d/ws" % (h, self.port) for h in hosts]

    # ---------- 主循环那一侧 ----------

    def push(self, data, fps=0.0, fsm=None, now=0.0):
        """交出刚取到的一帧调试数据。只排队，不做编码，也不等网络。"""
        if not self.running or data is None:
            return
        try:
            self._poll_events(fsm, now)
            self._seq = self._seq % 4294967295 + 1
            frame = build_frame(data, self._seq, now, fps, self.mode)
            has_image = frame["has_image"]
            payload = _FramePayload(frame, data.canvas.copy() if has_image else None,
                                    self.jpeg_quality, self.max_width)
            self._offer(lambda c: c.offer_frame(payload))
        except Exception as exc:            # 调试的旁路出任何错都不能带倒主流程
            self._fail(exc)

    def push_config(self, cfg):
        """当前参数。与上一次相同就不发。"""
        if not self.running:
            return
        try:
            text, obj = self._freeze_config(cfg)
            if text == self._config_text:
                return
            with self._lock:
                self._config_text, self._config_obj = text, obj
            msg = _json_bytes({"type": "config", "config": obj})
            self._offer(lambda c: c.offer_config(msg))
        except Exception as exc:
            self._fail(exc)

    @staticmethod
    def _freeze_config(cfg):
        text = json.dumps(cfg or {}, sort_keys=True, ensure_ascii=False,
                          default=str)
        return text, json.loads(text)

    def _offer(self, action):
        with self._lock:
            if self._closing.is_set():
                return
            clients = list(self._clients)
        for client in clients:
            if not action(client):
                client.close()

    def _poll_events(self, fsm, now):
        """把状态机与自驱链路里新出现的事件取出来：编号、留档、发给网页。"""
        fresh = []
        log = getattr(fsm, "log_events", None)
        if isinstance(log, list):
            for entry in log[self._seen_events:]:
                fresh.append(event_entry(entry))
            self._seen_events = len(log)
        results = getattr(getattr(fsm, "link", None), "results", None)
        if isinstance(results, list):
            from .selfdrive import format_result

            for rec in results[self._seen_results:]:
                fresh.append(selfdrive_entry(rec, format_result(rec)))
            self._seen_results = len(results)
        if not fresh:
            return
        events = [{"id": self._next_event_id + i, "t": _finite(e[3] if e[3] is not None
                                                               else now),
                   "kind": e[0], "text": e[2], **e[1]}
                  for i, e in enumerate(fresh)]
        self._next_event_id += len(events)
        text = _json_bytes(build_events(events, False))
        with self._lock:
            self._history.extend(events)
            clients = list(self._clients)
        for client in clients:
            if not client.offer_events(text, len(events)):
                client.close()

    # ---------- 网络那一侧 ----------

    def _accept_loop(self):
        while not self._closing.is_set():
            try:
                sock, addr = self._sock.accept()
            except OSError:
                break
            threading.Thread(target=self._handle, args=(sock, addr),
                             name="webstream-client", daemon=True).start()

    def _handle(self, sock, addr):
        try:
            sock.settimeout(SEND_TIMEOUT)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            head = _read_http_head(sock)
            if head is None:
                return
            method, path, headers = _parse_http(head)
            if method != "GET":
                sock.sendall(_http_response(405, "Method Not Allowed",
                                            b'{"error": "GET only"}',
                                            "application/json; charset=utf-8"))
                return
            if path == "/ws":
                self._accept_websocket(sock, addr, headers)
                return
            if path == "/":
                body = _json_bytes({"protocol": PROTOCOL, "version": VERSION,
                                    "endpoint": "/ws",
                                    "service": "gongchuang-vision"})
                sock.sendall(_http_response(200, "OK", body,
                                            "application/json; charset=utf-8"))
            else:
                sock.sendall(_http_response(404, "Not Found",
                                            b'{"error": "not found"}',
                                            "application/json; charset=utf-8"))
        except OSError:
            pass
        finally:
            if not (locals().get("handed_over", False)):
                try:
                    sock.close()
                except OSError:
                    pass

    def _accept_websocket(self, sock, addr, headers):
        upgrade = headers.get("upgrade", "").lower()
        key = headers.get("sec-websocket-key")
        if "websocket" not in upgrade or not key:
            sock.sendall(_http_response(400, "Bad Request",
                                        b'{"error": "websocket handshake required"}',
                                        "application/json; charset=utf-8"))
            return
        accept = base64.b64encode(hashlib.sha1(
            (key + WS_MAGIC).encode("ascii")).digest()).decode("ascii")
        sock.sendall(("HTTP/1.1 101 Switching Protocols\r\n"
                      "Upgrade: websocket\r\nConnection: Upgrade\r\n"
                      "Sec-WebSocket-Accept: %s\r\n\r\n" % accept).encode("latin-1"))
        client = _Client(sock, addr)
        with self._lock:
            # 先握手响应、再登记：登记与推送共用一把锁，历史与直播之间不丢不重
            if self._closing.is_set() or len(self._clients) >= MAX_CLIENTS:
                full = True
            else:
                full = False
                client.enqueue_text(_json_bytes(build_hello(
                    self.mode, self.focus, self.interval_ms, self._config_obj)))
                if self._history:
                    client.enqueue_text(_json_bytes(
                        build_events(list(self._history)[-REPLAY_EVENTS:], True)))
                self._clients.append(client)
        if full:
            client.close()
            return
        threading.Thread(target=client.read_loop, name="webstream-read",
                         daemon=True).start()
        client.run()          # 本线程就是发送线程，直到连接断开才返回
        with self._lock:
            if client in self._clients:
                self._clients.remove(client)

    def _fail(self, exc):
        if self._warned:
            return
        self._warned = True
        print("[警告] 网页调试流出错，已停止推送：%s" % (exc,))
        self.close()
