"""Read-only web debug stream for the configured port (see docs/debug-stream.md).

``DebugView`` produces one ``PreviewData`` per refresh and hands it to
``WebStream.push()``; this module serialises it, queues it without blocking the
main loop, and serves it to browsers over a minimal standard-library WebSocket.
"""
import json
import socket
import threading
from collections import deque

from .webclient import SEND_TIMEOUT, WebSocketClient
from .websocket import (http_response, lan_ip, parse_http, read_http_head,
                        ws_accept_key)
from .webwire import (IMG_STREAM_QR, PROTOCOL, VERSION, FramePayload,
                      build_events, build_frame, build_hello, build_qr_frame,
                      build_qr_unavailable, event_entry, finite, json_bytes)

# Replay this many historical events on reconnect.
REPLAY_EVENTS = 300
# Maximum simultaneous browser connections.
MAX_CLIENTS = 8


class WebStream:
    """Push debug data to all connected browsers; ``start()`` begins listening."""

    def __init__(self, port, host="0.0.0.0", interval_ms=100, cfg=None,
                 jpeg_quality=80, max_width=1280):
        self.port = None
        self.host = str(host or "0.0.0.0")
        self.interval_ms = int(interval_ms)
        self.jpeg_quality = int(jpeg_quality)
        self.max_width = int(max_width)
        self._want_port = int(port)
        self._sock = None
        self._thread = None
        self._closing = threading.Event()
        self._closing.set()             # not started yet
        self._lock = threading.Lock()
        self._clients = []
        self._seq = 0
        self._next_event_id = 1
        self._history = deque(maxlen=REPLAY_EVENTS * 4 // 3)
        self._seen_events = 0
        self._config_text, self._config_obj = self._freeze_config(cfg)
        self._qr_info = {"available": False, "from_main": False}
        self._warned = False

    # ---------- lifecycle ----------

    def start(self):
        """Start listening; return False with a warning when the port is busy."""
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                # On Windows SO_REUSEADDR allows two processes to bind one port.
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
        if self.port is None:
            return []
        hosts = ([lan_ip(), "127.0.0.1"]
                 if self.host in ("", "0.0.0.0", "::") else [self.host])
        return ["ws://%s:%d/ws" % (h, self.port) for h in hosts]

    # ---------- producer side ----------

    def qr_camera_info(self):
        return dict(self._qr_info)

    def set_qr_info(self, available, from_main=False):
        self._qr_info = {"available": bool(available),
                         "from_main": bool(from_main)}

    def push(self, data, fps=0.0, fsm=None, now=0.0, qr_data=None):
        """Queue one debug frame; never blocks on network I/O.

        ``qr_data`` is a ``QrPreviewData``: when ``available`` is false the QR
        pane is hidden; otherwise the QR frame (and optional stream=1 image)
        follows the main frame.
        """
        if not self.running or data is None:
            return
        try:
            self._poll_events(fsm, now)
            if qr_data is not None:
                self.set_qr_info(getattr(qr_data, "available", True),
                                 getattr(qr_data, "from_main", False))
            self._seq = self._seq % 4294967295 + 1
            frame = build_frame(data, self._seq, now, fps)
            has_image = frame["has_image"]
            payload = FramePayload(frame, data.canvas.copy() if has_image else None,
                                   self.jpeg_quality, self.max_width)
            self._offer(lambda c: c.offer_frame(payload))
            if qr_data is not None:
                available = bool(getattr(qr_data, "available", True))
                qr_frame = (build_qr_frame(qr_data) if available
                            else build_qr_unavailable(qr_data.note
                                                      or "QR camera unavailable"))
                qr_frame["seq"] = self._seq
                qr_image = (qr_data.image.copy()
                            if qr_frame["has_image"] and hasattr(qr_data.image, "shape")
                            else None)
                qr_payload = FramePayload(qr_frame, qr_image,
                                          self.jpeg_quality, self.max_width,
                                          stream=IMG_STREAM_QR, seq=self._seq)
                self._offer(lambda c: c.offer_frame(qr_payload))
        except Exception as exc:            # debug side-channel must not break main
            self._fail(exc)

    def push_config(self, cfg):
        """Publish current parameters when they change."""
        if not self.running:
            return
        try:
            text, obj = self._freeze_config(cfg)
            if text == self._config_text:
                return
            with self._lock:
                self._config_text, self._config_obj = text, obj
            msg = json_bytes({"type": "config", "config": obj})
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
        """Collect new FSM events: number, archive and broadcast them."""
        fresh = []
        log = getattr(fsm, "log_events", None)
        if isinstance(log, list):
            for entry in log[self._seen_events:]:
                fresh.append(event_entry(entry))
            self._seen_events = len(log)
        if not fresh:
            return
        events = []
        for i, (kind, fields, text, t) in enumerate(fresh):
            events.append({"id": self._next_event_id + i,
                           "t": finite(t if t is not None else now),
                           "kind": kind, "text": text, **fields})
        self._next_event_id += len(events)
        text = json_bytes(build_events(events, False))
        with self._lock:
            self._history.extend(events)
            clients = list(self._clients)
        for client in clients:
            if not client.offer_events(text, len(events)):
                client.close()

    # ---------- network side ----------

    def _accept_loop(self):
        listener = self._sock
        while not self._closing.is_set() and listener is not None:
            try:
                sock, addr = listener.accept()
            except OSError:
                break
            threading.Thread(target=self._handle, args=(sock, addr),
                             name="webstream-client", daemon=True).start()

    def _handle(self, sock, addr):
        handed_over = False
        try:
            sock.settimeout(SEND_TIMEOUT)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            head = read_http_head(sock)
            if head is None:
                return
            method, path, headers = parse_http(head)
            if method != "GET":
                sock.sendall(http_response(405, "Method Not Allowed",
                                           b'{"error": "GET only"}',
                                           "application/json; charset=utf-8"))
                return
            if path == "/ws":
                handed_over = True
                self._accept_websocket(sock, addr, headers)
                return
            if path == "/":
                body = json_bytes({"protocol": PROTOCOL, "version": VERSION,
                                   "endpoint": "/ws",
                                   "service": "gongchuang-vision"})
                sock.sendall(http_response(200, "OK", body,
                                           "application/json; charset=utf-8"))
            else:
                sock.sendall(http_response(404, "Not Found",
                                           b'{"error": "not found"}',
                                           "application/json; charset=utf-8"))
        except OSError:
            pass
        finally:
            if not handed_over:
                try:
                    sock.close()
                except OSError:
                    pass

    def _accept_websocket(self, sock, addr, headers):
        upgrade = headers.get("upgrade", "").lower()
        key = headers.get("sec-websocket-key")
        if "websocket" not in upgrade or not key:
            sock.sendall(http_response(400, "Bad Request",
                                       b'{"error": "websocket handshake required"}',
                                       "application/json; charset=utf-8"))
            sock.close()
            return
        accept = ws_accept_key(key)
        sock.sendall(("HTTP/1.1 101 Switching Protocols\r\n"
                      "Upgrade: websocket\r\nConnection: Upgrade\r\n"
                      "Sec-WebSocket-Accept: %s\r\n\r\n" % accept).encode("latin-1"))
        client = WebSocketClient(sock, addr)
        with self._lock:
            # Handshake first, then register: history and live share one lock.
            if self._closing.is_set() or len(self._clients) >= MAX_CLIENTS:
                full = True
            else:
                full = False
                client.enqueue_text(json_bytes(build_hello(
                    self.interval_ms, self._config_obj,
                    qr=self.qr_camera_info())))
                if self._history:
                    client.enqueue_text(json_bytes(
                        build_events(list(self._history)[-REPLAY_EVENTS:], True)))
                self._clients.append(client)
        if full:
            client.close()
            try:
                sock.close()
            except OSError:
                pass
            return
        threading.Thread(target=client.read_loop, name="webstream-read",
                         daemon=True).start()
        client.run()          # this thread is the sender until disconnect
        with self._lock:
            if client in self._clients:
                self._clients.remove(client)

    def _fail(self, exc):
        if self._warned:
            return
        self._warned = True
        print("[警告] 网页调试流出错，已停止推送：%s" % (exc,))
        self.close()
