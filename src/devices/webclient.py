"""One connected browser client with frame dropping and ordered event delivery."""
import queue
import socket
import struct
import threading

from .websocket import ws_encode, ws_read_frame

# Maximum queued events before a slow client is disconnected.
MAX_PENDING_EVENTS = 1000
# Send timeout (seconds) before a slow client is disconnected.
SEND_TIMEOUT = 2.0


class WebSocketClient:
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

    # ---------- called by the producer side ----------

    def enqueue_text(self, payload):
        self._q.put((self.TEXT, payload))

    def offer_frame(self, payload):
        """Keep only the latest frame; False means the client should be closed."""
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

    # ---------- sender thread ----------

    def send_frame(self, opcode, payload):
        with self._send_lock:
            try:
                self._sock.sendall(ws_encode(opcode, payload))
                return True
            except OSError:
                return False

    def run(self):
        """Send loop; runs on the connection's sender thread."""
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
        """Answer ping/close only; data frames from the browser are ignored."""
        self._enter()
        try:
            while not self._dead.is_set():
                try:
                    opcode, payload = ws_read_frame(self._sock)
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

    # ---------- lifecycle ----------

    def _enter(self):
        with self._mu:
            self._threads += 1

    def _leave(self):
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
        if self._dead.is_set():
            return
        self._dead.set()
        self.send_frame(0x8, struct.pack(">H", 1000))
        try:
            self._sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
