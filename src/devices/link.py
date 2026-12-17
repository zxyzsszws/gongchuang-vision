"""Serial link to the controller (fail-fast, streaming frame decoder)."""
import threading
from typing import Optional, Protocol

from ..core.protocol import Frame, StreamDecoder, encode


class LinkError(RuntimeError):
    """Raised when the serial port cannot be opened or written."""


class McuLink(Protocol):
    def send(self, frame: Frame) -> None: ...
    def poll(self) -> Optional[Frame]: ...
    def tick(self, now: float) -> None: ...


class SerialLink:
    """Real serial link: pyserial + streaming frame decoder."""

    def __init__(self, port, baudrate):
        import serial

        if not port:
            raise LinkError("serial.port is empty")
        try:
            self._ser = serial.Serial(port, int(baudrate), timeout=0)
        except Exception as exc:
            raise LinkError(f"serial port {port} could not be opened: {exc}") from exc
        self.port = port
        self.baudrate = int(baudrate)
        self._decoder = StreamDecoder()
        self._lock = threading.Lock()
        self._rx = []
        self.dropped = 0

    def tick(self, now):
        try:
            data = self._ser.read(4096)
        except Exception as exc:
            raise LinkError(f"serial port {self.port} read failed: {exc}") from exc
        if not data:
            return
        frames = self._decoder.feed(data)
        with self._lock:
            self._rx.extend(frames)

    def send(self, frame):
        try:
            with self._lock:
                self._ser.write(encode(frame))
        except Exception as exc:
            raise LinkError(f"serial port {self.port} write failed: {exc}") from exc

    def poll(self):
        with self._lock:
            return self._rx.pop(0) if self._rx else None

    def close(self):
        try:
            self._ser.close()
        except Exception:
            pass
