"""Minimal zero-dependency WebSocket/HTTP helpers for the debug stream."""
import base64
import hashlib
import socket
import struct

WS_MAGIC = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

# Maximum single inbound frame accepted from a browser (bytes).
MAX_INBOUND_BYTES = 64 * 1024


def ws_encode(opcode, payload):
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


def ws_read_frame(sock):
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


def ws_accept_key(key):
    return base64.b64encode(hashlib.sha1(
        (key + WS_MAGIC).encode("ascii")).digest()).decode("ascii")


def read_http_head(sock, limit=16384):
    buf = bytearray()
    while b"\r\n\r\n" not in buf:
        chunk = sock.recv(1024)
        if not chunk:
            return None
        buf += chunk
        if len(buf) > limit:
            return None
    return bytes(buf)


def parse_http(head):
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


def http_response(status, reason, body, content_type):
    return ("HTTP/1.1 %d %s\r\nContent-Type: %s\r\n"
            "Access-Control-Allow-Origin: *\r\nContent-Length: %d\r\n"
            "Connection: close\r\n\r\n" % (
                status, reason, content_type, len(body))).encode("latin-1") + body


def lan_ip():
    """Best-effort LAN IPv4 address without sending packets."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("10.255.255.255", 1))
            return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"
