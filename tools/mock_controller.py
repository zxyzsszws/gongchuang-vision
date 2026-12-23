"""模拟电控串口工具：独立于 src/，不导入项目任何代码。

按 docs/protocol.md 的 V2.5.0 帧格式向视觉单元发送请求并等待结果帧，
收发的每个字节都打印出来，便于联调时核对。

用法示例：
    python tools/mock_controller.py --port COM3 --task scan
    python tools/mock_controller.py --port COM3 --task turntable --batch 1 --item 2
    python tools/mock_controller.py --port COM3 --task pose --l 100 --height 500
    python tools/mock_controller.py --port COM3 --task all --interval 1.0
    python tools/mock_controller.py --port COM3 --raw 01
"""
import argparse
import struct
import sys
import time

# ---------------------------------------------------------------------------
# 协议常量与 CRC（按 docs/protocol.md 独立实现，刻意不依赖 src/）
# ---------------------------------------------------------------------------
SOF = 0xA5
HEADER_LEN = 5
ID_FIELD_LEN = 2
TAIL_LEN = 2

CMD_REQUEST = 0x0010
CMD_RESULT = 0x0011

TASK_SCAN = 1
TASK_TURNTABLE = 2
TASK_POSE = 3

TASK_NAMES = {TASK_SCAN: "scan", TASK_TURNTABLE: "turntable", TASK_POSE: "pose"}
TASK_CODES = {v: k for k, v in TASK_NAMES.items()}

ST_OK = 0
ST_NOT_READY = 1
ST_UNSOLVABLE = 2
ST_BAD_REQUEST = 3
STATUS_NAMES = {
    ST_OK: "成功",
    ST_NOT_READY: "没准备好",
    ST_UNSOLVABLE: "无解或不可信",
    ST_BAD_REQUEST: "请求不合法",
}

COLOR_NAMES = {0: "认不出", 1: "红", 2: "黄", 3: "蓝", 4: "绿", 5: "黑", 6: "浅蓝"}

_CRC8_TAB = []
for _i in range(256):
    _c = _i
    for _ in range(8):
        _c = (_c >> 1) ^ 0x8C if _c & 1 else _c >> 1
    _CRC8_TAB.append(_c & 0xFF)
_CRC8_TAB = tuple(_CRC8_TAB)

_CRC16_TAB = []
for _i in range(256):
    _c = _i
    for _ in range(8):
        _c = (_c >> 1) ^ 0x8408 if _c & 1 else _c >> 1
    _CRC16_TAB.append(_c & 0xFFFF)
_CRC16_TAB = tuple(_CRC16_TAB)


def crc8(data):
    crc = 0xFF
    for b in data:
        crc = _CRC8_TAB[(crc ^ b) & 0xFF]
    return crc


def crc16(data):
    crc = 0xFFFF
    for b in data:
        crc = (crc >> 8) ^ _CRC16_TAB[(crc ^ b) & 0xFF]
    return crc


def encode_frame(seq, cmd_id, data=b""):
    data = bytes(data)
    data_length = ID_FIELD_LEN + len(data)
    header = struct.pack("<BHB", SOF, data_length, seq & 0xFF)
    header += bytes((crc8(header),))
    body = header + struct.pack("<H", cmd_id) + data
    return body + struct.pack("<H", crc16(body))


class StreamDecoder:
    """与协议文档一致的流式解帧；坏帧只丢 1 字节。"""

    def __init__(self):
        self._buf = bytearray()
        self.dropped = 0
        self.dropped_bytes = 0

    def feed(self, data):
        self._buf.extend(data)
        out = []
        while True:
            idx = self._buf.find(SOF)
            if idx < 0:
                self.dropped_bytes += len(self._buf)
                self._buf.clear()
                return out
            if idx:
                self.dropped_bytes += idx
                del self._buf[:idx]
            if len(self._buf) < HEADER_LEN:
                return out
            data_length = self._buf[1] | (self._buf[2] << 8)
            if not ID_FIELD_LEN <= data_length <= 1026:
                self._skip_one()
                continue
            if crc8(self._buf[:4]) != self._buf[4]:
                self._skip_one()
                continue
            total = HEADER_LEN + data_length + TAIL_LEN
            if len(self._buf) < total:
                return out
            if crc16(self._buf[:total - TAIL_LEN]) != (
                self._buf[total - 2] | (self._buf[total - 1] << 8)
            ):
                self._skip_one()
                continue
            raw = bytes(self._buf[:total])
            del self._buf[:total]
            out.append((raw[3], raw[5] | (raw[6] << 8), raw[7:total - TAIL_LEN], raw))

    def _skip_one(self):
        del self._buf[:1]
        self.dropped += 1
        self.dropped_bytes += 1


# ---------------------------------------------------------------------------
# 请求构造与结果解析
# ---------------------------------------------------------------------------
def build_request(task, l=None, height=None, batch=None, item=None):
    """返回 REQUEST 帧的 data（含 1 字节任务码）。"""
    if task == TASK_SCAN:
        return bytes((TASK_SCAN,))
    if task == TASK_TURNTABLE:
        batch_val = 1 if batch is None else int(batch)
        item_val = 1 if item is None else int(item)
        if not (1 <= batch_val <= 2 and 1 <= item_val <= 3):
            raise ValueError("--batch 必须在 1..2，--item 必须在 1..3")
        return bytes((TASK_TURNTABLE, batch_val, item_val))
    if task == TASK_POSE:
        l_val = 0 if l is None else int(l)
        h_val = 0 if height is None else int(height)
        if not 0 <= l_val <= 0xFFFF:
            raise ValueError("--l 必须在 0..65535")
        if not 0 <= h_val <= 0xFFFF:
            raise ValueError("--height 必须在 0..65535")
        return bytes((TASK_POSE,)) + struct.pack("<HH", l_val, h_val)
    raise ValueError(f"未知任务 {task!r}")


def describe_request(data):
    if not data:
        return "空请求"
    task = data[0]
    name = TASK_NAMES.get(task, f"未知任务({task})")
    if task == TASK_TURNTABLE and len(data) >= 3:
        return f"task={task}({name}) i={data[1]} j={data[2]}"
    if task == TASK_POSE and len(data) >= 5:
        l_val, h_val = struct.unpack("<HH", data[1:5])
        return f"task={task}({name}) l={l_val} h={h_val}"
    return f"task={task}({name}) data={data.hex(' ')}"


def describe_result(data):
    if len(data) < 3:
        return f"结果帧过短: {data.hex(' ')}"
    echo_seq, task, status = data[0], data[1], data[2]
    body = data[3:]
    lines = [
        f"echo_seq={echo_seq} task={task}({TASK_NAMES.get(task, '?')}) "
        f"status={status}({STATUS_NAMES.get(status, '未知')}) "
        f"body={body.hex(' ')}"
    ]
    if task == TASK_SCAN and len(body) >= 16:
        lines.append(f"  plan_raw={body.hex(' ')}")
        if status == ST_OK:
            c1, r1 = body[0:3], body[3:6]
            c2, r2 = body[6:9], body[9:12]
            r2_stage = body[12:15]
            plan_status = body[15]
            lines.append(f"  批次1 颜色={list(c1)} 环号={list(r1)}")
            lines.append(f"  批次2 颜色={list(c2)} 粗加工环号={list(r2)} "
                         f"暂存环号={list(r2_stage)}")
            lines.append(f"  校验字节=0x{plan_status:02x}")
    elif task == TASK_TURNTABLE and len(body) >= 1 and status == ST_OK:
        lines.append(f"  目标色所在区域 = {body[0]}")
    elif task == TASK_POSE and len(body) >= 6 and status == ST_OK:
        x_mm, y_mm, yaw_raw = struct.unpack("<hhh", body[:6])
        yaw_deg = yaw_raw / 10.0
        lines.append(f"  x={x_mm} mm y={y_mm} mm yaw={yaw_deg:+.1f} deg")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 串口收发
# ---------------------------------------------------------------------------
class MockController:
    def __init__(self, port, baudrate=115200, timeout=15.0, quiet=False):
        import serial  # 延迟导入，模块本身可被 --help / --list 安全使用

        self.port = port
        self.baudrate = int(baudrate)
        self.timeout = float(timeout)
        self.quiet = quiet
        self.seq = 0
        self.decoder = StreamDecoder()
        self.ser = serial.Serial(port, self.baudrate, timeout=0)

    def close(self):
        try:
            self.ser.close()
        except Exception:
            pass

    def _next_seq(self):
        self.seq = self.seq % 255 + 1
        return self.seq

    def log(self, text):
        if not self.quiet:
            print(text, flush=True)

    def send_raw(self, cmd_id, data, seq=None, wait=True):
        """发送任意 data 的帧；wait=True 时等待并打印下一帧。"""
        seq = self._next_seq() if seq is None else int(seq) & 0xFF
        raw = encode_frame(seq, cmd_id, data)
        self.ser.write(raw)
        self.log(f"TX seq={seq} cmd_id=0x{cmd_id:04x} len={len(data)} "
                 f"data={bytes(data).hex(' ')}")
        self.log(f"TX raw={raw.hex(' ')}")
        if not wait:
            return seq, None
        frame = self.read_frame(self.timeout)
        if frame is None:
            self.log(f"TIMEOUT {self.timeout:.1f}s 无响应")
            return seq, None
        r_seq, r_cmd, r_data, _r_raw = frame
        self.log(f"RESULT cmd_id=0x{r_cmd:04x}:\n{describe_result(r_data)}")
        return seq, r_data

    def request(self, task, l=None, height=None, timeout=None, seq=None,
                wait=True, batch=None, item=None):
        """发送一个任务请求；wait=True 时等待并打印结果帧。"""
        req = build_request(task, l=l, height=height, batch=batch, item=item)
        seq = self._next_seq() if seq is None else int(seq) & 0xFF
        raw = encode_frame(seq, CMD_REQUEST, req)
        self.ser.write(raw)
        self.log(f"TX seq={seq} cmd_id=0x{CMD_REQUEST:04x} {describe_request(req)}")
        self.log(f"TX raw={raw.hex(' ')}")
        if not wait:
            return seq, None
        timeout = self.timeout if timeout is None else float(timeout)
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.log(f"TIMEOUT 等待结果 {timeout:.1f}s 无响应")
                return seq, None
            frame = self.read_frame(remaining)
            if frame is None:
                self.log(f"TIMEOUT 等待结果 {timeout:.1f}s 无响应")
                return seq, None
            r_seq, cmd_id, data, _raw = frame
            if cmd_id != CMD_RESULT:
                self.log(f"忽略非结果帧 cmd_id=0x{cmd_id:04x}")
                continue
            self.log("RESULT:\n" + describe_result(data))
            return seq, data

    def read_frame(self, timeout):
        """等待一帧；返回 (seq, cmd_id, data, raw) 或 None。"""
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            chunk = self.ser.read(4096)
            if chunk:
                frames = self.decoder.feed(chunk)
                self.log(f"RX raw={chunk.hex(' ')}")
                if frames:
                    for f in frames:
                        seq, cmd_id, data, raw = f
                        self.log(f"RX seq={seq} cmd_id=0x{cmd_id:04x} "
                                 f"len={len(data)} raw={raw.hex(' ')}")
                    return frames[0]
            if time.monotonic() >= deadline:
                return None
            time.sleep(0.005)


def main(argv=None):
    ap = argparse.ArgumentParser(description="模拟电控：按协议发送请求并打印收发字节")
    ap.add_argument("--port", help="串口，如 COM3 或 /dev/ttyUSB0")
    ap.add_argument("--baudrate", type=int, default=115200)
    ap.add_argument("--timeout", type=float, default=15.0,
                    help="等待一帧结果的超时时间（秒）")
    ap.add_argument("--task", choices=["scan", "turntable", "pose", "all"],
                    default="scan", help="要发送的任务；all 依次发三个任务")
    ap.add_argument("--batch", type=int, default=None,
                    help="任务2的第几批 i（1..2，缺省 1）")
    ap.add_argument("--item", type=int, default=None,
                    help="任务2该批第几次 j（1..3，缺省 1）")
    ap.add_argument("--l", type=int, default=None, help="任务3的 l（mm）")
    ap.add_argument("--height", type=int, default=None, help="任务3的相机高度 h（mm）")
    ap.add_argument("--repeat", type=int, default=1, help="重复次数")
    ap.add_argument("--interval", type=float, default=0.5,
                    help="重复之间的间隔秒数")
    ap.add_argument("--seq", type=int, default=None,
                    help="指定首次请求的 seq（缺省自动 1..255）")
    ap.add_argument("--raw",
                    help="直接发送原始 data 十六进制（如 01 或 03 6400f401），跳过任务构造")
    ap.add_argument("--cmd", type=lambda s: int(s, 0), default=CMD_REQUEST,
                    help="与 --raw 搭配的 cmd_id，缺省 0x0010")
    ap.add_argument("--no-wait", action="store_true", help="发送后不等待结果")
    ap.add_argument("--list", action="store_true", help="只打印任务说明，不打开串口")
    args = ap.parse_args(argv)

    if args.list:
        print("任务码: 1=scan 2=turntable 3=pose")
        print("任务2请求带 --batch i --item j（1-based）")
        print("示例: python tools/mock_controller.py --port COM3 --task turntable --batch 1 --item 2")
        print("示例: python tools/mock_controller.py --port COM3 --task pose --l 100 --height 500")
        return 0

    if not args.port:
        if args.raw:
            try:
                data = bytes.fromhex(args.raw)
            except ValueError as exc:
                print(f"错误：--raw 不是合法十六进制：{exc}", file=sys.stderr)
                return 2
            print(encode_frame(1, args.cmd, data).hex(" "))
            return 0
        print("错误：需要 --port（或配合 --raw / --list 离线查看）", file=sys.stderr)
        return 2

    ctl = MockController(args.port, args.baudrate, args.timeout)
    try:
        if args.raw:
            try:
                data = bytes.fromhex(args.raw)
            except ValueError as exc:
                print(f"错误：--raw 不是合法十六进制：{exc}", file=sys.stderr)
                return 2
            seq, result = ctl.send_raw(args.cmd, data, seq=args.seq,
                                       wait=not args.no_wait)
            return 0 if (result is not None or args.no_wait) else 1

        tasks = ([TASK_SCAN, TASK_TURNTABLE, TASK_POSE]
                 if args.task == "all" else [TASK_CODES[args.task]])
        failures = 0
        for i in range(max(1, args.repeat)):
            if i:
                time.sleep(max(0.0, args.interval))
            for task in tasks:
                first = i == 0 and task == tasks[0]
                seq, result = ctl.request(
                    task, l=args.l, height=args.height,
                    batch=args.batch, item=args.item,
                    seq=args.seq if first else None,
                    wait=not args.no_wait)
                if not args.no_wait and result is None:
                    failures += 1
        return 1 if failures else 0
    finally:
        ctl.close()


if __name__ == "__main__":
    raise SystemExit(main())
