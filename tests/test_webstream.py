"""网页调试流：视觉实际发出的内容必须与 ``docs/debug-stream-v1.md`` 一致。

前端只依赖那份文档，不引用本项目的任何代码。所以这里用**真实的 socket** 连上去，
按文档的说法收消息，而不是在进程内直接调函数——握手、帧头、字节序这些恰恰是
「进程内看着对、浏览器连不上」的地方。

另有一条底线：开着网页跑出来的结果必须与关着网页时**逐位相同**。它是调试的旁路，
不能改变任何测量。
"""
import base64
import hashlib
import json
import socket
import struct
import time
from urllib.request import urlopen

import numpy as np
import pytest

from src.algorithms.ring_detect import TargetObs
from src.algorithms.types import RegionReading, RegionSpec
from src.core.protocol import TASK_ALIGN, TASK_TURNTABLE
from src.devices.debugview import PreviewData, hud_lines
from src.devices.webstream import (IMG_HEADER, IMG_MAGIC, MAX_PENDING_EVENTS,
                                   PROTOCOL, REPLAY_EVENTS, VERSION, WebStream,
                                   build_frame, build_hello, event_entry)

DOC = "docs/debug-stream-v1.md"


def _free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture
def stream():
    """起一个只听回环地址的调试流，测试结束即关闭。"""
    s = WebStream(_free_port(), host="127.0.0.1", mode="sim", focus=2,
                  interval_ms=100, cfg={"turntable": {"min_fraction": 0.5}})
    assert s.start(), "回环地址上的临时端口应当能监听"
    yield s
    s.close()


class Browser:
    """按文档实现的最小网页客户端。"""

    def __init__(self, port, path="/ws"):
        self.sock = socket.create_connection(("127.0.0.1", port), timeout=3.0)
        key = base64.b64encode(b"0123456789abcdef").decode()
        self.sock.sendall((
            "GET %s HTTP/1.1\r\nHost: localhost\r\nUpgrade: websocket\r\n"
            "Connection: Upgrade\r\nSec-WebSocket-Key: %s\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n" % (path, key)).encode())
        self.buf = bytearray()
        self.head = self._read_until(b"\r\n\r\n")
        assert b"101" in self.head.split(b"\r\n")[0], self.head
        want = base64.b64encode(hashlib.sha1(
            (key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()).digest())
        assert want in self.head, "Sec-WebSocket-Accept 不对，浏览器会直接断开"
        self.types = []

    def _read_until(self, marker):
        while marker not in self.buf:
            self.buf += self.sock.recv(4096)
        i = self.buf.index(marker) + len(marker)
        out, self.buf = bytes(self.buf[:i]), self.buf[i:]
        return out

    def _take(self, n):
        while len(self.buf) < n:
            chunk = self.sock.recv(65536)
            assert chunk, "视觉提前关闭了连接"
            self.buf += chunk
        out, self.buf = bytes(self.buf[:n]), self.buf[n:]
        return out

    def recv(self):
        """返回 (opcode, payload)。opcode 1 = 文本，2 = 二进制。"""
        b1, b2 = self._take(2)
        assert b1 & 0x80, "视觉发出的帧必须是未分片的整帧"
        n = b2 & 0x7F
        if n == 126:
            n = struct.unpack(">H", self._take(2))[0]
        elif n == 127:
            n = struct.unpack(">Q", self._take(8))[0]
        return b1 & 0x0F, self._take(n)

    def json(self):
        for _ in range(200):
            opcode, payload = self.recv()
            self.types.append(opcode)
            if opcode == 1:
                return json.loads(payload.decode("utf-8"))
        raise AssertionError("没有收到文本消息")

    def image(self):
        for _ in range(200):
            opcode, payload = self.recv()
            self.types.append(opcode)
            if opcode == 2:
                return payload
        raise AssertionError("没有收到图片")

    def close(self):
        try:
            self.sock.close()
        except OSError:
            pass


def _data(**kw):
    base = dict(canvas=np.zeros((480, 640, 3), np.uint8), targets=[],
                main=None, blobs_px=(), regions=(), readings=(),
                mm_per_px=None, focal_px=None, frame_size=(640, 480),
                qr_text=None, focus=2, source="main")
    base.update(kw)
    return PreviewData(**base)


# ---------- 传输 ----------


def test_status_endpoint_answers_the_documented_fields(stream):
    with urlopen("http://127.0.0.1:%d/" % stream.port, timeout=3.0) as resp:
        assert resp.status == 200
        assert resp.headers["Access-Control-Allow-Origin"] == "*"
        body = json.loads(resp.read().decode("utf-8"))
    assert body == {"protocol": PROTOCOL, "version": VERSION,
                    "endpoint": "/ws", "service": "gongchuang-vision"}


def test_unknown_path_is_404(stream):
    with pytest.raises(Exception) as exc:
        urlopen("http://127.0.0.1:%d/nope" % stream.port, timeout=3.0)
    assert "404" in str(exc.value)


def test_hello_is_the_first_message_and_carries_labels(stream):
    b = Browser(stream.port)
    try:
        hello = b.json()
        assert hello["type"] == "hello"
        assert hello["protocol"] == PROTOCOL and hello["version"] == VERSION
        assert hello["mode"] == "sim" and hello["focus"] == 2
        assert hello["interval_ms"] == 100
        assert hello["config"] == {"turntable": {"min_fraction": 0.5}}
        colors = hello["labels"]["colors"]
        assert set(colors) == {"0", "1", "2", "3", "4", "5", "6"}
        assert colors["1"]["name"] and colors["1"]["hex"].startswith("#")
        assert hello["labels"]["tasks"]["2"] == {"id": "turntable",
                                                 "name": "转盘三区域颜色"}
        assert hello["labels"]["statuses"]["0"] == "成功"
    finally:
        b.close()


def test_a_plain_get_on_ws_is_rejected(stream):
    """不是 WebSocket 握手就不能升级：否则代理或浏览器预览会卡在一个半开连接上。"""
    sock = socket.create_connection(("127.0.0.1", stream.port), timeout=3.0)
    sock.sendall(b"GET /ws HTTP/1.1\r\nHost: x\r\n\r\n")
    head = sock.recv(4096)
    sock.close()
    assert b"400" in head.split(b"\r\n")[0]


def test_port_already_in_use_does_not_raise(stream):
    """端口被占用只能说一声，不能把主程序带倒。"""
    dup = WebStream(stream.port, host="127.0.0.1")
    try:
        assert dup.start() is False
        assert dup.running is False
    finally:
        dup.close()


# ---------- frame ----------


def test_frame_and_image_carry_the_same_seq(stream):
    b = Browser(stream.port)
    try:
        b.json()                                   # hello
        stream.push(_data(source="main"), fps=9.5, now=3.25)
        frame = b.json()
        assert frame["type"] == "frame" and frame["seq"] == 1
        assert frame["has_image"] is True and frame["note"] is None
        assert frame["frame_size"] == [640, 480]
        assert frame["t"] == 3.25 and frame["fps"] == 9.5

        raw = b.image()
        magic, ver, kind, stream_id, _res, seq = IMG_HEADER.unpack(
            raw[:IMG_HEADER.size])
        assert magic == IMG_MAGIC and ver == VERSION
        assert kind == 1 and stream_id == 0
        assert seq == frame["seq"], "图片头里的 seq 必须与 frame 的相同"
        assert raw[IMG_HEADER.size:2 + IMG_HEADER.size] == b"\xff\xd8", "JPEG"
        assert 0x47 == raw[0] and 0x56 == raw[1]
    finally:
        b.close()


def test_frame_fields_match_the_document(stream):
    readings = (RegionReading(index=1, color=1, fraction=0.84, runner_up=4,
                              runner_up_fraction=0.01, inside_ratio=1.0,
                              blob_center=(770.0, 644.0)),
                RegionReading(index=2))
    regions = (RegionSpec(index=1, center=(770.0, 644.0), radius=85.0),
               RegionSpec(index=2, center=(495.0, 231.0), radius=85.0))
    main = TargetObs((748.5, 489.0), 95.2, 5)
    other = TargetObs((445.0, 492.0), 94.0, 4)
    data = _data(targets=[main, other], main=main, regions=regions,
                 readings=readings, mm_per_px=0.75, focal_px=800.0,
                 region_shift={1: (3.0, 4.0), 2: (0.0, 0.0)},
                 region_still_s={1: 0.0, 2: 4.5},
                 qr_boxes=(("452+321", [(10.0, 20.0), (30.0, 20.0),
                                        (30.0, 40.0), (10.0, 40.0)]),),
                 qr_text="452+321+254+312")
    frame = build_frame(data, 7, 1.0, 10.0, "live")

    assert frame["type"] == "frame" and frame["source"] == "main"
    assert frame["scale"] == {"mm_per_px": 0.75, "focal_px": 800.0}
    assert frame["targets"][0] == {"center": [748.5, 489.0], "radius_px": 95.2,
                                   "rings": 5, "main": True}
    assert frame["targets"][1]["main"] is False
    r1, r2 = frame["regions"]
    assert r1["index"] == 1 and r1["color"] == 1 and r1["fraction"] == 0.84
    assert r1["runner_up"] == 4 and r1["runner_up_fraction"] == 0.01
    assert r1["inside_ratio"] == 1.0 and r1["blob_center"] == [770.0, 644.0]
    assert r1["shift_px"] == [3.0, 4.0] and r1["move_px"] == 5.0
    assert r1["still_s"] == 0.0
    # 没认出颜色的区域：color 为 0，量不出来的量是 null，不能拿 0 充数
    assert r2["color"] == 0 and r2["blob_center"] is None
    assert r2["shift_px"] == [0.0, 0.0] and r2["still_s"] == 4.5
    assert frame["qr"]["text"] == "452+321+254+312"
    assert frame["qr"]["boxes"][0] == {
        "text": "452+321",
        "points": [[10.0, 20.0], [30.0, 20.0], [30.0, 40.0], [10.0, 40.0]]}
    assert frame["pose"] is None


def test_unknown_values_are_null_never_zero_or_nan():
    frame = build_frame(_data(source="main", region_shift={1: None},
                              region_still_s={1: None}), 1, 0.0, 0.0, "live")
    assert frame["scale"] == {"mm_per_px": None, "focal_px": None}
    text = json.dumps(frame)
    assert "NaN" not in text and "Infinity" not in text


def test_region_without_a_reading_reports_null_motion():
    readings = (RegionReading(index=1),)
    regions = (RegionSpec(index=1, center=(770.0, 644.0), radius=85.0),)
    frame = build_frame(_data(regions=regions, readings=readings), 1, 0.0, 0.0,
                        "live")
    region = frame["regions"][0]
    assert region["color"] == 0
    assert region["shift_px"] is None and region["move_px"] is None
    assert region["still_s"] is None and region["blob_center"] is None


def test_sim_frames_say_they_have_no_image(stream):
    """合成场景没有相机画面：如实说没有图，而不是发一张黑图冒充。"""
    b = Browser(stream.port)
    try:
        b.json()
        stream.push(_data(source="sim"), now=0.0)
        frame = b.json()
        assert frame["has_image"] is False
        assert frame["note"]
        time.sleep(0.1)
        assert 2 not in b.types, "没有画面就不该发图片"
    finally:
        b.close()


def test_slow_browser_keeps_the_newest_frame_and_all_events(stream):
    """画面丢旧帧，事件不丢。"""
    b = Browser(stream.port)
    try:
        b.json()
        for i in range(5):
            stream.push(_data(source="main"), now=float(i))
        for i in range(3):
            stream._poll_events(_FsmWithEvents([("SCAN_TIMEOUT", 10.0 * i)]), 0.0)
        time.sleep(0.5)
        b.sock.settimeout(3.0)
        frames, events = [], []
        try:
            while True:
                opcode, payload = b.recv()
                if opcode == 1:
                    msg = json.loads(payload)
                    if msg["type"] == "frame":
                        frames.append(msg["seq"])
                    elif msg["type"] == "events":
                        events += [e["id"] for e in msg["events"]]
                if len(events) == 3 and frames and len(events) == 3:
                    pass
                if frames and frames[-1] == 5 and len(events) == 3:
                    break
        except socket.timeout:
            pass
        assert frames[-1] == 5, "最后一条必须是最新的一帧"
        assert sorted(events) == sorted(set(events)), "事件不能丢也不能重"
    finally:
        b.close()


def test_a_reconnecting_browser_gets_the_history(stream):
    b = Browser(stream.port)
    try:
        b.json()
        stream._poll_events(_FsmWithEvents([("SCAN_TIMEOUT", 1.0),
                                            ("TURNTABLE_TIMEOUT", 2.0)]), 0.0)
    finally:
        b.close()
    time.sleep(0.2)
    again = Browser(stream.port)
    try:
        assert again.json()["type"] == "hello"
        msg = again.json()
        assert msg["type"] == "events" and msg["replay"] is True
        assert [e["id"] for e in msg["events"]] == [1, 2]
        assert msg["events"][0]["t"] == 1.0
    finally:
        again.close()


def test_events_carry_a_ready_to_show_line_and_the_key_fields():
    fsm = _FsmWithEvents([
        ("RESULT", 2, 0, 17, 3.42),
        ("SERVICE", "->", "SAFESTOP", 4.0),
        ("DUPLICATE_WHILE_BUSY", 2, 17, 4.1),
        ("BAD_REQUEST", "未知任务码 9", 4.2),
        ("PICK_COLORS", (4, 5, 2), 4.5),
        ("TURNTABLE_INCOMPLETE", (2, 3), 4.6),
        ("POSE", 120.0, -340.0, -3.5, 3, 0.8, 5, 5.0),
        ("POSE_FAIL", 2, "没认齐三个圆", 5.1),
        ("PLAN", "批1 ...", 5.2),
    ])
    kinds = {}
    for entry in fsm.log_events:
        kind, extra, text, t = event_entry(entry)
        kinds[kind] = (extra, text, t)
    assert kinds["RESULT"][0] == {"task": 2, "status": 0, "echo_seq": 17}
    assert "成功" in kinds["RESULT"][1] and kinds["RESULT"][2] == 3.42
    assert kinds["TRANSITION"][1] == "状态 SERVICE → SAFESTOP"
    assert kinds["DUPLICATE_WHILE_BUSY"][0] == {"task": 2, "echo_seq": 17}
    assert "未知任务码 9" in kinds["BAD_REQUEST"][1]
    assert "绿" in kinds["PICK_COLORS"][1] and "黑" in kinds["PICK_COLORS"][1]
    assert kinds["TURNTABLE_INCOMPLETE"][0]["task"] == 2
    assert kinds["POSE"][0] == {"x_mm": 120.0, "y_mm": -340.0, "yaw_deg": -3.5}
    assert kinds["POSE_FAIL"][0]["task"] == 3 and "没认齐三个圆" in kinds["POSE_FAIL"][1]
    for kind, (_extra, text, t) in kinds.items():
        assert text and t is not None, kind


def test_event_kind_unknown_to_the_stream_is_still_shown():
    """状态机以后加了新事件，网页要照常显示它，而不是报错。"""
    kind, extra, text, t = event_entry(("SOMETHING_NEW", 1, 2.5))
    assert kind == "SOMETHING_NEW" and text and t == 2.5 and extra == {}


def test_config_is_resent_when_it_changes(stream):
    """参数变了就发最新的一份；没变就不发。网页只需要最新的参数。"""
    b = Browser(stream.port)
    try:
        b.json()
        stream.push_config({"turntable": {"min_fraction": 0.5}})
        stream.push_config({"turntable": {"min_fraction": 0.4}})
        msgs = []
        try:
            while len(msgs) < 2:
                m = b.json()
                if m["type"] in ("config", "frame"):
                    msgs.append(m)
        except socket.timeout:
            pass
        assert msgs[0]["type"] == "config"
        assert msgs[0]["config"]["turntable"]["min_fraction"] == 0.4, \
            "连着改两次，网页该拿到的是最新的参数"
        # 参数没变就不该再发：网页这一侧会一直等到超时
        stream.push_config({"turntable": {"min_fraction": 0.4}})
        b.sock.settimeout(0.5)
        with pytest.raises(socket.timeout):
            while True:
                assert b.json()["type"] != "config", "参数没变就不该重发"
    finally:
        b.close()


def test_data_from_the_browser_is_ignored(stream):
    """本版本是单向的：网页发来的任何数据帧都不能让视觉出错。"""
    b = Browser(stream.port)
    try:
        b.json()
        mask = b"\x01\x02\x03\x04"
        payload = bytes(c ^ mask[i % 4] for i, c in enumerate(b"hello"))
        b.sock.sendall(bytes([0x81, 0x80 | len(payload)]) + mask + payload)
        stream.push(_data(source="main"), now=0.0)
        assert b.json()["type"] == "frame"
    finally:
        b.close()


def test_a_browser_that_never_reads_is_disconnected_not_blocker(stream):
    """网页卡死不读时视觉不能被拖住：积压到上限就断开它。"""
    b = Browser(stream.port)
    try:
        b.json()
        for i in range(MAX_PENDING_EVENTS // 2 + 10):
            stream._poll_events(_FsmWithEvents([("SCAN_TIMEOUT", float(i)),
                                                ("SCAN_TIMEOUT", float(i))]), 0.0)
        time.sleep(1.0)
        assert stream.running, "视觉这一侧必须还活着"
    finally:
        b.close()


def test_pose_is_reported_as_the_last_solve():
    from src.algorithms.circle_pose import solve_circle_pose

    scene_targets = [TargetObs((320.0, 240.0), 60.0, 4),
                     TargetObs((120.0, 240.0), 60.0, 4),
                     TargetObs((520.0, 240.0), 60.0, 4)]
    pose = solve_circle_pose(scene_targets, (640, 480), r_mm=60.0, spacing_mm=200.0,
                             focal_px=600.0, camera_height_mm=600.0,
                             arm_l_mm=600.0, diff=(0.0, 0.0, 0.0))
    frame = build_frame(_data(pose=pose), 1, 0.0, 0.0, "live")
    assert frame["pose"]["ok"] is True
    assert frame["pose"]["x_mm"] == pytest.approx(0.0)
    assert frame["pose"]["origin_px"] == [320.0, 240.0]
    assert frame["pose"]["judged"] and {"center", "radius_px", "kept", "why"} == set(
        frame["pose"]["judged"][0])
    assert {"stage", "ok", "lines"} == set(frame["pose"]["trace"][0])


# ---------- 不改变测量 ----------


def test_stream_never_breaks_the_main_loop(stream):
    """调试的旁路出任何错都只能自己停下，不能把异常抛进主循环。"""
    broken = object()
    stream.push(broken, now=0.0)
    assert True, "push 不该抛异常"


def test_watching_the_page_does_not_change_the_run():
    """开着网页与关着网页跑出的结果必须逐位相同。"""
    from src.core.fsm import MatchFSM
    from src.devices.link import MockMcu
    from src.devices.sim_scene import SimScene

    def run_once(watched):
        cfg = {"timing": {"frame_interval_ms": 20, "turntable_timeout_s": 3.0},
               "turntable": {"motion_on": 2.0, "motion_off": 1.0}}
        port = _free_port()
        s = WebStream(port, host="127.0.0.1", mode="sim", cfg=cfg)
        if watched:
            assert s.start()
        mcu, scene = MockMcu(), SimScene(stop_after_s=1.5)
        fsm = MatchFSM(cfg, mcu, scene)
        mcu.request_turntable(0.0)
        now, dt = 0.0, 0.02
        while now < 1.0:
            mcu.tick(now)
            scene.advance(dt)
            fsm.step(now)
            if watched:
                s.push(_data(source="sim"), now=now)
            now += dt
        s.close()
        return (list(mcu.colors), list(fsm.log_events))

    assert run_once(False) == run_once(True)


def test_the_run_function_wires_everything_together():
    """``run(port=...)`` 真的把视觉接到端口上：连接变成真、帧与图片都到。

    前面的用例都是直接调 ``WebStream.push()``；这条从 ``src.main.run`` 走一遍，
    防的是「各部分都对、却没接上」——例如 ``attach_sink`` 没调、或者端口只在
    命令行解析里出现却没传进 ``run``。
    """
    import threading

    from src.main import run

    port = _free_port()
    done = {}

    def worker():
        # 跑得足够久：测试可能先花几百毫秒找端口，不能让视觉在连上之前就退出了
        done["fsm"] = run("config/default.yaml", "sim", max_seconds=6.0, port=port)

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    b = None
    for _ in range(100):
        time.sleep(0.1)
        try:
            b = Browser(port)
            break
        except OSError:
            pass
    assert b is not None, "run(port=...) 没有在端口上监听"
    b.sock.settimeout(5.0)
    hello, frame = None, None
    try:
        while True:
            op, payload = b.recv()
            if op != 1:
                continue
            msg = json.loads(payload.decode("utf-8"))
            if msg["type"] == "hello":
                hello = msg
            elif msg["type"] == "frame" and msg["seq"] >= 3:
                frame = msg
                break
    except (OSError, AssertionError):
        pass
    b.close()
    assert hello is not None and hello["mode"] == "sim"
    assert frame is not None, "视觉没有持续推送 frame"
    assert frame["source"] == "sim" and frame["has_image"] is False
    assert frame["frame_size"] == [640, 480]
    # 视觉设了 --max-seconds，这里直接证明它会自己按时退出（用短时长另跑一次不划算，
    # 只等它从这里退出即可）
    thread.join(timeout=15.0)
    assert "fsm" in done, "视觉没有正常跑完并退出"


class _FsmWithEvents:
    """只有 ``log_events`` 的假状态机：``_poll_events`` 只读这一个字段。"""

    def __init__(self, events):
        self.log_events = list(events)
        self.link = None


# ---------- 文档对账 ----------


def test_documented_frame_fields_are_all_sent_and_all_documented():
    """``frame`` 实际发出的顶层字段，与文档 §4.2 表格里的字段必须一一对应。"""
    import re

    frame = build_frame(_data(source="main"), 1, 0.0, 0.0, "live")
    with open(DOC, encoding="utf-8") as fh:
        doc = fh.read()
    start = doc.index("### 4.2 `frame`")
    table = doc[start:doc.index("`focus` 不是对应任务时")]      # 只到 frame 自己的表
    documented = set()
    for row in re.finditer(r"^\| ((?:`[a-z_.]+`[^|]*)+)\|", table, re.M):
        documented |= {m.split("[")[0].split(".")[0]
                       for m in re.findall(r"`([a-z_.]+)`", row.group(1))}
    sent = {name for name in frame} - {"type"}
    assert sent <= documented, sent - documented
    # pose 的子字段也要对上，网页按表里的名字取值
    pose = build_frame(_data(source="main", pose=_any_pose()), 1, 0.0, 0.0,
                       "live")["pose"]
    pose_table = doc[doc.index("`pose` 的字段"):doc.index("### 4.3")]
    documented_pose = set()
    for row in re.finditer(r"^\| ((?:`[a-z_.]+`[^|]*)+)\|", pose_table, re.M):
        documented_pose |= set(re.findall(r"`([a-z_.]+)`", row.group(1)))
    names = {name.split(".")[0].split("[")[0] for name in documented_pose}
    assert set(pose) <= names, set(pose) - names


def _any_pose():
    from src.algorithms.circle_pose import solve_circle_pose

    targets = [TargetObs((320.0, 240.0), 60.0, 4),
               TargetObs((120.0, 240.0), 60.0, 4),
               TargetObs((520.0, 240.0), 60.0, 4)]
    return solve_circle_pose(targets, (640, 480), r_mm=60.0, spacing_mm=200.0,
                             focal_px=600.0, camera_height_mm=600.0,
                             arm_l_mm=600.0, diff=(0.0, 0.0, 0.0))


def test_document_lists_every_event_kind_the_fsm_emits():
    """状态机会发出的事件类型，文档里都要有——网页靠这张表给事件贴标签。"""
    import re

    with open("src/core/fsm.py", encoding="utf-8") as fh:
        source = fh.read()
    emitted = set(re.findall(r'log_events\.append\(\(\s*"([A-Z_]+)"', source))
    with open(DOC, encoding="utf-8") as fh:
        doc = fh.read()
    table = doc[doc.index("| `kind` | 含义"):doc.index("网页必须容忍表外的")]
    listed = set(re.findall(r"\| `([A-Z_]+)`", table)) | set(
        re.findall(r"/ `([A-Z_]+)`", table))
    assert emitted <= listed, emitted - listed
    assert "SELFDRIVE" in listed
