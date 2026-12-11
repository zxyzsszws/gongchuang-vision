"""状态机测试（V2.2.0 语义）。

V2.2.0 的视觉是**按需应答的测量仪器**：只有 SERVICE（随时待命）与 SAFESTOP
（双方实现明显对不上）两个状态。没有心跳、没有周期上报、没有 done。

这里测的是新契约里真正重要的东西：

- 只在收到请求时发帧，其余时间一片安静；
- 三条任务各自的返回体与状态码；
- 同一个 seq 的重复请求要原样重发上一次的结果，不重新测；
- 转盘要等到停稳才答，等不到就超时回「没准备好」；
- 连续不合法请求才进安全停止，偶发一次不算。
"""
import struct

import pytest
import yaml

from src.core.fsm import MatchFSM
from src.core.protocol import (CMD_REQUEST, CMD_RESULT, ST_BAD_REQUEST,
                              ST_NOT_READY, ST_OK, ST_UNSOLVABLE, TASK_ALIGN,
                              TASK_SCAN, TASK_TURNTABLE, Frame, REQ_LEN)
from src.core.protocol import RETIRED_CMDS
from src.devices.sim_scene import SimScene
from tests.conftest import repo_path


def _cfg():
    with open(repo_path("config", "default.yaml"), encoding="utf-8") as fh:
        return yaml.safe_load(fh)


class FakeLink:
    """可编程链路：记录视觉发出的帧，``poll`` 依次交付电控发来的请求。"""

    def __init__(self):
        self.sent = []
        self.rx = []

    def send(self, frame):
        self.sent.append(frame)

    def poll(self):
        return self.rx.pop(0) if self.rx else None

    def tick(self, now):
        pass

    def results(self):
        return [f for f in self.sent if f.cmd_id == CMD_RESULT]

    def last(self):
        return self.results()[-1]

    def push(self, frame):
        self.rx.append(frame)


def _fsm(link, scene=None):
    return MatchFSM(_cfg(), link, scene if scene is not None else SimScene())


def _req(task, seq=1, payload=b""):
    return Frame(seq, CMD_REQUEST, bytes((task,)) + bytes(payload))


def _parse(frame):
    """把结果帧拆成 (echo_seq, task, status, body)。"""
    assert frame.data[:1], "结果帧至少要有 echo_seq"
    return frame.data[0], frame.data[1], frame.data[2], frame.data[3:]


def _run(fsm, seconds=1.0, dt=0.02, start=0.0):
    now = start
    end = start + seconds
    while now < end:
        fsm.step(now)
        if fsm.state == "SAFESTOP":
            break
        now += dt
    return now


# ---------- 基本契约 ----------

def test_starts_in_service_and_stays_quiet():
    """开机即待命：没有请求就一帧都不发。

    这是 V2.2.0 最重要的一条——上一版在这里会每 50ms 发两帧。
    """
    link = FakeLink()
    fsm = _fsm(link)
    assert fsm.state == "SERVICE"
    _run(fsm, seconds=3.0)
    assert link.sent == [], "没人问就不该说话"


def test_step_returns_the_state_name():
    link = FakeLink()
    fsm = _fsm(link)
    assert fsm.step(0.0) == "SERVICE"


def test_retired_commands_are_silently_dropped():
    """旧版命令码一律静默丢弃：不报错、不改变状态、不回任何帧。"""
    link = FakeLink()
    fsm = _fsm(link)
    for cmd in sorted(RETIRED_CMDS):
        link.push(Frame(1, cmd, b"\x01\x02"))
    _run(fsm, seconds=0.5)
    assert link.sent == []
    assert fsm.state == "SERVICE"


# ---------- 任务 1：扫码 ----------

def test_scan_returns_the_plan_in_one_round_trip():
    link = FakeLink()
    fsm = _fsm(link, SimScene(qr_at_frame=1))
    link.push(_req(TASK_SCAN, seq=7))
    fsm.step(0.0)

    echo, task, status, body = _parse(link.last())
    assert (echo, task, status) == (7, TASK_SCAN, ST_OK)
    assert len(body) == 16, "任务计划固定 16 字节"
    assert body[:3] == bytes((4, 5, 2)), "前 3 字节是第一批颜色"


def test_scan_stays_quiet_while_it_has_nothing_to_say():
    """还没扫到码时先不说话，等到扫到或超时再回一帧。

    为什么不是「立刻回一帧没准备好」：那样电控会立刻换新 seq 再问一次，扫码窗口
    被无限重开，永远等不到「看一眼」的时间。一次请求只回一帧，才是真正的
    「一问一答」。
    """
    link = FakeLink()
    fsm = _fsm(link, SimScene(qr_at_frame=999))
    link.push(_req(TASK_SCAN))
    fsm.step(0.0)
    assert link.sent == [], "码还没读到就不该发帧"
    assert fsm._job is not None, "作业要挂着，等超时或读到码"


def test_inconsistent_qr_is_rejected_not_guessed():
    """二维码内容不自洽时绝不回一份计划——那会让车开到错的靶位且不报错。"""
    link = FakeLink()
    scene = SimScene(qr_at_frame=1)
    scene.qr = lambda: "452+321+254+612"      # 第二批颜色 6 在第一批里找不到
    fsm = _fsm(link, scene)
    link.push(_req(TASK_SCAN))
    fsm.step(0.0)
    assert _parse(link.last())[2] == ST_NOT_READY
    assert any(e[0] == "PLAN_REJECTED" for e in fsm.log_events)


def test_scan_times_out_instead_of_silence():
    """一直扫不到也必须有尽头：超时回一帧，不让电控无限等。"""
    link = FakeLink()
    fsm = _fsm(link, SimScene(qr_at_frame=999))
    cfg_timeout = fsm.cfg["timing"]["scan_timeout_s"]
    link.push(_req(TASK_SCAN))
    _run(fsm, seconds=cfg_timeout + 0.5)
    assert len(link.results()) == 1, "超时之后只回一帧，之后继续沉默"
    assert _parse(link.last())[2] == ST_NOT_READY
    assert any(e[0] == "SCAN_TIMEOUT" for e in fsm.log_events)


def test_scan_timeout_is_read_as_seconds_not_milliseconds():
    """3s 的扫码超时不能被当成 3ms——那样一发请求就立刻失败，永远扫不到码。"""
    link = FakeLink()
    fsm = _fsm(link, SimScene(qr_at_frame=999))
    link.push(_req(TASK_SCAN))
    fsm.step(0.0)
    _run(fsm, seconds=2.5, start=0.02)
    assert link.results() == [], "2.5s 时还没到 3s 超时"
    assert not any(e[0] == "SCAN_TIMEOUT" for e in fsm.log_events)


# ---------- 任务 2：转盘三个区域的颜色 ----------

def _turntable_scene(stop_after_s=1.0):
    """转盘先转一阵再停；停机时三个工位正好落在 1、2、3 号区域上。"""
    return SimScene(station_colors=(4, 5, 2), omega01=600,
                    stop_after_s=stop_after_s, jitter_px=0.0)


def test_turntable_answers_once_it_stops():
    """先转后停：停机之后才回颜色，按 1、2、3 号区域的顺序。"""
    link = FakeLink()
    scene = _turntable_scene(stop_after_s=0.6)
    fsm = _fsm(link, scene)
    fsm.cfg["timing"]["turntable_timeout_s"] = 3.0

    link.push(_req(TASK_TURNTABLE, seq=3))
    now = 0.0
    while now < 2.0 and not link.results():
        fsm.step(now)
        scene.advance(0.02)
        now += 0.02

    assert link.results(), "转盘停下后必须有应答"
    echo, task, status, body = _parse(link.last())
    assert (echo, task, status) == (3, TASK_TURNTABLE, ST_OK)
    assert body == bytes((4, 5, 2)), "三个区域按 1、2、3 号顺序各一个颜色"
    assert len(link.last().data) == 6


def test_turntable_does_not_answer_while_still_moving():
    """转着的时候不能答：答早了电控会照着错颜色去取。"""
    link = FakeLink()
    scene = SimScene(station_colors=(4, 5, 2), omega01=600,
                     stop_after_s=None, jitter_px=0.0)      # 一直转
    fsm = _fsm(link, scene)
    fsm.cfg["timing"]["turntable_timeout_s"] = 0.8

    link.push(_req(TASK_TURNTABLE))
    now = 0.0
    while now < 0.7:
        fsm.step(now)
        scene.advance(0.02)
        now += 0.02
    assert link.results() == [], "还在转，不该有结果"


def test_turntable_ignores_a_stop_that_happened_before_the_request():
    """请求到达时转盘已经停着：这一次停止不算，要等它再转、再停。

    合成场景里转盘从头到尾不动，所以永远等不到「运动 → 静止」，只能超时。
    """
    link = FakeLink()
    scene = _turntable_scene(stop_after_s=0.0)     # 一开始就停着
    fsm = _fsm(link, scene)
    fsm.cfg["timing"]["turntable_timeout_s"] = 0.5

    link.push(_req(TASK_TURNTABLE))
    now = 0.0
    while now < 1.0 and not link.results():
        fsm.step(now)
        scene.advance(0.02)
        now += 0.02

    echo, task, status, body = _parse(link.last())
    assert (task, status) == (TASK_TURNTABLE, ST_NOT_READY)
    assert body == b"\x00\x00\x00", "失败帧也要按 RES_LEN 补齐，只填 0"
    assert any(e[0] == "TURNTABLE_TIMEOUT" for e in fsm.log_events)


def test_turntable_times_out_when_never_stopping():
    """一直不停就超时回「没准备好」：电控据此决定重发还是放弃。"""
    link = FakeLink()
    scene = SimScene(station_colors=(4, 5, 2), omega01=600,
                     stop_after_s=None, jitter_px=0.0)
    fsm = _fsm(link, scene)
    fsm.cfg["timing"]["turntable_timeout_s"] = 0.5

    link.push(_req(TASK_TURNTABLE))
    now = 0.0
    while now < 1.0 and not link.results():
        fsm.step(now)
        scene.advance(0.02)
        now += 0.02

    echo, task, status, body = _parse(link.last())
    assert (task, status) == (TASK_TURNTABLE, ST_NOT_READY)
    assert body == b"\x00\x00\x00"
    assert len(link.last().data) == 6
    assert any(e[0] == "TURNTABLE_TIMEOUT" for e in fsm.log_events)


def test_turntable_reset_between_requests():
    """同一个判定器会被复用：新请求必须重新开始，不能沿用上一次的结论。"""
    link = FakeLink()
    scene = _turntable_scene(stop_after_s=0.3)
    fsm = _fsm(link, scene)
    fsm.cfg["timing"]["turntable_timeout_s"] = 3.0

    link.push(_req(TASK_TURNTABLE, seq=1))
    now = 0.0
    while now < 1.5 and not link.results():
        fsm.step(now)
        scene.advance(0.02)
        now += 0.02
    assert len(link.results()) == 1

    # 第二次请求：此刻转盘仍然停着，但判定器必须忘掉「已经见过运动」
    link.push(_req(TASK_TURNTABLE, seq=2))
    fsm.step(now)
    assert len(link.results()) == 1, "已经停着的那一次不该立即作答"
    assert fsm._judge is not None and fsm._judge.seen_motion is False


def test_turntable_reports_not_ready_when_a_region_is_empty():
    """停稳时某个区域没有物料：整帧回「没准备好」，不猜颜色。"""
    link = FakeLink()
    scene = SimScene(station_colors=(4,), omega01=600, stop_after_s=0.3,
                     jitter_px=0.0)          # 只有 1 号工位有物料
    fsm = _fsm(link, scene)
    fsm.cfg["timing"]["turntable_timeout_s"] = 3.0

    link.push(_req(TASK_TURNTABLE))
    now = 0.0
    while now < 1.5 and not link.results():
        fsm.step(now)
        scene.advance(0.02)
        now += 0.02

    echo, task, status, body = _parse(link.last())
    assert (task, status) == (TASK_TURNTABLE, ST_NOT_READY)
    assert any(e[0] == "TURNTABLE_INCOMPLETE" for e in fsm.log_events)


# ---------- 任务 3：三圆位姿 ----------


def _pose_req(l_mm=600, h_mm=600, seq=9):
    return _req(TASK_ALIGN, seq=seq, payload=struct.pack("<HH", l_mm, h_mm))


def _pose_body(link):
    return struct.unpack("<hhh", _parse(link.last())[3])


def test_pose_with_origin_at_the_optical_centre():
    """中间圆正落在光轴上、连线水平：yaw=0，body 原点在 circle 的 +Y 方向 l 处。

    相机相对 machine 原点是 (0, -l, h)，machine 原点就是 body 原点（diff 全 0），
    所以 body 原点在相机正下方偏 +Y（画面下）l。
    """
    link = FakeLink()
    fsm = _fsm(link, SimScene(circle_origin_mm=(0.0, 0.0), jitter_px=0.0))
    link.push(_pose_req())
    fsm.step(0.0)

    echo, task, status, body = _parse(link.last())
    assert (echo, task, status) == (9, TASK_ALIGN, ST_OK)
    assert len(body) == 6
    x_mm, y_mm, yaw01 = struct.unpack("<hhh", body)
    assert abs(x_mm) <= 1 and yaw01 == 0
    assert abs(y_mm - 600) <= 1, f"y={y_mm}，应当是 l"


def test_pose_yaw_follows_the_line_of_centres():
    """连线相对画面左逆时针转 10°，解出的 yaw 就是 10°。"""
    link = FakeLink()
    fsm = _fsm(link, SimScene(circle_origin_mm=(0.0, 0.0), circle_yaw_deg=10.0,
                              jitter_px=0.0))
    link.push(_pose_req())
    fsm.step(0.0)

    _x, _y, yaw01 = _pose_body(link)
    assert abs(yaw01 - 100) <= 2, f"yaw={yaw01 / 10.0}°，应为 10°"


def test_pose_180_degree_ambiguity_picks_the_smaller_yaw():
    """三圆绕中间圆转 180° 后与原来一样，所以有 170° 与 -10° 两个候选。

    纠正场景下误差不至于大到让 yaw 翻过去，因此必须取 |yaw| 小的那个。
    """
    link = FakeLink()
    fsm = _fsm(link, SimScene(circle_origin_mm=(0.0, 0.0), circle_yaw_deg=170.0,
                              jitter_px=0.0))
    link.push(_pose_req())
    fsm.step(0.0)

    _x, _y, yaw01 = _pose_body(link)
    assert abs(yaw01 + 100) <= 2, f"yaw={yaw01 / 10.0}°，应取 -10° 而不是 170°"


def test_pose_subtracts_the_machine_offset():
    """machine 原点相对 body 原点有偏移时，body 的坐标要跟着挪。"""
    link = FakeLink()
    fsm = _fsm(link, SimScene(circle_origin_mm=(0.0, 0.0), jitter_px=0.0))
    fsm.cfg["circle"]["diff_x"] = 30.0
    fsm.cfg["circle"]["diff_y"] = 40.0
    link.push(_pose_req(l_mm=600))
    fsm.step(0.0)

    x_mm, y_mm, _yaw = _pose_body(link)
    # D = (diff_x, diff_y - l) = (30, -560)；body = 相机 - D = (-30, 560)
    assert abs(x_mm + 30) <= 1, f"x={x_mm}"
    assert abs(y_mm - 560) <= 1, f"y={y_mm}"


def test_pose_without_three_circles_reports_not_ready():
    """画面里没有三个圆时必须明确报「没准备好」，不能拿 (0,0) 当答案。"""
    link = FakeLink()
    fsm = _fsm(link, SimScene(circle_origin_mm=None))
    link.push(_pose_req())
    fsm.step(0.0)

    echo, task, status, body = _parse(link.last())
    assert (task, status) == (TASK_ALIGN, ST_NOT_READY)
    assert body == struct.pack("<hhh", 0, 0, 0), "正文仍要有 6 字节，但值为 0"
    assert any(e[0] == "POSE_FAIL" for e in fsm.log_events)


def test_pose_with_zero_height_reports_not_ready():
    """h 填 0 视同没量到：算不出预测半径，也就没有依据筛圆。"""
    link = FakeLink()
    fsm = _fsm(link, SimScene(circle_origin_mm=(0.0, 0.0), jitter_px=0.0))
    link.push(_pose_req(h_mm=0))
    fsm.step(0.0)

    assert _parse(link.last())[2] == ST_NOT_READY
    assert any(e[0] == "POSE_NO_HEIGHT" for e in fsm.log_events)


def test_pose_without_focal_reports_not_ready():
    """没有 focal_px 就没法预测半径，也没有尺度可校验，一律回「没准备好」。"""
    link = FakeLink()
    perceive = {
        "targets": lambda: [],
        "qr": lambda: None,
        "turntable": lambda: ((), 1.0),
        "mm_per_px": None,
        "frame_size": lambda: (640, 480),
    }
    fsm = MatchFSM(_cfg(), link, perceive)
    link.push(_pose_req())
    fsm.step(0.0)

    assert _parse(link.last())[2] == ST_NOT_READY
    assert any(e[0] == "POSE_NO_FOCAL" for e in fsm.log_events)


def test_pose_scale_mismatch_reports_not_ready():
    """配置里的半径与画面不符时，实测尺度与 高度/焦距 会对不上。

    这种错不拦住的话，位置会整体按比例偏而方向完全正常，现场极难发现。
    """
    link = FakeLink()
    fsm = _fsm(link, SimScene(circle_origin_mm=(0.0, 0.0), jitter_px=0.0))
    fsm.cfg["circle"]["r_mm"] = 70.0        # 画面里是 60mm
    link.push(_pose_req())
    fsm.step(0.0)

    assert _parse(link.last())[2] == ST_NOT_READY
    assert any(e[0] == "POSE_FAIL" and "focal_px" in str(e[2])
               for e in fsm.log_events)


def test_pose_wrong_spacing_reports_unsolvable():
    """认到了三个圆，但间距与配置对不上：测到了但不可信，重试没意义。"""
    link = FakeLink()
    fsm = _fsm(link, SimScene(circle_origin_mm=(0.0, 0.0), jitter_px=0.0))
    fsm.cfg["circle"]["spacing_mm"] = 260.0   # 画面里是 200mm
    link.push(_pose_req())
    fsm.step(0.0)

    assert _parse(link.last())[2] == ST_UNSOLVABLE
    assert not any(e[0] == "POSE" for e in fsm.log_events), "不该产出一个假的解"


def test_pose_radius_filter_rejects_wrong_sized_circles():
    """半径离预测值太远的圆一律舍去：h 报大一倍时，三个圆就都认不出来了。"""
    link = FakeLink()
    fsm = _fsm(link, SimScene(circle_origin_mm=(0.0, 0.0), jitter_px=0.0))
    link.push(_pose_req(h_mm=1200))
    fsm.step(0.0)

    assert _parse(link.last())[2] == ST_NOT_READY
    assert any(e[0] == "POSE_FAIL" and "不足 3 个" in str(e[2])
               for e in fsm.log_events)


# ---------- 请求校验 ----------

def test_unknown_task_code_is_a_bad_request():
    link = FakeLink()
    fsm = _fsm(link)
    link.push(Frame(1, CMD_REQUEST, bytes((9,))))
    fsm.step(0.0)
    echo, task, status, _body = _parse(link.last())
    assert status == ST_BAD_REQUEST
    assert task == 9, "回显任务码，便于电控定位是谁发错了"


def test_wrong_payload_length_is_a_bad_request():
    link = FakeLink()
    fsm = _fsm(link)
    link.push(Frame(1, CMD_REQUEST, bytes((TASK_ALIGN, 1, 2))))   # 应为 5 字节
    fsm.step(0.0)
    assert _parse(link.last())[2] == ST_BAD_REQUEST


def test_empty_request_is_a_bad_request():
    link = FakeLink()
    fsm = _fsm(link)
    link.push(Frame(1, CMD_REQUEST, b""))
    fsm.step(0.0)
    assert _parse(link.last())[2] == ST_BAD_REQUEST


def test_a_single_bad_request_does_not_stop_the_vision():
    """偶发一次不合法（多半是断包残帧）不该让整台机器停下来。"""
    link = FakeLink()
    fsm = _fsm(link, SimScene(qr_at_frame=1))
    link.push(Frame(1, CMD_REQUEST, bytes((9,))))
    fsm.step(0.0)
    assert fsm.state == "SERVICE"

    link.push(_req(TASK_SCAN, seq=2))
    fsm.step(0.1)
    assert _parse(link.last())[2] == ST_OK, "之后正常请求仍应被服务"


def test_repeated_bad_requests_lead_to_safestop():
    """连续不合法说明两边实现已经对不上，继续答只会产生垃圾数据。"""
    link = FakeLink()
    fsm = _fsm(link)
    limit = fsm.cfg["timing"]["max_bad_requests"]
    for k in range(limit):
        link.push(Frame(k + 1, CMD_REQUEST, bytes((9,))))
        fsm.step(k * 0.1)
    assert fsm.state == "SAFESTOP"
    assert any(e[0] == "PROTOCOL_MISMATCH" for e in fsm.log_events)


def test_safestop_sends_nothing_more():
    link = FakeLink()
    fsm = _fsm(link)
    fsm._goto("SAFESTOP", 0.0)
    n = len(link.sent)
    link.push(_req(TASK_SCAN))
    _run(fsm, seconds=1.0)
    assert len(link.sent) == n
    assert fsm.state == "SAFESTOP"


def test_a_good_request_resets_the_bad_counter():
    """「连续」才计数：中间成功过一次就该重新计。"""
    link = FakeLink()
    fsm = _fsm(link, SimScene(qr_at_frame=1))
    limit = fsm.cfg["timing"]["max_bad_requests"]
    for k in range(limit - 1):
        link.push(Frame(k + 1, CMD_REQUEST, bytes((9,))))
        fsm.step(k * 0.01)
    link.push(_req(TASK_SCAN, seq=100))
    fsm.step(0.2)
    assert fsm.state == "SERVICE"
    assert _parse(link.last())[2] == ST_OK


# ---------- 重复请求与重发 ----------

def test_duplicate_request_resends_the_same_answer():
    """电控没收到结果而重发同一个请求：原样再发一遍，不重新测。

    内容必须逐字节一致（除了帧自己的 seq），电控按 echo_seq 去重。
    """
    link = FakeLink()
    fsm = _fsm(link, SimScene(qr_at_frame=1))
    link.push(_req(TASK_SCAN, seq=11))
    fsm.step(0.0)
    first = link.last()

    link.push(_req(TASK_SCAN, seq=11))
    fsm.step(0.2)
    assert len(link.results()) == 2
    again = link.last()
    assert again.data == first.data, "重发必须逐字节一致"
    assert again.seq != first.seq, "帧 seq 是视觉自己递增的，要换新的"
    assert fsm.resends == 1
    assert fsm.counts[TASK_SCAN] == 1, "重发不算一次新的测量"


def test_a_bad_request_does_not_clobber_the_cached_answer():
    """一条残帧不该让「原样重发上次结果」失效。

    电控没收到任务 1 的结果、重发原请求之前，中间混进一条坏帧是很常见的
    （断包、噪声）。如果坏帧把缓存答案覆盖掉，电控的重发会被当成全新请求，
    视觉要么重测一遍、要么白等一轮——都表现为「偶发超时」。
    """
    link = FakeLink()
    fsm = _fsm(link, SimScene(qr_at_frame=1))
    link.push(_req(TASK_SCAN, seq=11))
    fsm.step(0.0)
    good = link.last()

    # 中间来一条长度不对的坏帧
    link.push(Frame(77, CMD_REQUEST, bytes((TASK_ALIGN, 1, 2))))
    fsm.step(0.1)
    assert _parse(link.last())[2] == ST_BAD_REQUEST

    # 电控仍没收到任务 1 的结果，重发原请求：必须拿回逐字节相同的答案
    link.push(_req(TASK_SCAN, seq=11))
    fsm.step(0.2)
    assert link.last().data == good.data
    assert fsm.counts[TASK_SCAN] == 1, "重发不该触发第二次测量"


def test_same_seq_with_different_content_is_a_new_request():
    """seq 回绕到同一个值时，内容不同就必须当成新请求。"""
    link = FakeLink()
    fsm = _fsm(link, SimScene(qr_at_frame=1))
    link.push(_req(TASK_SCAN, seq=5))
    fsm.step(0.0)

    link.push(_req(TASK_ALIGN, seq=5, payload=struct.pack("<HH", 600, 600)))
    fsm.step(0.1)
    assert _parse(link.last())[1] == TASK_ALIGN, "不同任务不能被当成重发"


def test_new_request_abandons_the_pending_one():
    """电控改问别的了：旧作业丢掉，不等它了。"""
    link = FakeLink()
    scene = SimScene(station_colors=(4, 5, 2), omega01=600,
                     stop_after_s=None, jitter_px=0.0)
    fsm = _fsm(link, scene)
    link.push(_req(TASK_TURNTABLE, seq=1))
    fsm.step(0.0)
    assert fsm._job is not None
    old = fsm._job

    link.push(_req(TASK_SCAN, seq=2))
    fsm.step(0.1)
    assert fsm._job is not old, "旧作业必须被丢掉"
    assert fsm._job.msg.task == TASK_SCAN, "现在挂着的是新的扫码作业"
    assert any(e[0] == "PICK_COLORS" or e[0] == "TURNTABLE_TIMEOUT"
               for e in fsm.log_events) is False, "旧作业不该再产出结果"


def test_result_frame_is_addressed_to_the_echoed_request():
    link = FakeLink()
    fsm = _fsm(link, SimScene(qr_at_frame=1))
    link.push(_req(TASK_SCAN, seq=200))
    fsm.step(0.0)
    assert link.last().data[0] == 200


def test_every_result_length_matches_the_contract():
    """实际发出的结果帧长度必须等于 RES_LEN 里登记的值。"""
    from src.core.protocol import RES_LEN

    link = FakeLink()
    fsm = _fsm(link, SimScene(qr_at_frame=1, circle_origin_mm=(0.0, 0.0)))
    link.push(_req(TASK_SCAN, seq=1))
    fsm.step(0.0)
    link.push(_req(TASK_ALIGN, seq=2, payload=struct.pack("<HH", 600, 600)))
    fsm.step(0.1)

    seen = {}
    for f in link.results():
        seen[f.data[1]] = len(f.data)
    assert seen[TASK_SCAN] == RES_LEN[TASK_SCAN]
    assert seen[TASK_ALIGN] == RES_LEN[TASK_ALIGN]


def test_requests_are_validated_against_req_len():
    """REQ_LEN 是双方唯一的长度契约，FSM 必须真的照它校验。

    载荷多一字节必须被拒；对本来就有载荷的任务，少一字节也要被拒。
    """
    link = FakeLink()
    fsm = _fsm(link, SimScene(qr_at_frame=1, circle_origin_mm=(0.0, 0.0)))
    for task, want in REQ_LEN.items():
        bad_lengths = {want}                       # 多一字节（want 含任务码）
        if want > 1:
            bad_lengths.add(want - 2)              # 少一字节
        for n in bad_lengths:
            link.push(Frame(1, CMD_REQUEST, bytes((task,)) + bytes(n)))
            fsm.step(0.0)
            assert _parse(link.last())[2] == ST_BAD_REQUEST, (
                f"任务 {task} 的载荷长度 {n + 1} 应被拒（应为 {want}）")


def test_correct_length_is_accepted():
    """长度正确的请求必须被服务，不能因为校验写严了而一律拒绝。"""
    link = FakeLink()
    fsm = _fsm(link, SimScene(qr_at_frame=1, circle_origin_mm=(0.0, 0.0)))
    for task, want in REQ_LEN.items():
        link.push(Frame(1, CMD_REQUEST, bytes((task,)) + bytes(want - 1)))
        fsm.step(0.0)
        assert _parse(link.last())[2] != ST_BAD_REQUEST, f"任务 {task} 被误拒"


# ---------- 过程可见（--trace） ----------

def test_fsm_keeps_the_last_pose_for_the_overlay():
    link = FakeLink()
    fsm = _fsm(link, SimScene(circle_origin_mm=(0.0, 0.0), jitter_px=0.0))
    assert fsm.last_pose is None
    link.push(_pose_req())
    fsm.step(0.0)
    assert fsm.last_pose is not None and fsm.last_pose.ok
    assert fsm.last_pose.trace, "最近一次解算要带着完整过程，叠加图才画得出来"


def test_trace_printer_gets_the_pose_before_the_result_is_sent():
    """过程要先于结果帧打印，否则终端里结果行会跑到过程前面。"""
    seen = []
    link = FakeLink()
    fsm = _fsm(link, SimScene(circle_origin_mm=(0.0, 0.0), jitter_px=0.0))
    fsm.trace_printer = lambda pose: seen.append(len(link.sent))
    link.push(_pose_req())
    fsm.step(0.0)
    assert seen == [0], "打印过程时结果帧还没发出去"


def test_trace_printer_also_fires_when_the_pose_fails():
    """失败时也要有过程：现场正是靠它才知道卡在哪一步。"""
    seen = []
    link = FakeLink()
    fsm = _fsm(link, SimScene(circle_origin_mm=None))
    fsm.trace_printer = seen.append
    link.push(_pose_req())
    fsm.step(0.0)
    assert len(seen) == 1 and not seen[0].ok
    assert seen[0].trace[-1].stage == "result"


def test_trace_is_off_by_default():
    fsm = _fsm(FakeLink())
    assert fsm.trace_printer is None
