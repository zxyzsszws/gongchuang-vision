"""自驱调试链路测试。

自驱模式（``--debug-task``）把「谁来问」换成视觉自己：选一条任务反复发请求，
不等电控。这里测的是几个不这么做就会悄悄出错的地方：

- 请求长度必须与 ``REQ_LEN`` 对得上，否则 ``MatchFSM`` 会当成不合法请求，
  连着几个就把状态机打进 SAFESTOP；
- 收到结果之前绝不发第二条：同一时刻只有一条在处理，否则会顶掉还在等的作业；
- 每条请求都换新 seq：seq 不变就会命中 ``MatchFSM`` 的去重键，
  变成「原样重发上次结果」，看起来在跑，其实一直没重新测；
- 任务 3 的载荷必须带 l / α / h，且 α 按补码传 0.1°。
"""
import struct

import pytest

from src.core.fsm import MatchFSM
from src.core.protocol import (CMD_REQUEST, CMD_RESULT, REQ_LEN, ST_NOT_READY,
                               ST_OK, TASK_ALIGN, TASK_SCAN, TASK_TURNTABLE,
                               Frame)
from src.devices.selfdrive import (SelfDriveLink, TASK_NAMES, format_result,
                                   parse_task)
from src.devices.sim_scene import SimScene
from tests.conftest import repo_path


def _cfg():
    import yaml

    with open(repo_path("config", "default.yaml"), encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _result(echo, task=TASK_SCAN, status=ST_OK, body=b""):
    return Frame(seq=1, cmd_id=CMD_RESULT,
                 data=bytes((echo, task, status)) + body)


def _drive(link, fsm, scene, seconds, dt=0.02):
    """按 sim 的方式推进：链路 tick → 场景推进 → 状态机一步。"""
    now = 0.0
    while now < seconds and fsm.state != "SAFESTOP":
        link.tick(now)
        scene.advance(dt)
        fsm.step(now)
        now += dt
    return now


# ---------- 任务名与请求构造 ----------

def test_parse_task_accepts_names_and_codes():
    assert parse_task("scan") == TASK_SCAN
    assert parse_task("Turntable") == TASK_TURNTABLE
    assert parse_task("align") == TASK_ALIGN
    assert parse_task("3") == TASK_ALIGN
    assert parse_task(TASK_SCAN) == TASK_SCAN


def test_parse_task_rejects_unknown():
    with pytest.raises(ValueError):
        parse_task("ring")
    with pytest.raises(ValueError):
        parse_task(9)


@pytest.mark.parametrize("task", [TASK_SCAN, TASK_TURNTABLE, TASK_ALIGN])
def test_request_length_matches_protocol(task):
    """请求 data 长度必须正好是 REQ_LEN，否则状态机按不合法请求处理。"""
    link = SelfDriveLink(task)
    link.tick(0.0)
    frame = link.poll()
    assert frame is not None
    assert frame.cmd_id == CMD_REQUEST
    assert frame.data[0] == task
    assert len(frame.data) == REQ_LEN[task]


def test_align_payload_carries_l_and_height_only():
    """任务 3 的请求已经不带臂 yaw：载荷只有 l 与 h。"""
    link = SelfDriveLink("align", align_l_mm=580.0, camera_height_mm=650.0)
    link.tick(0.0)
    frame = link.poll()
    l_mm, h_mm = struct.unpack("<HH", frame.data[1:])
    assert (l_mm, h_mm) == (580, 650)


# ---------- 发请求的节奏 ----------

def test_first_request_goes_out_on_the_first_tick():
    link = SelfDriveLink("scan")
    assert link.poll() is None, "没 tick 之前不该有请求"
    link.tick(0.0)
    assert link.poll() is not None


def test_no_second_request_until_the_result_arrives():
    """同一时刻只能有一条在处理：第二条会把还在等的作业顶掉。"""
    link = SelfDriveLink("scan", repeat_interval_s=0.0)
    link.tick(0.0)
    first = link.poll()
    for t in (0.02, 0.04, 5.0):
        link.tick(t)
    assert link.poll() is None
    assert link.requests == [TASK_SCAN]
    link.send(_result(first.seq, TASK_SCAN))
    link.tick(5.0)
    assert link.poll() is not None


def test_next_request_waits_for_the_interval():
    link = SelfDriveLink("scan", repeat_interval_s=1.0)
    link.tick(0.0)
    first = link.poll()
    link.send(_result(first.seq, TASK_SCAN))
    link.tick(0.5)
    assert link.poll() is None, "间隔没到不该发"
    link.tick(1.0)
    assert link.poll() is not None


def test_every_request_gets_a_new_seq():
    """seq 不变就会命中去重键，变成原样重发上次结果，等于没重新测。"""
    link = SelfDriveLink("scan", repeat_interval_s=0.0)
    seqs = []
    for _ in range(3):
        link.tick(0.0)
        f = link.poll()
        seqs.append(f.seq)
        link.send(_result(f.seq, TASK_SCAN))
    assert len(set(seqs)) == 3
    assert 0 not in seqs, "seq 0 不使用"


def test_result_for_another_request_is_not_scheduled():
    """echo 对不上就不排下一轮：不能把别人的结果当成自己这条的答案。"""
    link = SelfDriveLink("scan", repeat_interval_s=0.0)
    link.tick(0.0)
    first = link.poll()
    link.send(_result((first.seq % 255) + 1, TASK_SCAN))
    link.tick(9.0)
    assert link.poll() is None
    assert link.results == []


def test_tick_is_idempotent():
    """主循环与状态机都会调 tick，重复调用不能多发一条。"""
    link = SelfDriveLink("turntable")
    for _ in range(5):
        link.tick(0.0)
    assert len(link.requests) == 1


# ---------- 打印文案 ----------

def test_format_scan_ok():
    rec = {"index": 1, "task": TASK_SCAN, "status": ST_OK,
           "body": bytes((4, 5, 2, 3, 2, 1, 2, 5, 4, 3, 1, 2, 2, 3, 1, 0x8F))}
    text = format_result(rec)
    assert "扫码" in text and "成功" in text
    assert "0x8F" in text


def test_format_turntable_ok_names_three_colours():
    rec = {"index": 2, "task": TASK_TURNTABLE, "status": ST_OK,
           "body": bytes((4, 5, 2))}
    text = format_result(rec)
    assert "1号=4" in text and "绿" in text
    assert "2号=5" in text and "黑" in text
    assert "3号=2" in text and "黄" in text


def test_format_align_ok():
    rec = {"index": 3, "task": TASK_ALIGN, "status": ST_OK,
           "body": struct.pack("<hhh", 120, -340, -35)}
    text = format_result(rec)
    assert "x=120mm" in text and "y=-340mm" in text and "-3.5°" in text


def test_format_not_ready_explains_why():
    rec = {"index": 4, "task": TASK_ALIGN, "status": ST_NOT_READY,
           "body": b"\x00" * 6}
    text = format_result(rec)
    assert "没准备好" in text and "三个圆" in text


def test_printer_receives_one_line_per_result():
    lines = []
    link = SelfDriveLink("scan", repeat_interval_s=0.0, printer=lines.append)
    link.tick(0.0)
    link.send(_result(link.poll().seq, TASK_SCAN))
    assert len(lines) == 1 and "扫码" in lines[0]


# ---------- 与状态机端到端 ----------

def test_scan_repeats_end_to_end():
    cfg = _cfg()
    scene = SimScene()
    link = SelfDriveLink("scan", repeat_interval_s=0.2)
    fsm = MatchFSM(cfg, link, scene)
    _drive(link, fsm, scene, 3.0)
    assert fsm.state == "SERVICE"
    assert fsm.bad_requests == 0
    assert fsm.counts[TASK_SCAN] >= 3, "应该反复执行了好几次"
    assert len(link.results) == fsm.counts[TASK_SCAN]
    assert all(r["status"] == ST_OK for r in link.results)


def test_align_repeats_and_reports_x_y_and_yaw():
    cfg = _cfg()
    scene = SimScene()
    link = SelfDriveLink("align", repeat_interval_s=0.1, align_l_mm=600.0,
                         camera_height_mm=600.0)
    fsm = MatchFSM(cfg, link, scene)
    _drive(link, fsm, scene, 2.0)
    assert fsm.state == "SERVICE"
    assert fsm.counts[TASK_ALIGN] >= 2
    ok = [r for r in link.results if r["status"] == ST_OK]
    assert ok, "合成场景里有三个共线圆，应当解得出来"
    x_mm, y_mm, yaw01 = struct.unpack("<hhh", ok[0]["body"][:6])
    assert abs(x_mm) < 20 and abs(yaw01) < 20, "默认场景三圆在光轴上且水平"
    assert abs(y_mm - 600) < 20, "相机在 machine 原点 -Y 方向 l 处，body 应在 +Y"


def test_turntable_repeats_until_it_settles():
    cfg = _cfg()
    scene = SimScene(stop_after_s=0.5)
    link = SelfDriveLink("turntable", repeat_interval_s=0.2)
    fsm = MatchFSM(cfg, link, scene)
    _drive(link, fsm, scene, 6.0)
    assert fsm.state == "SERVICE"
    assert fsm.counts[TASK_TURNTABLE] >= 1
    assert any(r["status"] == ST_OK for r in link.results)


def test_only_the_chosen_task_runs():
    cfg = _cfg()
    scene = SimScene()
    link = SelfDriveLink("align", repeat_interval_s=0.1)
    fsm = MatchFSM(cfg, link, scene)
    _drive(link, fsm, scene, 2.0)
    assert fsm.counts[TASK_SCAN] == 0
    assert fsm.counts[TASK_TURNTABLE] == 0
    assert fsm.counts[TASK_ALIGN] > 0
    assert set(link.requests) == {TASK_ALIGN}


def test_task_names_cover_all_three_tasks():
    assert set(TASK_NAMES) == {TASK_SCAN, TASK_TURNTABLE, TASK_ALIGN}
