"""MatchFSM: the vision unit's request/result state machine.

Vision is an on-demand measuring instrument:

    controller --0x0010 request--> vision
    vision     --0x0011 result---> controller

There is no heartbeat, no periodic report and no done frame. Requests with the
same deduplication key are answered once; a repeated request re-sends the stored
result verbatim with a fresh transport seq. Two consecutive bad-request bursts
that reach the configured limit enter SAFESTOP.
"""
import logging
import struct

from ..algorithms.color_detect import region_specs
from ..algorithms.turntable import make_judge
from ..core.protocol import (CMD_REQUEST, CMD_RESULT, REQ_LEN, RES_LEN,
                             ST_BAD_REQUEST, ST_NOT_READY, TASK_ALIGN,
                             TASK_SCAN, TASK_TURNTABLE, TASKS, Frame)
from ..core.telemetry import log_event
from ..core.workers import Message, PoseTask, ScanJob, TurntableJob


class _StateLogger(logging.LoggerAdapter):
    """Inject the live FSM state into every structured log record."""

    def process(self, msg, kwargs):
        extra = dict(kwargs.get("extra") or {})
        extra.setdefault("fsm_state", self.extra["fsm"].state)
        kwargs["extra"] = extra
        return msg, kwargs


class MatchFSM:
    """External contract: ``state`` and ``log_events``."""

    def __init__(self, config, link, perceive, logger=None, publisher=None):
        self.config = config
        self.link = link
        self.perceive = perceive
        self.publisher = publisher
        self.logger = _StateLogger(logger or logging.getLogger("fsm"),
                                   {"fsm": self})
        self.state = "SERVICE"
        self.log_events = []

        self._seq = 0
        self._bad_requests = 0
        self.last_pose = None
        # 最近一次成功扫码得到的 [第1组, 第3组] 两批颜色顺序（任务 2 的 target 来源）。
        self.targets = None
        self._job = None
        self._cur_req = None
        self._done_key = None
        self._done_data = None

        self.counts = {TASK_SCAN: 0, TASK_TURNTABLE: 0, TASK_ALIGN: 0}
        self.bad_requests = 0
        self.resends = 0
        self._judge = None

    # ---------- protocol plumbing ----------

    def _next_seq(self):
        self._seq = self._seq % 255 + 1
        return self._seq

    def _send_result(self, task, status, payload, echo_seq, now,
                     req_payload=None, remember=True):
        if req_payload is None:
            req_payload = self._cur_req[1] if self._cur_req else b""
        want = RES_LEN.get(task)
        body = bytes(payload)
        if want is not None:
            body = body[:want - 3].ljust(want - 3, b"\x00")
        data = bytes((echo_seq & 0xFF, task & 0xFF, status & 0xFF)) + body
        repeat = self._result_repeat_count()
        for _ in range(repeat):
            seq = self._next_seq()
            self.link.send(Frame(seq, CMD_RESULT, data))
            self.log_events.append(("RESULT", task, status, echo_seq, now))
            log_event(self.logger, "RESULT_SENT", task=task, status=status,
                      seq=seq, echo_seq=echo_seq, result_len=len(data),
                      body=data.hex(), t=round(float(now), 3))
        if remember:
            self._done_key = (echo_seq, task, bytes(req_payload))
            self._done_data = data
        return data

    def _result_repeat_count(self):
        return max(1, int(getattr(self.config.timing, "result_repeat_count", 1)))

    def _resend_last(self, now):
        for _ in range(self._result_repeat_count()):
            seq = self._next_seq()
            self.link.send(Frame(seq, CMD_RESULT, self._done_data))
            self.resends += 1
            self.log_events.append(("RESULT_RESEND", self._done_key[0], now))
            log_event(self.logger, "RESULT_RESEND",
                      task=self._done_key[1], seq=seq,
                      echo_seq=self._done_key[0],
                      result_len=len(self._done_data), resends=self.resends,
                      body=self._done_data.hex(), t=round(float(now), 3))

    def _goto(self, state, now):
        old = self.state
        self.log_events.append((old, "->", state, now))
        self.state = state
        log_event(self.logger, "TRANSITION", old=old, state=state,
                  t=round(float(now), 3))

    def _due(self, last, now, key):
        interval = self._timeout_s(key, 0.02)
        return last is None or now - last >= interval - 1e-6

    def _timeout_s(self, key, default_s):
        timing = self.config.timing
        if key == "frame_interval_ms":
            return float(timing.frame_interval_ms) / 1000.0
        raw = getattr(timing, key, default_s)
        if key.endswith("_ms"):
            return float(raw) / 1000.0
        return float(raw)

    # ---------- main loop ----------

    def step(self, now):
        if self.state == "SAFESTOP":
            return self.state
        self.link.tick(now)
        self._drain(now)
        if self.state == "SAFESTOP":
            return self.state
        self._advance_job(now)
        return self.state

    def _drain(self, now):
        while (f := self.link.poll()) is not None:
            if f.cmd_id == CMD_REQUEST:
                self._on_request(f, now)

    # ---------- request dispatch ----------

    def _on_request(self, f, now):
        log_event(self.logger, "REQUEST_RAW", seq=f.seq,
                  cmd_id=f.cmd_id, data_len=len(f.data),
                  data=f.data.hex(), t=round(float(now), 3))
        if not f.data:
            return self._bad(f, "空请求", now)

        task = f.data[0]
        if task not in TASKS:
            return self._bad(f, f"未知任务码 {task}", now)

        want = REQ_LEN[task]
        if len(f.data) != want:
            return self._bad(
                f, f"任务 {task} 的载荷应为 {want} 字节，收到 {len(f.data)}", now)

        if task == TASK_TURNTABLE:
            batch, item = f.data[1], f.data[2]
            if not (1 <= batch <= 2 and 1 <= item <= 3):
                return self._bad(
                    f, f"任务 2 的批次/序号应为 i=1..2、j=1..3，"
                       f"收到 i={batch}、j={item}", now)

        key = (f.seq, task, bytes(f.data[1:]))
        if key == self._done_key and self._done_data is not None:
            self._resend_last(now)
            return
        job = self._job
        if job is not None and (job.msg.seq, job.msg.task,
                                bytes(job.msg.payload)) == key:
            self.log_events.append(("DUPLICATE_WHILE_BUSY", task, f.seq, now))
            log_event(self.logger, "DUPLICATE_WHILE_BUSY", task=task,
                      seq=f.seq, elapsed_s=round(float(now) - job.started, 3),
                      timeout_s=job.timeout_s, t=round(float(now), 3))
            return

        self._job = None
        self._bad_requests = 0
        self._cur_req = (f.seq, bytes(f.data[1:]))
        log_event(self.logger, "REQUEST", task=task, seq=f.seq,
                  payload=f.data[1:].hex(), t=round(float(now), 3))
        self._job_started(Message(task, f.seq, f.data[1:]), now)

    def _bad(self, f, why, now):
        self._bad_requests += 1
        self.bad_requests += 1
        limit = int(self.config.timing.max_bad_requests)
        self.log_events.append(("BAD_REQUEST", why, now))
        task = f.data[0] if f.data else 0
        log_event(self.logger, "BAD_REQUEST", reason=why, task=task,
                  seq=f.seq, payload_len=len(f.data),
                  expected_len=REQ_LEN.get(task),
                  bad_count=self._bad_requests,
                  max_bad_requests=limit, t=round(float(now), 3))
        self._send_result(task, ST_BAD_REQUEST, b"", f.seq, now,
                          req_payload=bytes(f.data[1:]), remember=False)
        if self._bad_requests >= limit:
            self.log_events.append(
                ("PROTOCOL_MISMATCH", self._bad_requests, now))
            log_event(self.logger, "PROTOCOL_MISMATCH",
                      bad_count=self._bad_requests,
                      max_bad_requests=limit, t=round(float(now), 3))
            self._goto("SAFESTOP", now)

    # ---------- jobs ----------

    def _publish(self, solved, now, pose=None):
        """Send the frame just solved by a request to the debug side-channel."""
        if self.publisher is not None:
            self.publisher(solved, self, now, pose=pose)

    def _job_started(self, msg, now):
        task = msg.task
        if task == TASK_ALIGN:
            return self._do_pose(msg, now)
        if task == TASK_SCAN:
            return self._start_scan(msg, now)
        if task == TASK_TURNTABLE:
            return self._start_turntable(msg, now)

    def _advance_job(self, now):
        job = self._job
        if job is None:
            return
        if not self._due(job.last_poll, now, "frame_interval_ms"):
            return
        job.last_poll = now
        self._poll_job(job, now)

    def _poll_job(self, job, now):
        outcome = job.poll(now)
        if outcome is not None:
            self._finish_job(job, outcome, now)

    def _finish_job(self, job, outcome, now):
        task = job.msg.task
        self.counts[task] += 1
        self._job = None
        if outcome.targets is not None:
            self.targets = outcome.targets
        if outcome.event is not None:
            self.log_events.append(outcome.event)
        return self._send_result(task, outcome.status, outcome.payload,
                                 job.msg.seq, now)

    # ---------- task 1: QR scan ----------

    def _start_scan(self, msg, now):
        self._job = ScanJob(
            msg, now, self._timeout_s("scan_timeout_s", 15.0),
            self.perceive, self.logger, publish=self._publish)
        self._job.last_poll = now
        self._poll_job(self._job, now)

    # ---------- task 2: target color region on turntable ----------

    def _start_turntable(self, msg, now):
        batch, item = msg.payload[0], msg.payload[1]
        if self.targets is None:
            self.counts[TASK_TURNTABLE] += 1
            self.log_events.append(
                ("TURNTABLE_NO_TARGETS", batch, item, now))
            log_event(self.logger, "TURNTABLE_NO_TARGETS", task=TASK_TURNTABLE,
                      seq=msg.seq, i=batch, j=item,
                      reason="还没有成功扫码得到的 targets",
                      t=round(float(now), 3))
            return self._send_result(TASK_TURNTABLE, ST_NOT_READY, b"",
                                     msg.seq, now)
        target = self.targets[batch - 1][item - 1]
        if self._judge is None:
            self._judge = self._make_judge()
        self._job = TurntableJob(
            msg, now, self._timeout_s("turntable_timeout_s", 12.0),
            self.config, self.perceive, self.logger, self._judge, target,
            publish=self._publish)
        self._job.last_poll = now
        self._poll_job(self._job, now)

    def _make_judge(self):
        t = self.config.turntable
        return make_judge(t.as_judge_dict(), region_specs(t.regions))

    # ---------- task 3: three-circle pose ----------

    def _do_pose(self, msg, now):
        self.counts[TASK_ALIGN] += 1
        pose, event = PoseTask(self.config, self.perceive, self.logger,
                               publish=self._publish).run(msg, now)
        return self._finish_pose(pose, event, msg.seq, now)

    def _finish_pose(self, pose, event, echo_seq, now):
        self.last_pose = pose
        if event is not None:
            self.log_events.append(event)
        return self._reply_pose(pose, echo_seq, now)

    def _reply_pose(self, pose, echo_seq, now):
        payload = struct.pack("<hhh", _i16(pose.x_mm), _i16(pose.y_mm),
                              _angle01(pose.yaw_deg))
        return self._send_result(TASK_ALIGN, pose.status, payload,
                                 echo_seq, now)


def _i16(v):
    return max(-32768, min(32767, int(round(v))))


def _angle01(deg):
    return int(((deg * 10.0 + 1800) % 3600) - 1800)
