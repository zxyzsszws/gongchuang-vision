"""结构化运行日志：终端简洁中文摘要 + JSONL 完整记录。

用法：main.py 启动时 `setup_logging(cfg["log_dir"])`，返回本次运行的 jsonl 文件路径。
业务侧照常 `logging.getLogger("fsm").info(..., extra={"fsm_state": ..., "t": ...})`，
extra 字段会被 JSONL formatter 原样序列化（保留键除外）。

终端只显示对现场有用的请求/结果/异常摘要；串口原始帧、逐帧检测、等待进度等
高频细节只写入 JSONL，避免刷屏。JSONL 的字段与内容保持不变，复盘工具照常使用。
"""
import json
import logging
import struct
import time
from pathlib import Path

from .core.labels import COLOR_NAMES, TASK_LABELS
from .core.protocol import STATUS_NAMES

# LogRecord 的保留属性：这些不算业务 extra 字段
_RESERVED = set(logging.LogRecord(
    "", 0, "", 0, "", None, None).__dict__) | {"message", "asctime"}

_RUN_MARKER = "_gongchuang_run_handler"

# 只写入 JSONL、不在终端刷屏的事件。
_SILENT_EVENTS = frozenset({
    "STARTUP_CONFIG",
    "WEB_STREAM_START", "WEB_STREAM_DISABLED", "WEB_STREAM_FAILED",
    "REQUEST_RAW", "RESULT_SENT",
    "SERIAL_RX", "SERIAL_TX",
    "QR_SCAN_WAIT", "TURNTABLE_FRAME",
    "INTERRUPTED", "FATAL", "FINAL_STATE",
})


class JsonlFormatter(logging.Formatter):
    """每行一个 JSON 对象：{t, level, logger, msg, **extra}（extra 可覆盖 t 等基准键）。"""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "t": record.created,
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        payload.update({k: v for k, v in record.__dict__.items()
                        if k not in _RESERVED})
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def _num(value, digits=2):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "-"
    return ("%%.%df" % digits) % value


def _color_name(value):
    try:
        return COLOR_NAMES.get(int(value), str(value))
    except (TypeError, ValueError):
        return str(value)


def _colors_text(values):
    return " / ".join(_color_name(v) for v in (values or ()))


def _task_name(task):
    try:
        task = int(task)
    except (TypeError, ValueError):
        return "任务?"
    return "任务%d %s" % (task, TASK_LABELS.get(task, "未知"))


def _console_body(record):
    """把一条结构化事件转成终端上的一行中文摘要；未知事件返回 None。"""
    event = getattr(record, "event", None)
    if not event:
        return None

    if event == "REQUEST":
        task = getattr(record, "task", 0)
        seq = getattr(record, "seq", "-")
        detail = ""
        try:
            raw = bytes.fromhex(getattr(record, "payload", "") or "")
        except (TypeError, ValueError):
            raw = b""
        if task == 2 and len(raw) >= 2:
            detail = "（i=%d, j=%d）" % (raw[0], raw[1])
        elif task == 3 and len(raw) >= 4:
            l_mm, h_mm = struct.unpack("<HH", raw[:4])
            detail = "（l=%dmm, h=%dmm）" % (l_mm, h_mm)
        return "收到请求 #%s：%s%s" % (seq, _task_name(task), detail)

    if event == "RESULT_RESEND":
        return "重发上次结果：%s（原请求 seq=%s，累计重发 %s 次）" % (
            _task_name(getattr(record, "task", 0)),
            getattr(record, "echo_seq", "-"),
            getattr(record, "resends", "-"))

    if event == "TRANSITION":
        return "状态切换：%s → %s" % (
            getattr(record, "old", "-"), getattr(record, "state", "-"))

    if event == "BAD_REQUEST":
        return "[警告] 请求不合法：%s（seq=%s，累计 %s/%s）" % (
            getattr(record, "reason", "-"), getattr(record, "seq", "-"),
            getattr(record, "bad_count", "-"),
            getattr(record, "max_bad_requests", "-"))

    if event == "PROTOCOL_MISMATCH":
        return "[警告] 连续 %s 个不合法请求，进入安全停止" % (
            getattr(record, "bad_count", "-"),)

    if event == "DUPLICATE_WHILE_BUSY":
        return "[提示] %s 还在处理，重复请求 seq=%s 未重新计时（已等 %ss）" % (
            _task_name(getattr(record, "task", 0)),
            getattr(record, "seq", "-"),
            _num(getattr(record, "elapsed_s", None)))

    if event == "TURNTABLE_NO_TARGETS":
        return "[提示] 任务2 第%s批第%s件：还没有成功扫码得到的颜色顺序" % (
            getattr(record, "i", "-"), getattr(record, "j", "-"))

    if event == "QR_RESULT":
        return "扫码读到：%s（找到 %s 个码，第 %s 次尝试，耗时 %ss）" % (
            getattr(record, "text", "-") or "（空）",
            getattr(record, "found", "-"),
            getattr(record, "attempts", "-"),
            _num(getattr(record, "elapsed_s", None)))

    if event == "PLAN_REJECTED":
        return "[警告] 扫码内容不合法：%s（text=%s）" % (
            getattr(record, "reason", "-"), getattr(record, "text", "-"))

    if event == "PLAN_UNUSABLE":
        return "[警告] 扫码计划自检没过：%s" % (
            getattr(record, "plan", "-"),)

    if event == "PLAN":
        return "任务计划：%s" % (getattr(record, "plan", "-"),)

    if event == "SCAN_TIMEOUT":
        return "[超时] 扫码超时：%ss 内没读到码（尝试 %s 次）" % (
            _num(getattr(record, "elapsed_s", None)),
            getattr(record, "attempts", "-"))

    if event == "PICK_REGION":
        return "任务2 结果：目标色 %s 在 %s 号区域（三区颜色：%s，耗时 %ss）" % (
            _color_name(getattr(record, "target", 0)),
            getattr(record, "region", "-"),
            _colors_text(getattr(record, "colors", ())),
            _num(getattr(record, "elapsed_s", None)))

    if event == "TURNTABLE_INCOMPLETE":
        target = _color_name(getattr(record, "target", 0))
        matches = tuple(getattr(record, "matches", ()) or ())
        if matches:
            why = "同时出现在多个区域：%s" % "、".join(
                "%s 号" % int(i) for i in matches)
        else:
            why = "没有出现在通过到位判据的区域"
        return "[警告] 任务2 未定位：转盘停稳，但目标色 %s %s" % (target, why)

    if event == "TURNTABLE_TIMEOUT":
        return "[超时] 任务2 等待转盘停稳超时（%ss）" % (
            _num(getattr(record, "elapsed_s", None)),)

    if event == "POSE_OK":
        actual = getattr(record, "actual", {}) or {}
        return "任务3 位姿：x=%smm y=%smm yaw=%s°（质量 %s/3）" % (
            _num(actual.get("x_mm"), 1), _num(actual.get("y_mm"), 1),
            _num(actual.get("yaw_deg"), 1), actual.get("grade", "-"))

    if event == "POSE_FAIL":
        actual = getattr(record, "actual", {}) or {}
        status = actual.get("status")
        return "[警告] 任务3 位姿失败（%s）：%s" % (
            STATUS_NAMES.get(status, status if status is not None else "-"),
            actual.get("why", "-"))

    if event == "POSE_NO_HEIGHT":
        return "[警告] 任务3 未解算：请求里的相机高度 h=0"

    if event == "POSE_NO_FOCAL":
        return "[警告] 任务3 未解算：配置里没有合法的 circle.focal_px"

    return None


class ConsoleFormatter(logging.Formatter):
    """终端可读格式：短时间 + 中文摘要；未知事件退回普通日志行。"""

    def format(self, record: logging.LogRecord) -> str:
        stamp = time.strftime("%H:%M:%S", time.localtime(record.created))
        body = _console_body(record)
        if body is None:
            body = "%s %s %s" % (record.levelname, record.name,
                                 record.getMessage())
        return "%s %s" % (stamp, body)


class _ConsoleFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return getattr(record, "event", None) not in _SILENT_EVENTS


def setup_logging(log_dir: str) -> Path:
    """初始化 root logger：终端摘要 + JSONL 文件双输出，返回本次 jsonl 路径。

    重复调用（如多个测试各调一次）会先移除上一次由本函数安装的处理程序，
    避免 handler 堆积；未由本函数安装的用户 handler 不受影响。
    """
    dir_path = Path(log_dir)
    dir_path.mkdir(parents=True, exist_ok=True)
    path = dir_path / f"run_{time.strftime('%Y%m%d_%H%M%S')}_{int(time.time()*1000)%1000:03d}.jsonl"

    root = logging.getLogger()
    for h in list(root.handlers):
        if getattr(h, _RUN_MARKER, False):
            root.removeHandler(h)
            h.close()

    console = logging.StreamHandler()
    console.setFormatter(ConsoleFormatter())
    console.addFilter(_ConsoleFilter())
    setattr(console, _RUN_MARKER, True)
    root.addHandler(console)

    file_handler = logging.FileHandler(path, encoding="utf-8")
    file_handler.setFormatter(JsonlFormatter())
    setattr(file_handler, _RUN_MARKER, True)
    root.addHandler(file_handler)

    root.setLevel(logging.INFO)
    return path
