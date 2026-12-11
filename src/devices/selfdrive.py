"""自驱调试链路：不接电控，视觉自己反复发同一条请求。

## 为什么需要它

平时视觉是**按需应答**的：电控不问，它一句话都不说。现场调参时这很别扭——
想看扫码准不准得等电控问一次，想看转盘三个区域判得对不对得等电控把臂悬停好再问，
想看三圆位姿得等电控把车停稳再问。电控没接上或者没跑起来时，视觉就是一片安静，
只能盯着日志猜。

这一层把「谁来问」换成自己：选定一条任务（扫码 / 转盘三区域颜色 / 三圆位姿），
视觉自己按固定间隔反复发请求、收结果、把结果打印出来，**一直重复到按 Ctrl-C**。

## 它不接串口

自驱模式下**不打开串口**：现场调试常常根本没接电控，打开串口只会直接报错。
结果只在终端打印并存进 ``results``，不往串口发一个字节。

## 它为什么不会踩到去重与重发

- 每次都换一个**新的 seq**，所以 ``MatchFSM`` 的去重键（seq、任务码、载荷）
  永远不会命中「原样重发上次结果」，每一条都是真的重新测一遍；
- 收到结果之前**绝不发下一条**。同一时刻只有一条在处理，``MatchFSM`` 里
  「一次只等一件事」的假设不会被破坏；
- 也不重发：这里只有视觉一个重试者都没有，视觉自己的超时（``scan_timeout_s``
  / ``turntable_timeout_s``）到点就会回 ``ST_NOT_READY``，链路随即排下一轮。

## 打印成中文

终端能显示中文，所以这里不像叠加图那样只用 ASCII。打印是纯函数
``format_result``，测试里不需要真的跑链路就能验证每一类结果的文案。
"""
import struct

from ..core.protocol import (CMD_REQUEST, CMD_RESULT, STATUS_NAMES, ST_OK,
                             TASK_ALIGN, TASK_SCAN, TASK_TURNTABLE, TASKS, Frame)

# 任务码 ↔ 命令行用的名字
TASK_NAMES = {TASK_SCAN: "scan", TASK_TURNTABLE: "turntable", TASK_ALIGN: "align"}
NAME_TO_TASK = {v: k for k, v in TASK_NAMES.items()}

TASK_LABELS = {TASK_SCAN: "扫码", TASK_TURNTABLE: "转盘三区域颜色", TASK_ALIGN: "三圆位姿"}

# 色号含义与 config/default.yaml 的 hsv_table 一致；0 表示认不出
COLOR_NAMES = {0: "认不出", 1: "红", 2: "黄", 3: "蓝", 4: "绿", 5: "黑", 6: "浅蓝"}


def parse_task(name):
    """把命令行给的名字（``scan`` / ``turntable`` / ``align``）或任务码转成任务码。"""
    if isinstance(name, int) and not isinstance(name, bool):
        if name in TASKS:
            return name
        raise ValueError(f"未知任务码 {name}，可选 {sorted(TASKS)}")
    key = str(name).strip().lower()
    if key in NAME_TO_TASK:
        return NAME_TO_TASK[key]
    if key.isdigit() and int(key) in TASKS:
        return int(key)
    raise ValueError(
        "未知任务 %r，可选 %s" % (name, " / ".join(NAME_TO_TASK)))


def format_result(rec):
    """把一条结果记录写成一行中文摘要（纯函数，不碰链路）。"""
    task, status = rec["task"], rec["status"]
    n = rec.get("index", 0)
    head = "#%d %s" % (n, TASK_LABELS.get(task, f"任务{task}"))
    if status != ST_OK:
        why = {
            TASK_SCAN: "没读到码，或码的内容不自洽",
            TASK_TURNTABLE: "等到超时也没等到下一次停止（转盘一直在转，或一直没转）",
            TASK_ALIGN: "没认齐三个圆，或 h / focal_px 填错导致尺度对不上",
        }.get(task, "")
        return "%s → %s%s" % (head, STATUS_NAMES.get(status, status),
                              f"（{why}）" if why else "")

    body = rec["body"]
    if task == TASK_SCAN:
        if len(body) < 16:
            return "%s → 成功，但正文只有 %d 字节（应为 16）" % (head, len(body))
        c1, r1 = tuple(body[0:3]), tuple(body[3:6])
        c2, r2 = tuple(body[6:9]), tuple(body[9:12])
        st = tuple(body[12:15])
        return ("%s → 成功 批1 色%s→靶%s | 批2 色%s→粗%s 暂%s | 校验=0x%02X" % (
            head, c1, r1, c2, r2, st, body[15]))
    if task == TASK_TURNTABLE:
        colors = tuple(body[:3])
        if len(colors) < 3:
            return "%s → 成功，但正文只有 %d 字节（应为 3）" % (head, len(body))
        return "%s → 成功 1号=%d %s | 2号=%d %s | 3号=%d %s" % (
            head,
            colors[0], COLOR_NAMES.get(colors[0], "未定义"),
            colors[1], COLOR_NAMES.get(colors[1], "未定义"),
            colors[2], COLOR_NAMES.get(colors[2], "未定义"))
    if task == TASK_ALIGN and len(body) >= 6:
        x_mm, y_mm, yaw01 = struct.unpack("<hhh", body[:6])
        return "%s → 成功 x=%dmm y=%dmm yaw=%.1f°" % (head, x_mm, y_mm,
                                                     yaw01 / 10.0)
    return "%s → 成功（正文 %d 字节）" % (head, len(body))


class SelfDriveLink:
    """自己发请求的链路：实现 ``McuLink`` 的 ``send`` / ``poll`` / ``tick``。

    - ``task``：要反复跑的那一条任务（任务码，或 ``scan`` / ``turntable`` / ``align``）；
    - ``repeat_interval_s``：收到结果之后隔多久再发下一条（0 = 立刻）；
    - ``align_l_mm`` / ``camera_height_mm``：任务 3 的请求要带臂伸出长度与相机相对
      machine 原点的高度，自驱时没有电控报，所以在这里给。**相机高度要填当前真实
      高度**——视觉靠它预测圆的像素半径并校验尺度，填错时位置会整体按比例偏。
    """

    def __init__(self, task, repeat_interval_s=1.0, align_l_mm=600.0,
                 camera_height_mm=600.0, printer=print):
        self.task = parse_task(task)
        self.repeat_interval_s = max(0.0, float(repeat_interval_s))
        self.align_l_mm = float(align_l_mm)
        self.camera_height_mm = float(camera_height_mm)
        self.printer = printer

        self._outbox = []          # 待视觉 poll 的请求帧
        self._pending_seq = None   # 已发出、还没收到结果的请求 seq
        self._next_at = 0.0        # 下一次允许发请求的时刻
        self._now = 0.0
        self._seq = 0

        self.requests = []         # 发出的任务码（按顺序）
        self.sent = []             # 视觉发回来的所有帧
        self.results = []          # 解析后的结果记录

    # ---------- 请求构造 ----------

    def request_payload(self):
        """请求里任务码之后的载荷，长度必须与 ``REQ_LEN`` 对得上。"""
        if self.task != TASK_ALIGN:
            return b""
        return struct.pack("<HH", int(round(self.align_l_mm)),
                           int(round(self.camera_height_mm)))

    # ---------- 链路接口 ----------

    def tick(self, now):
        """按时间推进：没有在等的请求、且到了间隔，就发下一条。

        主循环与 ``MatchFSM.step`` 都会调 ``tick``，所以这里必须**幂等**：
        发出请求后立刻记下 ``_pending_seq``，第二次调用什么也不做。
        """
        self._now = float(now)
        if self._pending_seq is not None:
            return
        if self._now < self._next_at - 1e-9:
            return
        self._emit()

    def _emit(self):
        self._seq = self._seq % 255 + 1      # 1..255，0 不使用
        frame = Frame(self._seq, CMD_REQUEST,
                      bytes((self.task,)) + self.request_payload())
        self._outbox.append(frame)
        self._pending_seq = self._seq
        self.requests.append(self.task)

    def poll(self):
        return self._outbox.pop(0) if self._outbox else None

    def send(self, frame):
        """视觉发来一帧。是本次请求的结果就记下来，并排下一轮。"""
        self.sent.append(frame)
        if frame.cmd_id != CMD_RESULT or len(frame.data) < 3:
            return
        echo, task, status = frame.data[0], frame.data[1], frame.data[2]
        if echo != self._pending_seq:
            # 不是我们这条请求的答案（理论上不会有）：不排下一轮，等它自己回来
            return
        rec = {"index": len(self.results) + 1, "task": task, "status": status,
               "echo": echo, "body": bytes(frame.data[3:]), "t": self._now}
        self.results.append(rec)
        self._pending_seq = None
        self._next_at = self._now + self.repeat_interval_s
        if self.printer is not None:
            self.printer(format_result(rec))
