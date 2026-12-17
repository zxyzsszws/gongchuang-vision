"""Human-readable labels shared by logs and the web debug stream."""
from .protocol import TASK_ALIGN, TASK_SCAN, TASK_TURNTABLE

TASK_NAMES = {TASK_SCAN: "scan", TASK_TURNTABLE: "turntable", TASK_ALIGN: "align"}
TASK_LABELS = {TASK_SCAN: "扫码", TASK_TURNTABLE: "转盘三区域颜色", TASK_ALIGN: "三圆位姿"}
COLOR_NAMES = {0: "认不出", 1: "红", 2: "黄", 3: "蓝", 4: "绿", 5: "黑", 6: "浅蓝"}
