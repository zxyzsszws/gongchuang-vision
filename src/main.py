"""Single-mode application entry point: ``python -m src.main``.

Vision is an on-demand instrument: camera and serial are mandatory and the
process fails fast with a non-zero exit code when either cannot be used. The
only runtime output channel for debugging is the configured web debug stream
(``config/default.yaml`` -> ``web``); no local OpenCV windows are opened.
"""
import logging
import sys
import time
import traceback

from .config import Config
from .core.fsm import MatchFSM
from .core.protocol import TASK_ALIGN, TASK_SCAN, TASK_TURNTABLE
from .core.telemetry import log_event
from .devices.camera import CameraError, CameraFactory
from .devices.link import LinkError, SerialLink
from .devices.preview import DebugView
from .devices.vision import VisionPerceive
from .devices.webstream import WebStream
from .logsetup import setup_logging


class Application:
    """Owns the hardware, perception pipeline, FSM and debug stream lifecycle."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.logger = logging.getLogger("main")
        self.cam = None
        self.link = None
        self.perceive = None
        self.fsm = None
        self.stream = None
        self.view = None

    def start(self):
        self.cam = CameraFactory(self.cfg).create()
        self.link = SerialLink(self.cfg.serial.port, self.cfg.serial.baudrate)
        self.perceive = VisionPerceive(self.cam, self.cfg)
        self.stream = self._start_web_stream()
        self.view = (DebugView(self.cfg, self.cam)
                     if self.stream is not None else None)
        if self.view is not None:
            self.view.attach_sink(self.stream.push)
        self.fsm = MatchFSM(
            self.cfg, self.link, self.perceive,
            publisher=self.view.publish if self.view is not None else None)

    def _start_web_stream(self):
        web = self.cfg.web
        if not web.port:
            log_event(self.logger, "WEB_STREAM_DISABLED", port=web.port)
            return None
        stream = WebStream(
            web.port, host=web.host, interval_ms=web.interval_ms,
            cfg=self.cfg.as_dict(), jpeg_quality=web.jpeg_quality,
            max_width=web.max_width)
        if not stream.start():
            log_event(self.logger, "WEB_STREAM_FAILED", host=web.host,
                      port=web.port, interval_ms=web.interval_ms,
                      jpeg_quality=web.jpeg_quality, max_width=web.max_width)
            return None
        urls = stream.urls()
        log_event(self.logger, "WEB_STREAM_START", host=web.host, port=web.port,
                  urls=urls, interval_ms=web.interval_ms,
                  jpeg_quality=web.jpeg_quality, max_width=web.max_width)
        return stream

    def run(self):
        t0 = time.monotonic()
        interval = max(0.001, self.cfg.timing.frame_interval_s)
        while self.fsm.state != "SAFESTOP":
            now = time.monotonic() - t0
            self.fsm.step(now)
            if self.stream is not None:
                self.stream.poll_events(self.fsm, now)
            time.sleep(interval)

    def close(self):
        if self.view is not None:
            self.view.close()
            self.view = None
        if self.stream is not None:
            self.stream.close()
            self.stream = None
        if self.link is not None:
            close = getattr(self.link, "close", None)
            if close is not None:
                close()
            self.link = None
        if self.cam is not None:
            self.cam.release()
            self.cam = None


def _print_startup(cfg, log_path, app):
    """终端只打印关键硬件/入口摘要；完整配置在 JSONL 的 STARTUP_CONFIG 里。"""
    cam = cfg.camera
    qr = cam.qr_index
    qr_text = "复用主摄" if qr is None or qr == cam.main_index else str(qr)
    web = cfg.web
    if app.stream is not None:
        web_text = "  ".join(app.stream.urls())
    elif not web.port:
        web_text = "已关闭（web.port=0）"
    else:
        web_text = "启动失败（端口 %s 不可用）" % web.port
    print("[启动] 视觉应答服务")
    print("  主摄: %s（%dx%d @ %g fps）" % (
        cam.main_index, cam.width, cam.height, cam.fps))
    print("  扫码相机: %s" % qr_text)
    print("  串口: %s @ %s" % (cfg.serial.port, cfg.serial.baudrate))
    print("  网页调试: %s" % web_text)
    print("  日志: %s" % log_path)


def main():
    try:
        cfg = Config.load()
    except Exception as exc:
        print("[错误] 配置加载失败：%s" % (exc,), file=sys.stderr)
        return 1

    log_path = setup_logging(cfg.log_dir)
    logger = logging.getLogger("main")
    effective = cfg.as_dict()
    logger.info("STARTUP_CONFIG log_file=%s", log_path,
                extra={"event": "STARTUP_CONFIG", "config": effective,
                       "log_file": str(log_path)})

    app = Application(cfg)
    exit_code = 0
    try:
        app.start()
        _print_startup(cfg, log_path, app)
        try:
            app.run()
        except KeyboardInterrupt:
            print("\n[运行] 收到中断，正在退出。")
            log_event(logger, "INTERRUPTED", state=app.fsm.state,
                      fsm_state=app.fsm.state)
    except (CameraError, LinkError) as exc:
        print("[错误] %s" % (exc,), file=sys.stderr)
        state = app.fsm.state if app.fsm is not None else "-"
        log_event(logger, "FATAL", error=str(exc),
                  error_type=type(exc).__name__, fsm_state=state)
        exit_code = 1
    except Exception as exc:
        state = app.fsm.state if app.fsm is not None else "-"
        trace = traceback.format_exc()
        print("[错误] 运行异常：%s: %s" % (type(exc).__name__, exc),
              file=sys.stderr)
        print(trace, file=sys.stderr)
        log_event(logger, "FATAL", error=str(exc),
                  error_type=type(exc).__name__, fsm_state=state,
                  traceback=trace)
        exit_code = 1
    finally:
        app.close()

    if app.fsm is None:
        return exit_code or 1

    fsm = app.fsm
    counts = fsm.counts
    print("[结束] 状态=%s | 任务1=%s 任务2=%s 任务3=%s | 非法请求=%s 重发=%s | 日志=%s" % (
        fsm.state, counts.get(TASK_SCAN, 0), counts.get(TASK_TURNTABLE, 0),
        counts.get(TASK_ALIGN, 0), fsm.bad_requests, fsm.resends, log_path))
    log_event(logger, "FINAL_STATE", state=fsm.state, fsm_state=fsm.state,
              counts={str(k): v for k, v in fsm.counts.items()},
              bad_requests=fsm.bad_requests, resends=fsm.resends,
              exit_code=exit_code or (0 if fsm.state != "SAFESTOP" else 1))
    if fsm.state == "SAFESTOP":
        return 1
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
