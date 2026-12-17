"""Single-mode application entry point: ``python -m src.main``.

Vision is an on-demand instrument: camera and serial are mandatory and the
process fails fast with a non-zero exit code when either cannot be used. The
only runtime output channel for debugging is the configured web debug stream
(``config/default.yaml`` -> ``web``); no local OpenCV windows are opened.
"""
import json
import logging
import sys
import time

from .config import Config
from .core.fsm import MatchFSM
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
        calib = self._load_calibration()
        self.perceive = VisionPerceive(self.cam, self.cfg, calib=calib)
        self.fsm = MatchFSM(self.cfg, self.link, self.perceive)
        self.stream = self._start_web_stream()
        self.view = DebugView(self.cfg)
        if self.stream is not None:
            self.view.attach_sink(self.stream.push)

    def _load_calibration(self):
        path = self.cfg.camera_calib_file
        if not path or not self.cfg.calib_exists:
            print("[警告] 没有可用相机外参：任务 3（三圆位姿）将一律回 ST_NOT_READY。"
                  "请按 README §6 标定并设置 camera_calib_file。"
                  "任务 2（转盘三区域颜色）是像素域的，不受影响。")
            log_event(self.logger, "CALIB_MISSING",
                      path=path, exists=self.cfg.calib_exists,
                      task3_status="ST_NOT_READY")
            return None
        from .algorithms.geometry import load_camera_calib

        try:
            calib = load_camera_calib(path)
        except Exception as exc:
            print("[警告] 相机外参加载失败（%s）：%s" % (path, exc))
            log_event(self.logger, "CALIB_INVALID", path=path, error=str(exc),
                      task3_status="ST_NOT_READY")
            return None
        scale = getattr(getattr(calib, "image_to_robot", None), "scale", None)
        log_event(self.logger, "CALIB_LOADED", path=path, scale_mm_per_px=scale,
                  focal_px=calib.focal_px)
        return calib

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
        print("[网页调试] 已开启，在浏览器里打开（与视觉在同一局域网的电脑）：")
        for url in urls:
            print("    %s" % url)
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
            if self.view is not None and self.view.due(now):
                if not self.view.update(self.perceive, self.fsm, now):
                    break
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


def main():
    try:
        cfg = Config.load()
    except Exception as exc:
        print("[错误] 配置加载失败：%s" % (exc,), file=sys.stderr)
        return 1

    log_path = setup_logging(cfg.log_dir)
    logger = logging.getLogger("main")
    effective = cfg.as_dict()
    print("[启动] 生效配置：")
    print(json.dumps(effective, ensure_ascii=False, indent=2, sort_keys=True))
    logger.info("STARTUP_CONFIG log_file=%s", log_path,
                extra={"event": "STARTUP_CONFIG", "config": effective,
                       "log_file": str(log_path)})

    app = Application(cfg)
    exit_code = 0
    try:
        app.start()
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
    finally:
        app.close()

    if app.fsm is None:
        return exit_code or 1

    fsm = app.fsm
    for entry in fsm.log_events:            # state transitions and key events
        print(entry)
    print(f"final_state={fsm.state} "
          f"counts={fsm.counts} bad={fsm.bad_requests} resends={fsm.resends}")
    log_event(logger, "FINAL_STATE", state=fsm.state, fsm_state=fsm.state,
              counts={str(k): v for k, v in fsm.counts.items()},
              bad_requests=fsm.bad_requests, resends=fsm.resends,
              exit_code=exit_code or (0 if fsm.state != "SAFESTOP" else 1))
    if fsm.state == "SAFESTOP":
        return 1
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
