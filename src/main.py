"""入口装配：python -m src.main --config config/default.yaml --mode sim|live|replay

V2.2.0 的视觉只做三件事，全部**按需应答**，所以装配很轻：没有位姿滤波器、
没有校准闭环、没有周期上报，也没有场地图——视觉不再需要知道自己在场地哪里。

- sim：MockMcu + SimScene 合成感知，虚拟时钟逐步驱动，完全可复现。
- live/replay：make_camera 相机帧驱动 VisionPerceive，链路为真实串口 SerialLink。
  任务 2（转盘三区域颜色）整条路都在像素域，不需要相机外参；任务 3（三圆位姿）
  靠外参里的 ``focal_px`` 预测圆的像素半径并校验尺度，缺了认不出那三个圆，
  一律回「没准备好」——绝不瞎猜尺度。
- ``--debug``：弹出实时叠加图，把识别结果画在画面上并带滑条，用来现调参数。
- ``--debug-task scan|turntable|align``：自驱调试。视觉自己反复发这一条请求、
  不等电控，也不打开串口，一直重复到按 Ctrl-C 或到 ``--max-seconds``。
- ``--port N``：在这个端口上提供网页调试流（只读，见 ``docs/debug-stream-v1.md``），
  浏览器用 ``frontend/`` 里的页面连上来即可看到画面与调试信息。不需要显示器。
"""
import argparse
import time

from .config import load_config
from .core.fsm import MatchFSM
from .core.protocol import TASK_ALIGN, TASK_SCAN, TASK_TURNTABLE
from .devices.link import MockMcu, SerialLink
from .devices.selfdrive import SelfDriveLink, TASK_LABELS, parse_task
from .devices.sim_scene import SimScene
from .logsetup import setup_logging


def _build_sim(cfg):
    sim_cfg = cfg.get("sim") or {}
    # 视觉不再上报位姿，模拟器也就不需要里程漂移这些参数了。
    mcu = MockMcu()
    scene = SimScene(jitter_px=sim_cfg.get("jitter_px", 0.3),
                     omega01=sim_cfg.get("turntable_omega01", 600),
                     stop_after_s=sim_cfg.get("turntable_stop_after_s"),
                     regions=(cfg.get("turntable") or {}).get("regions"))
    return mcu, scene


def _build_live(cfg, mode, with_link=True):
    from .algorithms.geometry import load_camera_calib
    from .devices.camera import make_camera
    from .devices.vision import VisionPerceive

    calib = None
    calib_path = cfg.get("camera_calib_file")
    if calib_path:
        calib = load_camera_calib(calib_path)
    if calib is None:
        # 启动时不拦，但要大声说出来：没有外参时任务 3 会一直回「没准备好」，
        # 现场很容易误判成「没看到东西」而去乱调阈值。任务 2 整条路都在像素域，
        # 不需要外参；任务 3 还有两条路——主圆外圈实测，或按请求里的相机高度与
        # focal_px 现算；两条都不通才失败。
        print("[警告] 没有可用相机外参：任务 3（三圆位姿）将一律回 ST_NOT_READY。"
              "请按 README §6 标定并设置 camera_calib_file。"
              "任务 2（转盘三区域颜色）是像素域的，不受影响。")
    cam = make_camera(cfg, mode)
    # 自驱调试不接电控：串口常常根本没插，打开只会直接报错。
    link = SerialLink(cfg["serial"]["port"], cfg["serial"]["baudrate"]) \
        if with_link else None
    return link, VisionPerceive(cam, cfg, calib=calib)


def _sim_dialog(mcu, now):
    """模拟电控按比赛流程问话：扫码 → 问转盘三个区域的颜色 → 问三圆位姿。

    这里刻意写得像真实电控：**只在需要的时候问，问完等结果**。视觉不知道
    「现在该干什么」，完全由这几帧请求驱动。
    """
    if TASK_SCAN not in mcu.requests:
        mcu.request_scan(now)
    elif mcu.plan is not None and TASK_TURNTABLE not in mcu.requests:
        mcu.request_turntable(now)
    elif mcu.colors and TASK_ALIGN not in mcu.requests:
        mcu.request_align(now)


def _selfdrive_link(cfg, debug_task, repeat_interval=None, align_l_mm=None,
                    camera_height_mm=None):
    """按命令行与配置造一条自驱链路（命令行优先，配置缺省再兜一层默认值）。"""
    dt = cfg.get("debug_task") or {}

    def pick(cli, key, default):
        if cli is not None:
            return cli
        return dt.get(key, default)

    return SelfDriveLink(
        parse_task(debug_task),
        repeat_interval_s=pick(repeat_interval, "repeat_interval_s", 1.0),
        align_l_mm=pick(align_l_mm, "align_l_mm", 600.0),
        camera_height_mm=pick(camera_height_mm, "camera_height_mm", 600.0),
    )


def run(cfg_path, mode, max_seconds=120.0, debug=None, debug_task=None,
        repeat_interval=None, align_l_mm=None, camera_height_mm=None,
        trace=False, port=None):
    cfg = load_config(cfg_path)

    if debug_task:
        # 自驱调试：链路自己发请求，不接串口，也不需要电控。
        link = _selfdrive_link(cfg, debug_task, repeat_interval, align_l_mm,
                               camera_height_mm)
        if mode == "sim":
            _, perceive = _build_sim(cfg)
        else:
            _, perceive = _build_live(dict(cfg, mode=mode), mode,
                                      with_link=False)
    elif mode == "sim":
        link, perceive = _build_sim(cfg)
    else:
        link, perceive = _build_live(dict(cfg, mode=mode), mode)

    fsm = MatchFSM(cfg, link, perceive)
    if trace:
        # 每次任务 3 解算完都把完整过程打印出来：检出 → 半径过滤 → 尺度校验
        # → 挑三圆 → 消歧 → 换算。判定本身不受影响，只是把中间量留下。
        from .algorithms.circle_pose import format_trace

        rounds = {"n": 0}

        def _print_trace(pose):
            rounds["n"] += 1
            print(format_trace(pose, rounds["n"]))

        fsm.trace_printer = _print_trace

    # 调试叠加图：默认关闭，配置或命令行显式打开才装配。
    # 它只在主循环里按固定间隔刷一帧，不改任何测量行为。
    view = None
    want_debug = _debug_enabled(cfg) if debug is None else bool(debug)
    # 网页调试流：给了端口就开，而且不需要显示器。它与窗口共用同一次取数，
    # 所以开着网页不会再多读一帧相机、也不会多算一遍检出。
    stream = _build_stream(cfg, mode, port,
                           link.task if debug_task else None)
    if want_debug or stream is not None:
        from .devices.debugview import DebugView

        dv = cfg.get("debug_view") or {}
        view = DebugView(cfg, interval_ms=dv.get("interval_ms", 100),
                         trackbars=dv.get("trackbars", True),
                         scale=dv.get("scale", 1.0),
                         log_dir=cfg.get("log_dir", "logs"),
                         trace=bool(trace) or stream is not None,
                         # 自驱调试只调一条任务：画面上只画那一条相关的东西，
                         # 别的任务既不画也不算（任务 3 的同心圆每帧要花约 0.1 秒）
                         focus_task=link.task if debug_task else None,
                         font_px=dv.get("font_px", 18.0),
                         # 只要网页、不要窗口：窗口连建都不建，数据照样取
                         headless=not want_debug)
        if stream is not None:
            view.attach_sink(stream.push)

    if debug_task:
        print("[自驱调试] 反复执行「%s」，每 %.2fs 一轮；"
              "不接电控、不发串口。Ctrl-C 或到时限退出。" % (
                  TASK_LABELS[link.task], link.repeat_interval_s))
        if link.task == TASK_ALIGN:
            print("[自驱调试] 任务 3 的请求带臂伸出长度 l=%.0fmm、"
                  "相机相对 machine 原点高度 h=%.0fmm（h 填错时尺度会按比例偏）" % (
                      link.align_l_mm, link.camera_height_mm))

    try:
        if mode == "sim":
            # 虚拟时钟：固定 dt 逐步驱动，无墙钟竞态 → e2e 完全确定性、可复现。
            now, dt = 0.0, 0.02
            while now < max_seconds and fsm.state != "SAFESTOP":
                link.tick(now)
                if not debug_task:
                    _sim_dialog(link, now)
                perceive.advance(dt)
                fsm.step(now)
                if view is not None and view.due(now):
                    if not view.update(perceive, fsm, now):
                        break
                now += dt
        else:
            t0 = time.monotonic()
            while time.monotonic() - t0 < max_seconds and fsm.state != "SAFESTOP":
                now = time.monotonic() - t0
                fsm.step(now)
                if view is not None and view.due(now):
                    if not view.update(perceive, fsm, now):
                        break
                time.sleep(0.02)
    except KeyboardInterrupt:
        # 自驱调试本来就该一直跑下去，Ctrl-C 是正常退出方式，不是故障。
        print("\n[自驱调试] 已中断。")

    if view is not None:
        view.close()
    if stream is not None:
        stream.close()
    return fsm


def _build_stream(cfg, mode, port, focus):
    """按命令行与配置装配网页调试流；没给端口就返回 None。

    端口命令行优先，其次是 ``debug_view.port``。装配失败（端口被占用）只提示
    一句，不影响比赛程序——它是调试的旁路，不该因为一个端口把主程序带倒。
    """
    want = port
    if want is None:
        want = (cfg.get("debug_view") or {}).get("port")
    if want in (None, 0, "", False):
        return None
    from .devices.webstream import WebStream

    dv = cfg.get("debug_view") or {}
    stream = WebStream(want, host=dv.get("host", "0.0.0.0"), mode=mode,
                       focus=focus, interval_ms=dv.get("interval_ms", 100),
                       cfg=cfg, jpeg_quality=dv.get("jpeg_quality", 80),
                       max_width=dv.get("max_width", 1280))
    if not stream.start():
        return None
    print("[网页调试] 已开启，在浏览器里打开（与视觉在同一局域网的电脑）：")
    for url in stream.urls():
        print("    %s" % url)
    return stream


def _debug_enabled(cfg):
    """``debug_view.enabled`` 或旧式布尔写法都认。缺省关闭。"""
    dv = cfg.get("debug_view")
    if isinstance(dv, dict):
        return bool(dv.get("enabled", False))
    return bool(dv)


def main(argv=None):
    ap = argparse.ArgumentParser(description="gongchuang-vision 比赛入口")
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--mode", choices=["sim", "live", "replay"], default=None,
                    help="缺省读配置 mode 键")
    ap.add_argument("--max-seconds", type=float, default=120.0)
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--debug", dest="debug", action="store_true",
                     default=None, help="强制打开实时叠加图")
    grp.add_argument("--no-debug", dest="debug", action="store_false",
                     help="强制关闭实时叠加图")
    ap.add_argument("--debug-task", choices=["scan", "turntable", "align"],
                    default=None,
                    help="自驱调试：只反复跑这一条任务，不等电控、不开串口")
    ap.add_argument("--repeat-interval", type=float, default=None,
                    help="自驱调试：收到结果后隔几秒再发下一条（缺省读配置）")
    ap.add_argument("--align-l", type=float, default=None,
                    help="自驱调试任务 3：臂伸出长度 l（mm）")
    ap.add_argument("--align-height", type=float, default=None,
                    help="自驱调试任务 3：相机相对 machine 原点的高度 h（mm），"
                         "填错尺度会按比例偏")
    ap.add_argument("--trace", action="store_true", default=False,
                    help="打印任务 3 的完整识别过程（检出→半径过滤→尺度校验→"
                         "挑三圆→消歧→换算），叠加图同时画出保留/舍去的圆与 circle sys")
    ap.add_argument("--port", type=int, default=None,
                    help="在这个端口上提供网页调试流（--debug-task、--debug 可照常叠加）；"
                         "缺省读 debug_view.port，都没给就不开")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    setup_logging(cfg.get("log_dir", "logs"))  # 结构化 JSONL 运行日志（复盘用）
    mode = args.mode or cfg.get("mode", "sim")
    fsm = run(args.config, mode, max_seconds=args.max_seconds,
              debug=args.debug, debug_task=args.debug_task,
              repeat_interval=args.repeat_interval,
              align_l_mm=args.align_l, camera_height_mm=args.align_height,
              trace=args.trace, port=args.port)
    for e in fsm.log_events:  # 状态迁移与关键事件
        print(e)
    # 视觉单元是按需应答的仪器，不判断比赛何时结束，因此没有「完成」这个终态。
    # 退出码只区分「正常运行到时限」与「进入安全停止」。
    print(f"final_state={fsm.state} "
          f"counts={fsm.counts} bad={fsm.bad_requests} resends={fsm.resends}")
    return 0 if fsm.state != "SAFESTOP" else 1


if __name__ == "__main__":
    raise SystemExit(main())
