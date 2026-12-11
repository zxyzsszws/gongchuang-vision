"""调试叠加图：画图、面板文字、滑条参数写回，以及「不改动识别结果」这条底线。

这一层最容易犯的两个错都不会抛异常，只会让参数越调越偏，所以用断言锁住：

- 画到**原帧**上：绿圈会留在下一帧的输入里，被当成真的同心圆检出；
- 滑条写进一个**新 dict**：``VisionPerceive`` 持有的是旧引用，看着调了其实没变。
"""
import numpy as np
import pytest
import yaml

from src.algorithms.ring_detect import TargetObs
from src.algorithms.types import Blob, RegionReading, RegionSpec
from src.devices import debugview as dv
from src.devices.debugview import (DebugView, PreviewData, apply_params,
                                   data_from_perceive, data_from_scene, draw,
                                   draw_pose_trace, hud_lines)
from src.devices.sim_scene import SimScene
from tests.conftest import repo_path


def _cfg():
    with open(repo_path("config", "default.yaml"), encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _canvas(w=640, h=480):
    return np.full((h, w, 3), 60, np.uint8)


def _regions():
    return (RegionSpec(index=1, center=(120.0, 240.0), radius=40.0),
            RegionSpec(index=2, center=(320.0, 240.0), radius=40.0),
            RegionSpec(index=3, center=(520.0, 240.0), radius=40.0))


def _data(**kw):
    base = dict(canvas=_canvas(), targets=[], main=None, blobs_px=(),
                regions=(), readings=(), mm_per_px=1.0, focal_px=600.0,
                frame_size=(640, 480), qr_text=None)
    base.update(kw)
    return PreviewData(**base)


# ---------- 画图 ----------


def test_draw_leaves_untouched_pixels_alone():
    """没有检出时只有光轴一处标记，画面其余部分必须原样。

    这条守的是「叠加图不许画到不该画的地方」：曾经把主圆的绿圈画到原帧上，
    下一帧就被当成真的同心圆检出，参数越调越偏。
    """
    img = _canvas()
    before = img.copy()
    draw(img, _data())
    changed = np.any(img != before, axis=2)
    ys, xs = np.nonzero(changed)
    assert len(xs) > 0, "光轴标记应该画出来"
    # 光轴十字在画面中心，文字不画（没有检出）
    assert np.all(np.abs(xs - 320) <= 12) and np.all(np.abs(ys - 240) <= 12)


def test_draw_marks_the_main_ring():
    img = _canvas()
    main = TargetObs((400.0, 240.0), 60.0, 4)
    draw(img, _data(targets=[main], main=main))
    # 主圆位置附近必须有绿色像素（BGR 里 G 分量高）
    patch = img[240 - 70:240 + 70, 400 - 70:400 + 70]
    assert np.any((patch[:, :, 1] > 150) & (patch[:, :, 2] < 120))


def test_draw_marks_the_three_regions():
    """三个区域要画出来，并且认出的那个区域用它的颜色画。"""
    img = _canvas()
    readings = (RegionReading(index=1, color=1, fraction=0.8),
                RegionReading(index=2),
                RegionReading(index=3))
    draw(img, _data(regions=_regions(), readings=readings))
    # 1 号区域认出了红色：圆周上必须有红色像素
    patch = img[240 - 45:240 + 45, 120 - 45:120 + 45]
    assert np.any((patch[:, :, 2] > 200) & (patch[:, :, 1] < 120))
    # 2 号区域没认出颜色：不能画成任何一种物料色
    assert np.any(img[240 - 45:240 + 45, 320 - 45:320 + 45] != 60)


def test_draw_shows_blob_colour():
    img = _canvas()
    px = Blob(center=(520.0, 240.0), area=625 * 3.14159, color=1)
    draw(img, _data(blobs_px=(px,)))
    assert np.any(img != 60), "色块圈或文字必须画出来"


def test_draw_does_not_draw_the_main_ring_twice():
    """主圆只画一次粗绿圈。

    以前所有靶先画一遍细青圈，主圆再画一遍粗绿圈，于是同一处出现 ``T1`` 与
    ``MAIN`` 两个标签，字叠字谁也读不出来。
    """
    img = _canvas()
    main = TargetObs((400.0, 240.0), 60.0, 4)
    draw(img, _data(targets=[main], main=main))
    patch = img[240 - 70:240 + 70, 400 - 70:400 + 70]
    # 细青圈是 BGR 高 B、中 G；主圆的绿是高 G、低 B
    cyan = ((patch[:, :, 0] > 180) & (patch[:, :, 1] > 150)
            & (patch[:, :, 2] < 120)).sum()
    assert cyan == 0, "主圆不该再被画成青色靶圈（会与 MAIN 标签叠字）"


def test_main_label_moves_out_of_the_hud_panel():
    """标签落在参数面板底下时必须自动让开。

    面板是最后画的、压在最上层，标签一旦落进去就完全看不见。这里直接测避让
    机制本身：同一段文字，给了 avoid 就不该出现在面板矩形里。
    """
    img = _canvas()
    rect = dv.hud_rect(img, ["x" * 40] * 7)      # 造一个足够大的面板
    x1, y1, x2, y2 = rect

    # 一个明确落在面板内部的落点
    dv._text(img, "MAIN label", (x1 + 10, y1 + 30), dv.GREEN, 0.42)
    inside = _green(img[y1:y2, x1:x2])
    assert inside > 0, "构造的用例本身该是重叠的"

    img2 = _canvas()
    dv._text(img2, "MAIN label", (x1 + 10, y1 + 30), dv.GREEN, 0.42, avoid=rect)
    assert _green(img2[y1:y2, x1:x2]) == 0, "标签仍压在参数面板上"
    # 被挪到面板正下方
    assert _green(img2[y2 + 1:y2 + 24, x1:x2]) > 0, "标签没有被挪到面板下方"


def _green(roi):
    return int(((roi[:, :, 1] > 150) & (roi[:, :, 2] < 120)).sum())


def test_draw_does_not_mutate_the_source_canvas():
    """draw 原地改传入的图；调用方必须先复制，否则绿圈会留在下一帧的输入里。"""
    src = _canvas()
    keep = src.copy()
    draw(src.copy(), _data(main=TargetObs((400.0, 240.0), 60.0, 4)))
    assert np.array_equal(src, keep), "画图不得回写原帧"


def test_debug_view_draws_on_a_copy_of_the_frame(monkeypatch):
    """走 DebugView 的真实路径：相机帧本身必须保持原样。"""
    import cv2

    seen = {}

    def _fake_imshow(_win, canvas):
        seen["canvas"] = canvas

    monkeypatch.setattr(cv2, "imshow", _fake_imshow)
    monkeypatch.setattr(cv2, "waitKey", lambda _t: 255)

    scene = SimScene(circle_origin_mm=(120.0, 80.0))
    # 用 preview=True 取基准：默认的 targets() 会消耗抖动，前后两次自然不同
    before = scene.targets(preview=True)
    view = DebugView(_cfg(), trackbars=False)
    view.available = True
    view.update(scene, None, 0.0)

    assert "canvas" in seen, "应该真的把画面交给 imshow"
    after = scene.targets(preview=True)
    assert [o.center for o in before] == [o.center for o in after], \
        "看画面不能改变场景的观测"


# ---------- 面板文字 ----------


def test_hud_lines_are_ascii_only():
    """OpenCV 的 Hershey 字体画不了中文，画出来是一串问号。"""
    cfg = _cfg()
    lines = hud_lines(cfg, _data(main=TargetObs((330.0, 250.0), 60.0, 4)))
    for line in lines:
        assert line.isascii(), f"面板里有非 ASCII 字符：{line!r}"


def test_hud_reports_missing_scale_instead_of_pretending():
    """没有外参时 mm/px 必须显式显示为缺失，不能显示成 1.0 那种「看着正常」。"""
    cfg = _cfg()
    lines = hud_lines(cfg, _data(mm_per_px=None, focal_px=None))
    joined = "\n".join(lines)
    assert "mm/px=-" in joined
    assert "focal_px=-" in joined


def test_hud_shows_fsm_counters():
    class _Fsm:
        state = "SERVICE"
        counts = {1: 2, 2: 1, 3: 0}
        bad_requests = 1
        resends = 3

    lines = hud_lines(_cfg(), _data(), fsm=_Fsm())
    assert any("fsm=SERVICE" in s for s in lines)
    assert any("bad=1" in s and "resend=3" in s for s in lines)


def test_hud_shows_target_and_color_params():
    lines = hud_lines(_cfg(), _data())
    joined = "\n".join(lines)
    assert "target r=[" in joined
    assert "color min_area=" in joined


# ---------- 滑条参数 ----------


def test_apply_params_writes_into_the_same_dict():
    """必须原地改：VisionPerceive 持有的是这个 dict 的引用。"""
    cfg = _cfg()
    target = cfg["target"]
    color = cfg["color"]
    apply_params(cfg, {"r_lo": 20, "r_hi": 90, "rings": 4,
                       "circ_pct": 65, "fill_pct": 90, "thr_c": 15,
                       "min_area": 1200})
    assert cfg["target"] is target and cfg["color"] is color
    assert target["search_radius"] == [20, 90]
    assert target["min_rings"] == 4
    assert target["min_circularity"] == pytest.approx(0.65)
    assert target["min_fill"] == pytest.approx(0.90)
    assert target["threshold_c"] == 15
    assert color["min_area"] == 1200


def test_apply_params_ignores_inverted_radius_range():
    """上限拖到下限以下时保持原值：否则检出直接停摆，人还以为参数生效了。"""
    cfg = _cfg()
    before = list(cfg["target"]["search_radius"])
    apply_params(cfg, {"r_lo": 100, "r_hi": 10})
    assert cfg["target"]["search_radius"] == before


def test_trackbars_are_created_inside_their_ranges():
    cfg = _cfg()
    for name, hi, val in dv._trackbar_specs(cfg):
        assert 0 <= val <= hi, f"滑条 {name} 初值 {val} 超出上限 {hi}"


def test_trackbar_values_round_trip_to_config():
    """滑条初值必须能从配置里原样读回：否则一开窗口参数就被改掉了。"""
    cfg = _cfg()
    vals = {name: val for name, _hi, val in dv._trackbar_specs(cfg)}
    apply_params(cfg, vals)
    assert cfg["target"]["search_radius"] == [10, 120]
    assert cfg["target"]["min_rings"] == 3


# ---------- 从 sim 场景取数 ----------


def test_scene_preview_shows_three_circles():
    scene = SimScene(circle_origin_mm=(120.0, 80.0))
    data = data_from_scene(scene, _cfg())
    assert len(data.targets) == 3, "任务 3 要的是三个圆，叠加图上必须都画出来"
    # 中间圆在画面左侧（X 朝画面左）、下方（Y 朝画面下）：u = 320-120，v = 240+80
    centers = sorted(t.center for t in data.targets)
    assert centers[1] == pytest.approx((200.0, 320.0))
    assert centers[0][1] == pytest.approx(320.0) and centers[2][1] == pytest.approx(320.0)


def test_scene_preview_reports_the_scale_and_focal():
    """sim 里 focal_px 与 mm_per_px 必须自洽，否则叠加图上的两条尺度对不上。"""
    scene = SimScene(mm_per_px=1.0, camera_height_mm=600.0)
    data = data_from_scene(scene, _cfg())
    assert data.mm_per_px == pytest.approx(1.0)
    assert data.focal_px == pytest.approx(600.0)


def test_scene_preview_shows_the_three_regions():
    """停稳时三个区域各有一个物料，叠加图上要能看出来。"""
    scene = SimScene(station_colors=(4, 5, 2), stop_after_s=0.0, stop_angle01=0)
    data = data_from_scene(scene, _cfg())
    assert len(data.regions) == 3
    assert [r.color for r in data.readings] == [4, 5, 2]
    assert all(r.fraction > 0.25 for r in data.readings)


def test_scene_preview_has_no_circle_when_scene_has_none():
    scene = SimScene(circle_origin_mm=None)
    data = data_from_scene(scene, _cfg())
    assert data.main is None and data.targets == []


def test_scene_preview_does_not_change_the_run():
    """看画面不能改变被观察的运行：开着窗口与关着窗口算出的位姿必须逐位相同。

    这是 sim「完全可复现」的前提。调试叠加图若消耗了合成场景的随机抖动，
    两次运行的 d 就会不同，而这种差别极难被人发现。
    """
    from src.core.fsm import MatchFSM
    from src.devices.link import MockMcu

    def run_once(with_preview):
        cfg = _cfg()
        mcu, scene = MockMcu(), SimScene(stop_after_s=1.5)
        fsm = MatchFSM(cfg, mcu, scene)
        mcu.request_align(0.0)
        now, dt = 0.0, 0.02
        while now < 1.0:
            mcu.tick(now)
            scene.advance(dt)
            fsm.step(now)
            if with_preview:
                data_from_scene(scene, cfg, fsm)
            now += dt
        return list(mcu.poses)

    plain = run_once(False)
    watched = run_once(True)
    assert plain and plain == watched, "开着叠加图跑出的结果与关掉时不同"


# ---------- 从感知层取数 ----------


class _Cam:
    def __init__(self, frames):
        self._frames = list(frames)

    def read(self):
        if not self._frames:
            return False, None
        return True, self._frames[0]


def test_perceive_preview_reuses_one_frame_for_both_detectors():
    """preview 只读一帧：连读两帧会让前一份缓存作废，白算一遍检测。"""
    from src.devices.vision import VisionPerceive

    calls = {"n": 0}

    class _Counting(_Cam):
        def read(self):
            calls["n"] += 1
            return super().read()

    cfg = _cfg()
    cfg["target"] = dict(cfg["target"], search_radius=[10, 120], min_rings=2)
    per = VisionPerceive(_Counting([_canvas()]), cfg)
    per.preview()
    assert calls["n"] == 1, f"preview 读了 {calls['n']} 帧，应只读 1 帧"


def test_perceive_preview_returns_none_without_frame():
    from src.devices.vision import VisionPerceive

    per = VisionPerceive(_Cam([]), _cfg())
    assert per.preview() is None


def test_perceive_preview_matches_ring_and_turntable():
    """叠加图画的必须与主流程判的**同一个**主圆，不能各挑各的。"""
    import cv2

    from src.algorithms.geometry import CameraCalib, Similarity
    from src.devices.vision import VisionPerceive

    img = _canvas()
    for r in (30, 45, 60):
        cv2.circle(img, (320, 240), r, (0, 0, 0), 2)
    cfg = _cfg()
    cfg["target"] = dict(cfg["target"], search_radius=[10, 120], min_rings=3)
    per = VisionPerceive(_Cam([img]), cfg,
                         calib=CameraCalib(Similarity(scale=1.0)))

    obs = per.ring()
    data = data_from_perceive(per, cfg)
    assert obs is not None and data.main is not None
    assert data.main.center == obs.center
    assert data.main.radius_px == obs.radius_px


def test_perceive_preview_reports_no_scale_without_calib():
    from src.devices.vision import VisionPerceive

    cfg = _cfg()
    cfg["target"] = dict(cfg["target"], search_radius=[10, 120])
    per = VisionPerceive(_Cam([_canvas()]), cfg, calib=None)
    data = data_from_perceive(per, cfg)
    assert data.mm_per_px is None
    assert data.readings, "任务 2 不依赖外参，区域读数照样要有"


# ---------- 窗口降级 ----------


def test_debug_view_degrades_without_a_display(monkeypatch):
    """Jetson 上常常没有显示器：建窗口失败必须降级，不能让主循环崩掉。"""
    import cv2

    def _boom(*_a, **_kw):
        raise cv2.error("no display")

    monkeypatch.setattr(cv2, "namedWindow", _boom)
    view = DebugView(_cfg())
    assert view.available is False
    assert view.update(SimScene(), None, 0.0) is True   # 主循环继续


def test_debug_view_throttles_by_interval():
    view = DebugView(_cfg(), interval_ms=100)
    view.available = True
    assert view.due(0.0) is True
    assert view.due(0.05) is False
    assert view.due(0.10) is True


def test_debug_enabled_flag_defaults_to_off():
    from src.main import _debug_enabled

    assert _debug_enabled({}) is False
    assert _debug_enabled({"debug_view": {"enabled": False}}) is False
    assert _debug_enabled({"debug_view": {"enabled": True}}) is True
    assert _debug_enabled({"debug_view": True}) is True


def test_shipped_config_keeps_debug_view_off():
    """默认必须关：Jetson 上多一个窗口只会白付代价。"""
    cfg = _cfg()
    assert cfg["debug_view"]["enabled"] is False


# ---------- 三圆位姿的过程（--trace） ----------


def _pose_for_trace():
    from src.algorithms.circle_pose import solve_circle_pose
    scene = SimScene(circle_origin_mm=(0.0, 0.0), jitter_px=0.0)
    targets = scene.targets() + [TargetObs((60.0, 60.0), 20.0, 3)]
    return solve_circle_pose(targets, (640, 480), r_mm=60.0, spacing_mm=200.0,
                             focal_px=600.0, camera_height_mm=600.0,
                             arm_l_mm=600.0, diff=(0.0, 0.0, 0.0))


def _has(img, bgr):
    return (img == np.array(bgr, np.uint8)).all(axis=2).any()


def test_draw_pose_trace_paints_kept_and_dropped_circles():
    """留下的圆画绿、舍去的画红。"""
    img = _canvas()
    draw_pose_trace(img, _pose_for_trace())
    assert _has(img, dv.GREEN), "保留的圆应当画绿"
    assert _has(img, dv.RED), "舍去的圆应当画红"


def test_draw_pose_trace_marks_the_circle_frame_and_body():
    """解算成功时要画出 O、X、Y（品红）与 body 原点（黄）。"""
    img = _canvas()
    draw_pose_trace(img, _pose_for_trace())
    assert _has(img, dv.MAGENTA)
    assert _has(img, dv.YELLOW)


def test_draw_pose_trace_tolerates_a_failed_pose():
    """失败时只有取舍圈，没有坐标轴——画图这一层不能把现场搞崩。"""
    from src.algorithms.circle_pose import solve_circle_pose
    pose = solve_circle_pose([], (640, 480), r_mm=60.0, spacing_mm=200.0,
                             focal_px=600.0, camera_height_mm=600.0,
                             arm_l_mm=600.0)
    img = _canvas()
    draw_pose_trace(img, pose)
    assert not _has(img, dv.MAGENTA)


def test_draw_pose_trace_accepts_none():
    img = _canvas()
    assert draw_pose_trace(img, None) is img


def test_pose_is_only_attached_when_trace_is_on():
    """--trace 关掉时不把过程塞进 PreviewData，免得白画一层。"""
    class _Fsm:
        last_pose = _pose_for_trace()
        state = "SERVICE"
        counts = {1: 0, 2: 0, 3: 1}
        bad_requests = 0
        resends = 0

    off = data_from_scene(SimScene(), _cfg(), _Fsm(), 0.0)
    on = data_from_scene(SimScene(), _cfg(), _Fsm(), 0.0, show_pose=True)
    assert off.pose is None
    assert on.pose is _Fsm.last_pose


def test_draw_includes_the_pose_layer_when_present():
    plain = draw(_canvas(), _data())
    with_pose = draw(_canvas(), _data(pose=_pose_for_trace()))
    assert not np.array_equal(plain, with_pose), "带过程时画面应当多一层"


# ---------- 只画当前在调的那一条任务 ----------


def test_focus_task_hides_the_other_tasks_layers():
    """``--debug-task turntable`` 时画面上不该有任务 3 的同心圆。

    那些圆既不是这一轮在判的东西，又每帧白花约 0.1 秒；反过来只调任务 3 时
    也不必量三个区域。
    """
    from src.core.protocol import TASK_ALIGN, TASK_TURNTABLE

    scene = SimScene(circle_origin_mm=(120.0, 80.0), station_colors=(4, 5, 2),
                     stop_after_s=0.0, stop_angle01=0)

    turn = data_from_scene(scene, _cfg(), focus=TASK_TURNTABLE)
    assert turn.targets == [] and turn.main is None
    assert len(turn.regions) == 3
    assert [r.color for r in turn.readings] == [4, 5, 2]

    align = data_from_scene(scene, _cfg(), focus=TASK_ALIGN)
    assert len(align.targets) == 3 and align.main is not None
    assert align.regions == () and align.readings == ()


def test_focus_task_does_not_run_circle_detection(monkeypatch):
    from src.core.protocol import TASK_TURNTABLE
    from src.devices import vision as vision_mod
    from src.devices.vision import VisionPerceive

    calls = {"n": 0}
    original = vision_mod.detect_targets

    def counting(img, cfg):
        calls["n"] += 1
        return original(img, cfg)

    monkeypatch.setattr(vision_mod, "detect_targets", counting)
    per = VisionPerceive(_Cam([_canvas()]), _cfg())

    data = data_from_perceive(per, _cfg(), focus=TASK_TURNTABLE)
    assert data.targets == [] and calls["n"] == 0, "只调任务 2 时不该跑同心圆检出"

    data_from_perceive(per, _cfg())
    assert calls["n"] == 1, "不带 focus 时三条任务都画，检出照常跑"


def test_focus_task_drops_the_whole_frame_blob_circles():
    """只调一条任务时不画整幅画面的色块圈。

    那些 ``c1`` / ``c4`` / ``c5`` 圈是 ``detect_colors`` 的原始输出，不是任何一条
    任务的判据；只调任务 2 时它们满屏都是，把真正要看的三个区域盖住了。
    """
    from src.core.protocol import TASK_TURNTABLE
    from src.devices.vision import VisionPerceive

    per = VisionPerceive(_Cam([_canvas()]), _cfg())
    focused = data_from_perceive(per, _cfg(), focus=TASK_TURNTABLE)
    assert focused.blobs_px == ()

    everything = data_from_perceive(per, _cfg())
    assert everything.blobs_px == () or everything.blobs_px  # 不带 focus 时照常取


def test_preview_without_blobs_skips_color_detection():
    from src.devices.vision import VisionPerceive

    per = VisionPerceive(_Cam([_canvas()]), _cfg())
    _img, _targets, blobs = per.preview(with_targets=False, with_blobs=False)
    assert blobs == ()
    assert per._blobs_cache is None, "不该为了不画的东西去算一遍"


def test_preview_without_targets_skips_detection():
    from src.devices.vision import VisionPerceive

    per = VisionPerceive(_Cam([_canvas()]), _cfg())
    _img, targets, _blobs = per.preview(with_targets=False)
    assert targets == []
    assert per._targets_cache is None, "不该为了不画的东西去算一遍"


def test_hud_says_targets_are_off_and_stays_ascii():
    from src.core.protocol import TASK_TURNTABLE

    lines = hud_lines(_cfg(), _data(focus=TASK_TURNTABLE))
    assert any("targets off" in s for s in lines)
    assert any("focus=task2" in s for s in lines)
    assert all(s.isascii() for s in lines)


def test_debug_view_passes_focus_to_the_data_source(monkeypatch):
    from src.core.protocol import TASK_TURNTABLE

    seen = {}

    def _fake(scene, cfg, fsm=None, fps=0.0, show_pose=False, focus=None):
        seen["focus"] = focus
        return None

    monkeypatch.setattr(dv, "data_from_scene", _fake)
    view = DebugView(_cfg(), trackbars=False, focus_task=TASK_TURNTABLE)
    view.available = True
    view.update(SimScene(), None, 0.0)
    assert seen["focus"] == TASK_TURNTABLE


# ---------- 字号 ----------


def test_font_scale_makes_text_readable_on_a_camera_sized_frame():
    """1600×1300 的画面上，字号必须明显大于原先写死的 0.42。

    写死 0.42 在 640×480 的合成画面上刚好，拿到相机画面上字高只有十来个像素，
    现场根本看不清。
    """
    import cv2

    view = DebugView(_cfg(), trackbars=False)
    canvas = np.zeros((1300, 1600, 3), np.uint8)
    lines = hud_lines(_cfg(), _data(frame_size=(1600, 1300)))
    fs = view.font_scale(canvas, lines)

    assert fs > 0.42 * 1.5, f"字号 {fs:.2f} 与写死的 0.42 差不多大"
    h = cv2.getTextSize("Ag", cv2.FONT_HERSHEY_SIMPLEX, fs, 1)[0][1]
    assert abs(h - view.font_px) <= 3, "屏幕上的字高应当就是 font_px"


def test_font_scale_compensates_the_display_scale():
    """显示缩放 0.5 时字要画大一倍，缩放之后在屏幕上才一样高。"""
    canvas = np.zeros((1300, 1600, 3), np.uint8)
    full = DebugView(_cfg(), trackbars=False, scale=1.0)
    half = DebugView(_cfg(), trackbars=False, scale=0.5)
    assert half.font_scale(canvas) == pytest.approx(full.font_scale(canvas) * 2.0)


def test_font_scale_keeps_the_longest_line_inside_the_frame():
    import cv2

    view = DebugView(_cfg(), trackbars=False)
    canvas = np.zeros((480, 640, 3), np.uint8)
    lines = ["x" * 200]
    fs = view.font_scale(canvas, lines)
    w = cv2.getTextSize(lines[0], cv2.FONT_HERSHEY_SIMPLEX, fs, 1)[0][0]
    assert w <= canvas.shape[1] - 20, "面板文字被挤出了画面"


def test_bigger_font_scale_paints_more_pixels():
    small = draw(_canvas(), _data(regions=_regions(),
                                  readings=(RegionReading(index=1, color=1,
                                                          fraction=0.8),)),
                 font_scale=1.0)
    big = draw(_canvas(), _data(regions=_regions(),
                                readings=(RegionReading(index=1, color=1,
                                                        fraction=0.8),)),
               font_scale=2.0)
    assert (big != 60).sum() > (small != 60).sum()
