"""配置层测试：V2.2.0 的 default.yaml 必须自洽，且不再残留旧版的死键。"""
import pytest

from src.config import cfg_get, load_config
from src.core.protocol import TASK_ALIGN, TASK_SCAN, TASK_TURNTABLE


def test_load_default_yaml():
    cfg = load_config("config/default.yaml")
    assert cfg_get(cfg, "serial.baudrate") == 115200
    assert cfg_get(cfg, "mode") in ("sim", "live", "replay")


def test_timing_keys_match_doc_table():
    """文档「表 1-12 时序参数」的每一项都必须在配置里有对应项。"""
    cfg = load_config("config/default.yaml")
    assert cfg_get(cfg, "timing.frame_interval_ms") == 20
    assert cfg_get(cfg, "timing.scan_timeout_s") == 3
    assert cfg_get(cfg, "timing.turntable_timeout_s") == 12
    assert cfg_get(cfg, "timing.max_bad_requests") == 5


def test_obsolete_timing_keys_are_gone():
    """V2.2.0 没有周期上报、没有 done，这些键留着只会诱导实现者加回来。"""
    cfg = load_config("config/default.yaml")
    for dead in ("ack_timeout_ms", "exec_timeout_ms", "ack_retry",
                 "pose_interval_ms", "turntable_interval_ms",
                 "heartbeat_ms", "link_timeout_s"):
        assert dead not in cfg["timing"], f"配置里仍残留 {dead!r}"


def test_retired_v1_keys_are_gone():
    """v1.0.0 / v2.0.0 的校准、导航、场地图配置在此版本已无对应代码。"""
    cfg = load_config("config/default.yaml")
    for dead in ("calib", "nav_timeout_s", "cal_timeout_s", "ring", "pose_hz",
                 "field_file"):
        assert dead not in cfg, f"配置里仍残留旧键 {dead!r}"


def test_target_detection_keys_present():
    cfg = load_config("config/default.yaml")
    for key in ("search_radius", "min_rings", "roi", "gaussian_ksize",
                "gaussian_sigma", "open_ksize", "open_iter",
                "threshold_block", "threshold_c", "min_dark", "min_drop",
                "arc_min_area", "arc_max_area", "arc_min_aspect",
                "arc_max_len", "seed_top", "seed_sep_px", "profile_angle",
                "profile_bands", "vote_blur", "peak_rel", "refine_step",
                "refine_rounds", "refine_top_k", "profile_margin",
                "ring_merge_px"):
        assert key in cfg["target"], f"target 配置缺 {key}"
    lo, hi = cfg["target"]["search_radius"]
    assert 0 < lo < hi


def test_circle_pose_keys_present():
    """三圆位姿的每个参数都要在配置里，且取值合法。"""
    cfg = load_config("config/default.yaml")
    circle = cfg["circle"]
    assert circle["r_mm"] > 0, "尺度全靠这个半径，必须为正"
    assert circle["spacing_mm"] > 0, "三圆间距是挑圆与验共线的依据"
    for key in ("radius_tol", "spacing_tol", "collinear_tol_px", "scale_tol",
                "diff_x", "diff_y", "diff_z"):
        assert key in circle, f"circle 配置缺 {key}"
    assert 0 < circle["radius_tol"] < 1
    assert 0 < circle["spacing_tol"] < 1


def test_max_match_mm_is_gone():
    """选靶不再按「离预测位置多远」筛（没有场地图也没有预测），这个键该消失。"""
    cfg = load_config("config/default.yaml")
    assert "max_match_mm" not in cfg["target"]


def test_ring_thresholds_are_sane():
    """环上「暗」占比与两侧落差是挡住纸面纹理的两道门限，不能设成摆设。"""
    cfg = load_config("config/default.yaml")
    t = cfg["target"]
    assert 0.5 < t["min_dark"] <= 1.0, "真环 0.8~1.0，纹理假峰 0.44~0.58"
    assert 0.0 < t["min_drop"] < 1.0
    assert t["arc_min_area"] < t["arc_max_area"]
    assert t["arc_min_aspect"] >= 1.0


def test_sim_keys_present():
    cfg = load_config("config/default.yaml")
    for key in ("jitter_px", "turntable_omega01", "turntable_stop_after_s"):
        assert key in cfg["sim"], f"sim 配置缺 {key}"
    for dead in ("drift_mm_per_m", "drift_deg_per_m", "leg_mm", "speed_mm_s",
                 "jitter_mm"):
        assert dead not in cfg["sim"], f"sim 里仍残留已删除的 {dead!r}"


def test_turntable_section_is_complete():
    """三个区域与三套到位判据都要能配；缺参数会让现场无法切换。"""
    cfg = load_config("config/default.yaml")
    tt = cfg["turntable"]
    assert tt["presence"] in ("fraction", "containment", "centroid")
    for key in ("regions", "min_fraction", "max_runner_up", "min_inside_ratio",
                "motion_on", "motion_off", "hold_s"):
        assert key in tt, f"turntable 配置缺 {key}"

    assert len(tt["regions"]) == 3, "必须是 1、2、3 号三个区域"
    assert [r["index"] for r in tt["regions"]] == [1, 2, 3]
    for region in tt["regions"]:
        assert len(region["center"]) == 2
        assert region["radius"] > 0
    assert tt["hold_s"] > 0
    assert tt["motion_off"] < tt["motion_on"], "两个帧差门限之间必须有回差"
    assert 0 < tt["min_fraction"] < 1


def test_old_turntable_keys_are_gone():
    """取料点那一套（毫米域、单点）已经不存在了，留着只会诱导改回去。"""
    cfg = load_config("config/default.yaml")
    for dead in ("stop_strategy", "pick_point_mm", "material_radius_mm",
                 "tol_mm", "pick_tol_mm", "containment_margin"):
        assert dead not in cfg["turntable"], f"turntable 里仍残留 {dead!r}"


def test_colour_table_covers_six_ids_and_wraps_red():
    """六个色号都要有；红色必须跨色相环的 0，否则偏洋红的物料认不出来。"""
    cfg = load_config("config/default.yaml")
    table = cfg["color"]["hsv_table"]
    assert set(table) == {1, 2, 3, 4, 5, 6}
    from src.algorithms.color_detect import iter_ranges
    reds = iter_ranges(table[1])
    assert len(reds) >= 2, "红色要给两段：色相环高端与低端"
    assert any(lo[0] >= 160 for lo, _hi in reds)
    assert any(hi[0] <= 12 for _lo, hi in reds)


def test_fsm_accepts_the_shipped_config():
    """配置必须能真的构造出一个可用的 FSM，而不只是键齐全。

    这里用最小假对象代替链路与感知：只要配置里的取值合法，构造与首次推进就不该抛错。
    """
    from src.core.fsm import MatchFSM

    cfg = load_config("config/default.yaml")

    class _Link:
        def send(self, frame):
            pass

        def poll(self):
            return None

        def tick(self, now):
            pass

    fsm = MatchFSM(cfg, _Link(), {})
    assert fsm.state == "SERVICE"
    assert set(fsm.counts) == {TASK_SCAN, TASK_TURNTABLE, TASK_ALIGN}


def test_debug_view_web_stream_keys_present():
    """网页调试流的配置项：port 缺省 null = 不开，host 缺省听所有网卡。"""
    cfg = load_config("config/default.yaml")["debug_view"]
    for key in ("port", "host", "jpeg_quality", "max_width"):
        assert key in cfg, f"debug_view 配置缺 {key}"
    assert cfg["port"] is None, "缺省必须不开网页调试流"
    assert 0 < cfg["jpeg_quality"] <= 100
    assert cfg["max_width"] > 0


def test_cfg_get_missing_raises():
    cfg = load_config("config/default.yaml")
    with pytest.raises(KeyError):
        cfg_get(cfg, "no.such.key")
