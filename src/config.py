"""Typed runtime configuration loaded from YAML."""
from dataclasses import dataclass

import yaml

DEFAULT_CONFIG_PATH = "config/default.yaml"
_TOP_KEYS = {"camera", "serial", "timing", "target", "circle", "turntable",
             "color", "log_dir", "web"}


@dataclass(frozen=True)
class CameraConfig:
    main_index: object
    qr_index: object
    qr_model_dir: str
    width: int
    height: int
    fps: float = 30.0


@dataclass(frozen=True)
class SerialConfig:
    port: str
    baudrate: int


@dataclass(frozen=True)
class TimingConfig:
    frame_interval_ms: float
    scan_timeout_s: float
    turntable_timeout_s: float
    max_bad_requests: int
    result_repeat_count: int = 1

    @property
    def frame_interval_s(self):
        return float(self.frame_interval_ms) / 1000.0


@dataclass(frozen=True)
class CircleConfig:
    r_mm: float
    spacing_mm: float
    radius_tol: float
    spacing_tol: float
    collinear_tol_px: float
    scale_tol: float
    focal_px: float | None = 380.0
    diff_x: float = 0.0
    diff_y: float = 0.0
    diff_z: float = 0.0

    @property
    def diff(self):
        return (self.diff_x, self.diff_y, self.diff_z)


@dataclass(frozen=True)
class TurntableConfig:
    regions: tuple
    presence: str
    min_fraction: float
    max_runner_up: float
    min_inside_ratio: float
    motion_on: float
    motion_off: float
    hold_s: float
    move_hold_s: float
    motion_roi: object = None

    def as_judge_dict(self):
        return {
            "presence": self.presence,
            "min_fraction": self.min_fraction,
            "max_runner_up": self.max_runner_up,
            "min_inside_ratio": self.min_inside_ratio,
            "motion_on": self.motion_on,
            "motion_off": self.motion_off,
            "hold_s": self.hold_s,
            "move_hold_s": self.move_hold_s,
        }


@dataclass(frozen=True)
class ColorConfig:
    hsv_table: dict


@dataclass(frozen=True)
class WebConfig:
    port: int
    host: str = "0.0.0.0"
    interval_ms: int = 100
    jpeg_quality: int = 80
    max_width: int = 1280
    motion_y_max: float | None = 30.0


@dataclass(frozen=True)
class Config:
    camera: CameraConfig
    serial: SerialConfig
    timing: TimingConfig
    target: dict
    circle: CircleConfig
    turntable: TurntableConfig
    color: ColorConfig
    web: WebConfig
    log_dir: str = "logs"

    @classmethod
    def load(cls, path=DEFAULT_CONFIG_PATH):
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        if not isinstance(raw, dict):
            raise ValueError("config root must be a mapping")
        unknown = set(raw) - _TOP_KEYS
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        cam = raw.get("camera") or {}
        ser = raw.get("serial") or {}
        tim = raw.get("timing") or {}
        cir = raw.get("circle") or {}
        tur = raw.get("turntable") or {}
        col = raw.get("color") or {}
        web = raw.get("web") or {}
        focal_raw = cir.get("focal_px", 380.0)
        focal_px = None if focal_raw is None else float(focal_raw)
        motion_y_raw = web.get("motion_y_max", 30.0)
        motion_y_max = None if motion_y_raw is None else float(motion_y_raw)
        return cls(
            camera=CameraConfig(
                main_index=cam.get("main_index", 0),
                qr_index=cam.get("qr_index", cam.get("main_index", 0)),
                qr_model_dir=cam.get("qr_model_dir", ""),
                width=int(cam.get("width", 1600)),
                height=int(cam.get("height", 1300)),
                fps=float(cam.get("fps", 30.0)),
            ),
            serial=SerialConfig(
                port=str(ser.get("port", "")),
                baudrate=int(ser.get("baudrate", 115200)),
            ),
            timing=TimingConfig(
                frame_interval_ms=float(tim.get("frame_interval_ms", 20)),
                scan_timeout_s=float(tim.get("scan_timeout_s", 3)),
                turntable_timeout_s=float(tim.get("turntable_timeout_s", 12)),
                max_bad_requests=int(tim.get("max_bad_requests", 5)),
                result_repeat_count=max(1, int(tim.get("result_repeat_count", 1))),
            ),
            target=dict(raw.get("target") or {}),
            circle=CircleConfig(
                r_mm=float(cir.get("r_mm", 47.5)),
                spacing_mm=float(cir.get("spacing_mm", 150.0)),
                radius_tol=float(cir.get("radius_tol", 0.15)),
                spacing_tol=float(cir.get("spacing_tol", 0.10)),
                collinear_tol_px=float(cir.get("collinear_tol_px", 6.0)),
                scale_tol=float(cir.get("scale_tol", 0.15)),
                focal_px=focal_px,
                diff_x=float(cir.get("diff_x", 0.0)),
                diff_y=float(cir.get("diff_y", 0.0)),
                diff_z=float(cir.get("diff_z", 0.0)),
            ),
            turntable=TurntableConfig(
                regions=tuple(tur.get("regions") or ()),
                presence=str(tur.get("presence", "fraction")),
                min_fraction=float(tur.get("min_fraction", 0.25)),
                max_runner_up=float(tur.get("max_runner_up", 0.10)),
                min_inside_ratio=float(tur.get("min_inside_ratio", 0.95)),
                motion_on=float(tur.get("motion_on", 2.0)),
                motion_off=float(tur.get("motion_off", 1.0)),
                hold_s=float(tur.get("hold_s", 0.1)),
                move_hold_s=float(tur.get("move_hold_s", 0.1)),
                motion_roi=tur.get("motion_roi"),
            ),
            color=ColorConfig(
                hsv_table=dict(col.get("hsv_table") or {}),
            ),
            web=WebConfig(
                port=int(web.get("port", 8765)),
                host=str(web.get("host", "0.0.0.0")),
                interval_ms=int(web.get("interval_ms", 100)),
                jpeg_quality=int(web.get("jpeg_quality", 80)),
                max_width=int(web.get("max_width", 1280)),
                motion_y_max=motion_y_max,
            ),
            log_dir=str(raw.get("log_dir", "logs")),
        )

    def as_dict(self):
        from dataclasses import asdict

        data = {
            "camera": asdict(self.camera),
            "serial": asdict(self.serial),
            "timing": asdict(self.timing),
            "target": self.target,
            "circle": asdict(self.circle),
            "turntable": {**asdict(self.turntable),
                          "regions": list(self.turntable.regions)},
            "color": {
                "hsv_table": {str(k): v for k, v in self.color.hsv_table.items()},
            },
            "log_dir": self.log_dir,
            "web": asdict(self.web),
        }
        return data
