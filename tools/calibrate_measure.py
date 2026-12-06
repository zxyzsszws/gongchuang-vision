"""量尺标定：在画面上量一段已知长度，得出 scale 与 focal_px。

和 `tools/calibrate_camera.py` 的分工：
- `calibrate_camera.py` 由**成对实测坐标**拟合完整外参（含旋转与平移），要你事先
  量出标定点在电机坐标系里的位置；
- 本工具只解决「**一个像素是多长**」：在画面上量一段已知长度（主圆外圈、
  物料直径、直尺），点两下就算出 scale，再按当时的相机高度换出 focal_px。

为什么需要 focal_px：尺度与相机离地高度成正比（`mm/px = 高度 ÷ focal_px`），
升降一动，标定时那个固定的 `scale_mm_per_px` 就不再成立。协议里任务码 3 的请求
带相机高度，视觉用固定的 focal_px 现算尺度，才能跟上升降。

用法（对着相机量主圆外圈，外圈实测直径 120mm，当时相机离地 600mm）：

    python tools/calibrate_measure.py --camera 0 \
        --known-mm 120 --height 600 \
        --out config/camera_calib.yaml

对着已有图片量（现场没相机时可用录像截帧）：

    python tools/calibrate_measure.py --image frame.png --known-mm 120 --height 600 \
        --out config/camera_calib.yaml

非交互（CI 或已有像素坐标）：

    python tools/calibrate_measure.py --image frame.png --known-mm 120 --height 600 \
        --from-points 200,240,320,240 --out config/camera_calib.yaml

操作：窗口里依次点参考长度的**两个端点**，按任意键确认。
加 `--pick-point` 再点一下取料点位置（输出 `turntable.pick_point_mm` 建议值）；
加 `--sample-hsv N` 再点 N 下物料色块（输出 `color.hsv_table` 建议值）。

两点的连线方向不影响结果：这里只用**两点距离**，不需要旋转角。`rot_deg` 会保留
输出文件里已有的值（当前协议不参与计算），没有则填 180。

注意：`--height` 必须填**量这一段长度时**相机离地高度。填错会让 focal_px 整体
按比例错，届时任务码 3 在外圈量不到时给出的 d 就会按比例偏——而且不会报错。
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml  # noqa: E402


# ---------- 纯计算（可单测，不碰 I/O） ----------

def scale_from_span(px_span, known_mm):
    """`known_mm / 像素距离` 得到 mm/px。参数非法抛 ValueError。"""
    span = float(px_span)
    known = float(known_mm)
    if span <= 0.0:
        raise ValueError(f"两点像素距离必须为正，收到 {span}")
    if known <= 0.0:
        raise ValueError(f"已知实际长度必须为正，收到 {known}")
    return known / span


def focal_px_from(height_mm, scale_mm_per_px):
    """由「当时的相机高度」与「量到的尺度」反算焦距（像素）。

    `scale = 高度 / focal`，所以 `focal = 高度 / scale`。focal 只跟镜头与分辨率
    有关，标一次长期用；高度每次请求由电控上报。
    """
    h = float(height_mm)
    scale = float(scale_mm_per_px)
    if h <= 0.0:
        raise ValueError(f"相机高度必须为正，收到 {h}")
    if scale <= 0.0:
        raise ValueError(f"尺度必须为正，收到 {scale}")
    return h / scale


def span_px(p1, p2):
    """两点欧氏距离（像素）。"""
    dx = float(p2[0]) - float(p1[0])
    dy = float(p2[1]) - float(p1[1])
    return (dx * dx + dy * dy) ** 0.5


def offset_mm(point_px, center_px, scale_mm_per_px):
    """像素点相对画面中心的毫米偏移。

    轴向与 `algorithms/turntable.py` 的 `blobs_in_mm` 一致（不翻 y）：转盘那条路
    只用距离，方向由 `pick_point` 自己表达，所以符号约定不影响判定。
    """
    k = float(scale_mm_per_px)
    return ((float(point_px[0]) - float(center_px[0])) * k,
            (float(point_px[1]) - float(center_px[1])) * k)


def hsv_advice(h, s, v, h_margin=8, sv_lo_margin=40, sv_hi_margin=0):
    """由一个实测 HSV 给出 `hsv_table` 的上下限建议。

    物料是纯色块，阈值只需要盖住同一块区域的测量抖动，所以默认只在色相上下各放
    8、饱和与明度下限各放 40。上限顶到 255（明度上限不压到 80 以下，否则深色
    物料直接漏检；黑色物料本来就靠 `v_hi` 低来表达，那种情况请手动改）。
    """
    hi = int(h) + int(h_margin)
    lo = int(h) - int(h_margin)
    # OpenCV 的 H 是 0~180 的环形量：跨过 0 时不折回，直接夹到边界（单色物料
    # 现场很少正好压线，真压线时手动补第二段更清楚）。
    h_lo = max(0, lo)
    h_hi = min(180, hi)
    s_lo = max(0, int(s) - int(sv_lo_margin))
    v_lo = max(0, int(v) - int(sv_lo_margin))
    return ([h_lo, s_lo, v_lo], [h_hi, 255, 255])


# ---------- 输出 yaml ----------

def write_calib(path, scale_mm_per_px, focal_px=None, rot_deg=None,
                tx_mm=None, ty_mm=None):
    """写出外参 yaml；**保留文件里已有的其余字段**。

    只覆盖这次量到的量（scale、focal_px）与显式给出的项。原文件里的 `rot_deg` /
    `tx_mm` / `ty_mm` 若存在且没有显式给新值，就原样留下——它们可能是用
    `calibrate_camera.py` 多点拟合出来的，不该被一次量尺冲掉。
    """
    raw = {}
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

    old = raw.get("image_to_robot") or {}
    section = {
        "scale_mm_per_px": float(scale_mm_per_px),
        "rot_deg": float(rot_deg if rot_deg is not None
                         else old.get("rot_deg", 180.0)),
        "tx_mm": float(tx_mm if tx_mm is not None else old.get("tx_mm", 0.0)),
        "ty_mm": float(ty_mm if ty_mm is not None else old.get("ty_mm", 0.0)),
    }
    raw["image_to_robot"] = section
    if focal_px is not None:
        raw["focal_px"] = float(focal_px)

    with open(path, "w", encoding="utf-8") as f:
        f.write("# 相机外参：tools/calibrate_measure.py 量尺标定生成\n")
        f.write("#   scale_mm_per_px 用于任务 2（转盘颜色），是量这一段时的尺度；\n")
        f.write("#   focal_px 用于任务 3 的兜底尺度（mm/px = 相机高度 ÷ focal_px）。\n")
        yaml.safe_dump(raw, f, allow_unicode=True, sort_keys=False,
                       default_flow_style=False)
    return raw


# ---------- 取帧 ----------

def _source(args):
    """返回 (取帧函数, 说明)。取帧函数返回 BGR ndarray 或 None。"""
    import cv2

    if args.image:
        img = cv2.imread(args.image)
        if img is None:
            raise SystemExit(f"读不到图片：{args.image}")
        return (lambda: img), args.image

    if args.folder:
        files = sorted(os.listdir(args.folder))
        files = [f for f in files if f.lower().endswith((".png", ".jpg", ".jpeg"))]
        if not files:
            raise SystemExit(f"目录里没有图片：{args.folder}")
        path = os.path.join(args.folder, files[0])
        img = cv2.imread(path)
        if img is None:
            raise SystemExit(f"读不到图片：{path}")
        return (lambda: img), path

    cap = cv2.VideoCapture(int(args.camera))
    if not cap.isOpened():
        raise SystemExit(f"打不开相机 {args.camera}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    def grab():
        # 连取几帧：刚打开的相机前几帧常常是黑的（自动曝光还没稳定）
        frame = None
        for _ in range(5):
            ok, frame = cap.read()
            if not ok:
                return None
        return frame

    return grab, f"camera {args.camera}"


def _grab_stable(grab):
    for _ in range(3):
        frame = grab()
        if frame is not None:
            return frame
    return None


# ---------- 交互点选 ----------

def pick_points(img, n, title, hint):
    """在窗口里点 n 个点，返回像素坐标列表。按任意键确认，`q`/Esc 取消。"""
    import cv2

    pts = []
    window = title

    def redraw():
        canvas = img.copy()
        for i, (x, y) in enumerate(pts, 1):
            cv2.drawMarker(canvas, (int(x), int(y)), (0, 0, 255),
                           cv2.MARKER_CROSS, 18, 2)
            cv2.putText(canvas, str(i), (int(x) + 8, int(y) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        if len(pts) == 2:
            cv2.line(canvas, (int(pts[0][0]), int(pts[0][1])),
                     (int(pts[1][0]), int(pts[1][1])), (0, 200, 0), 2)
        cv2.putText(canvas, hint, (10, 26), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 255), 2)
        cv2.imshow(window, canvas)

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < n:
            pts.append((float(x), float(y)))
            redraw()

    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window, on_mouse)
    redraw()
    try:
        while True:
            key = cv2.waitKey(20) & 0xFF
            if key in (27, ord("q")):
                raise SystemExit("已取消")
            if len(pts) >= n and key != 255:
                break
    finally:
        cv2.destroyWindow(window)
    return pts


def _to_points(text):
    parts = [p for p in text.replace(";", ",").split(",") if p.strip()]
    if len(parts) % 2 != 0:
        raise SystemExit(f"--from-points 需要偶数个数字，收到 {text!r}")
    nums = [float(p) for p in parts]
    return [(nums[i], nums[i + 1]) for i in range(0, len(nums), 2)]


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="量尺标定：在画面上量已知长度，得出 scale 与 focal_px")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--camera", help="相机索引（如 0）")
    src.add_argument("--image", help="单张图片")
    src.add_argument("--folder", help="图片目录（取第一张）")
    ap.add_argument("--known-mm", type=float, required=True,
                    help="参考物的实际长度（mm），例如主圆外圈直径 120")
    ap.add_argument("--height", type=float,
                    help="量这段长度时相机离地高度（mm）。给了才写 focal_px")
    ap.add_argument("--out", required=True, help="输出 yaml 路径")
    ap.add_argument("--from-points",
                    help="非交互：x1,y1,x2,y2（参考长度的两个端点像素坐标）")
    ap.add_argument("--pick-point", action="store_true",
                    help="量完后另点一下取料点，输出 turntable.pick_point_mm 建议值")
    ap.add_argument("--sample-hsv", type=int, default=0, metavar="N",
                    help="量完后再点 N 下物料色块，输出 color.hsv_table 建议值")
    ap.add_argument("--rot-deg", type=float, default=None,
                    help="写进 yaml 的 rot_deg；省略则保留文件原值或 180")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height-px", dest="height_px", type=int, default=480,
                    help="相机分辨率高（仅 --camera 模式）")
    args = ap.parse_args(argv)

    if not (args.camera is not None or args.image or args.folder):
        raise SystemExit("需要 --camera / --image / --folder 之一")

    grab, label = _source(args)
    img = _grab_stable(grab)
    if img is None:
        raise SystemExit("取不到画面")

    h_px, w_px = img.shape[0], img.shape[1]
    center = (w_px / 2.0, h_px / 2.0)
    print(f"画面 {w_px}x{h_px}（{label}），画面中心 {center}")

    if args.from_points:
        pts = _to_points(args.from_points)
        if len(pts) < 2:
            raise SystemExit("--from-points 至少要两个点")
        p1, p2 = pts[0], pts[1]
    else:
        p1, p2 = pick_points(
            img, 2, "calibrate-measure",
            f"click 2 ends of the {args.known_mm:g}mm reference, then any key")

    span = span_px(p1, p2)
    try:
        scale = scale_from_span(span, args.known_mm)
    except ValueError as e:
        raise SystemExit(str(e))

    print(f"像素距离 {span:.2f}px 对应 {args.known_mm:g}mm")
    print(f"scale_mm_per_px = {scale:.6g}")

    focal = None
    if args.height:
        try:
            focal = focal_px_from(args.height, scale)
        except ValueError as e:
            raise SystemExit(str(e))
        print(f"focal_px = {args.height:g} / {scale:.6g} = {focal:.6g}")
        print("  以后换高度 h 时，尺度按 h / focal_px 自动变化，不必重标")
    else:
        print("未给 --height：只写 scale，不写 focal_px。")
        print("  这样任务码 3 在外圈量不到时就没有后备尺度，会回 ST_NOT_READY。")

    raw = write_calib(args.out, scale, focal, rot_deg=args.rot_deg)
    print(f"已写入 {args.out}：image_to_robot.scale_mm_per_px = "
          f"{raw['image_to_robot']['scale_mm_per_px']:.6g}")
    if "homography" in raw:
        print("  注意：文件里同时有 homography，load_camera_calib 会优先用它，"
              "本次写的 scale 不会生效。", file=sys.stderr)

    if args.pick_point:
        if args.from_points:
            print("--pick-point 需要交互窗口，已跳过")
        else:
            (pt,) = pick_points(img, 1, "calibrate-pick",
                                "click the pick point, then any key")
            mx, my = offset_mm(pt, center, scale)
            print(f"取料点像素 {pt} → 相对画面中心 ({mx:.1f}, {my:.1f}) mm")
            print(f"  填进 turntable.pick_point_mm: [{mx:.1f}, {my:.1f}]")

    if args.sample_hsv:
        if args.from_points:
            print("--sample-hsv 需要交互窗口，已跳过")
        else:
            import cv2
            pts = pick_points(img, args.sample_hsv, "calibrate-hsv",
                              f"click {args.sample_hsv} material patch(es), "
                              "then any key")
            print("color.hsv_table 建议值（逐点核对后再填配置）：")
            for i, (x, y) in enumerate(pts, 1):
                hsv = cv2.cvtColor(img[int(y):int(y) + 1, int(x):int(x) + 1],
                                   cv2.COLOR_BGR2HSV)[0, 0]
                lo, hi = hsv_advice(*[int(v) for v in hsv])
                print(f"  point {i} @ ({x:.0f},{y:.0f}) HSV={tuple(int(v) for v in hsv)}"
                      f" → [{lo}, {hi}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
