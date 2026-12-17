"""量尺标定：在画面上量一段已知长度，算出任务 3 的 focal_px。

在画面上点一段已知长度的两个端点（主圆外圈、物料直径、直尺都行），按当时
实际量得的像素距离与相机离地高度换出焦距：

    focal_px = 高度(mm) ÷ 尺度(mm/px)

尺度与相机离地高度成正比（``mm/px = 高度 ÷ focal_px``），升降一动，固定
尺度就不再成立；``focal_px`` 只跟镜头与分辨率有关，标定一次长期有效。
协议里任务码 3 的请求带相机高度，视觉用 ``config/default.yaml`` 里的
``circle.focal_px`` 现算尺度，才能跟上升降。

用法（对着相机量主圆外圈，外圈实测直径 120mm，当时相机离地 600mm）：

    python tools/calibrate_measure.py --camera 0 \\
        --known-mm 120 --height 600

对着已有图片量（现场没相机时可用录像截帧）：

    python tools/calibrate_measure.py --image frame.png --known-mm 120 --height 600

非交互（CI 或已有像素坐标）：

    python tools/calibrate_measure.py --image frame.png --known-mm 120 --height 600 \\
        --from-points 200,240,320,240

操作：窗口里依次点参考长度的**两个端点**，按任意键确认。
加 `--sample-hsv N` 再点 N 下物料色块（输出 `color.hsv_table` 建议值）。

工具会打印算出的 ``focal_px``，请把它填进 ``config/default.yaml`` 的
``circle.focal_px``。任务 2 的三个区域不用这个工具量：它们是画面上的固定圆，
直接在标注图上读像素坐标与半径，填进 ``turntable.regions``。

注意：`--height` 必须填**量这一段长度时**相机离地高度。填错会让 focal_px 整体
按比例错，届时任务码 3 的尺度校验和半径过滤都会受影响。
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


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
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height_px)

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
        description="量尺标定：在画面上量已知长度，算出任务 3 的 focal_px")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--camera", help="相机索引（如 0）")
    src.add_argument("--image", help="单张图片")
    src.add_argument("--folder", help="图片目录（取第一张）")
    ap.add_argument("--known-mm", type=float, required=True,
                    help="参考物的实际长度（mm），例如主圆外圈直径 120")
    ap.add_argument("--height", type=float, required=True,
                    help="量这段长度时相机离地高度（mm）")
    ap.add_argument("--from-points",
                    help="非交互：x1,y1,x2,y2（参考长度的两个端点像素坐标）")
    ap.add_argument("--sample-hsv", type=int, default=0, metavar="N",
                    help="量完后再点 N 下物料色块，输出 color.hsv_table 建议值")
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
    print(f"尺度 scale_mm_per_px = {scale:.6g}")

    try:
        focal = focal_px_from(args.height, scale)
    except ValueError as e:
        raise SystemExit(str(e))
    print(f"focal_px = {args.height:g} / {scale:.6g} = {focal:.6g}")
    print(f"请把 focal_px: {focal:.6g} 填进 config/default.yaml 的 circle 段。")
    print("  以后换高度 h 时，尺度按 h / focal_px 自动变化，不必重标")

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
