# 工创赛 · 智能搬运视觉系统（gongchuang-vision）

2026 年工程创新大赛「智能搬运」赛项的视觉侧软件。分工是**视觉只测量、电控全规划**：视觉平时不主动上报，只在收到请求时读一帧、算一次、回一次结果。

- 协议文档（电控冻结）：[`docs/protocol.md`](docs/protocol.md)
- 网页调试流格式：[`docs/debug-stream.md`](docs/debug-stream.md)
- Jetson 部署：[`docs/deploy-jetson.md`](docs/deploy-jetson.md)

## 环境与运行

Windows + Python 3.12（仓库带 `.venv`）：

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

依赖：`opencv-contrib-python`（必须 contrib，扫码用 WeChatQRCode）、`numpy`、`pyyaml`、`pyserial`、`pytest`。

运行（无命令行参数，无 mock / 回放兜底）：

```bash
python -m src.main
```

启动读取 `config/default.yaml`，终端打印关键摘要，完整配置与细节写入 `logs/run_*.jsonl`。**相机和串口都是必需的**：打开/读取/写入失败立即打印错误并以非零状态退出；`Ctrl-C` 正常退出，进入 `SAFESTOP` 退出码为 1。

装配链路：`CameraFactory`（主摄 + 扫码相机，索引相同则复用）→ `VisionPerceive` → `MatchFSM` ← `SerialLink`。实时相机由后台捕获线程持续读取并保存最新帧，请求到达时直接取最新帧；本地视频文件仍按请求同步逐帧读取。本仓库当前不含 `tests/`，不要假定有现成测试套件。

## 三个任务

| 任务码 | 请求 | 视觉做什么 | 结果 |
|---|---|---|---|
| 1 | 扫码 | 只读扫码相机并解码二维码，生成任务计划 | 3 字节头 + 16 字节计划 |
| 2 | 转盘 `i, j` | 只看三个固定区域的颜色与 motion，等转盘“刚刚停稳” | 3 字节头 + 区域号 1 字节 |
| 3 | 位姿 `l, h` | 只做同心圆靶检测，解算三圆共线的 `x/y/yaw` | 3 字节头 + `x/y/yaw` 各 2 字节 |

注意：任务 2 不跑同心圆靶检测，任务 3 不跑三区域颜色/motion，任务 1 不碰主摄算法；每个请求只执行自己需要的计算。

### 通信要点（细节见协议文档）

- 两条命令：`0x0010` 电控→视觉请求，`0x0011` 视觉→电控结果；结果长度按任务固定，失败时缺的内容填 0。
- 状态码：`0 ST_OK`、`1 ST_NOT_READY`（没测到，可重发）、`2 ST_UNSOLVABLE`（测到了但无解）、`3 ST_BAD_REQUEST`（不匹配，需人查）。
- 没有心跳、主动上报或 done；电控重发原请求时，视觉对同一 `(seq, 任务码, 载荷)` 原样重发上次结果，且不重置处理计时。
- 新请求会丢弃尚未完成的旧作业：一次只处理一条请求。

### 任务 2：转盘“刚刚停稳”时目标色所在区域

任务 1 成功后，视觉暂存 `targets = [[第1组3位], [第2组3位]]`（二维码第 1、3 组），任务 2 按 `i-1, j-1` 取目标色；没有 `targets` 时回 `ST_NOT_READY`。

三个区域是画面上的固定圆（`turntable.regions`），整条路在像素域，不需要相机外参。判定维护 `still` / `move` 两个状态（新请求从 `still` 开始）：

- `still → move`：`motion >= motion_on` 连续维持 `move_hold_s` 秒。
- `move → still`：`motion < motion_off` 连续维持 `hold_s` 秒，且三区颜色不变。
- 回差带 `[motion_off, motion_on)` 保持当前状态。

`motion` 是有物料区域主色块色号掩膜的帧间变化百分比（0~100）：每区圆内按当前主导色置色号（1~6）、其余为 0（只把满足到位判据 `presence`/`min_fraction`/`max_runner_up`/`min_inside_ratio` 的主色写入掩膜），缩小后计算与上一帧不同像素数，分母为「当前或上一帧存在物料的区域面积之和」（等半径即区域个数 × 单个区域面积，单个区域面积按 `π·(radius·scale_x)·(radius·scale_y)` 计算）。三区都认不出主色时保留上一帧值；重新识别且色号变化时按整区变化计（100）。`turntable.motion_roi` 可限定只比较转盘矩形。网页上的 motion 折线图与判定同源。

停稳后只检查目标色所在区域，到位判据由 `turntable.presence` 选择：`fraction`（缺省，主导色占比与第二名门限）、`containment`（最大连通块落在圆内）、`centroid`（质心落在圆内）。目标色恰好在一个区域通过则回区域号；找不到或出现在多个区域回 `ST_NOT_READY`，区域号填 0；超时同样回 `ST_NOT_READY`。当前区域半径 85px、物料半径约 90px，`containment` 通常判不过，留作放大区域后切换。

### 任务 3：三圆位姿

相机正对地面，三圆所在平面与成像面平行，用 `circle.focal_px` 即可做相似变换，不需要 PnP。坐标约定：X 画面水平向左、Y 画面垂直向下、Z 垂直地面朝上（朝相机）。

解算步骤：

1. 用相机高度 `H = h + diff_z` 预测半径 `rpx = focal_px * r_mm / H`，按 `radius_tol` 过滤圆；
2. `H > 0` 时用 `H / focal_px` 做实测尺度一致性校验；`H <= 0`（例如电控发 `pose 0 0` 且 `diff_z=0`）仍会读相机检测圆靶，用 `target.search_radius` 过滤候选并按实测半径解算，跳过高度预测半径和尺度一致性校验；
3. 找共线且相邻间距符合 `spacing_mm` 的三个圆；找不到回 `ST_UNSOLVABLE`；
4. 用实测半径算尺度和 yaw；
5. 三圆共线有 180° 歧义，取 `|yaw|` 较小的候选；
6. 换算到 body 原点输出 `x/y/yaw`，最后按 `diff_x/diff_y/diff_z` 和臂长 `l` 修正。

失败时 x、y、yaw 填 0；需要高度预测半径但 `focal_px` 缺失/非正时回 `ST_NOT_READY`；`h=0` 不再直接拒绝，只有圆靶检测/解算条件不成立时才回 `ST_NOT_READY`/`ST_UNSOLVABLE`。

## 网页调试（唯一看画面方式）

`web.port`（缺省 `8765`）开启只读调试流，启动后打印 `ws://<ip>:<port>/ws`。浏览器打开 `frontend/index.html`（零构建，托管见 `frontend/README.md`）连接。本地不弹任何 OpenCV 窗口。

- 只在收到请求并解算帧时推送 `frame`（含画面 JPEG + JSON）；没有请求不读相机、不推画面。
- 任务 1 推扫码帧（`source="qr"`），任务 2/3 推主摄帧（`source="main"`），任务判定与调试共用同一次解算结果。网页状态栏区分解算帧推送速率 `fps` 与对应相机后台采集线程的实测帧率 `capture_fps`（文件源为 `null`）。
- 画面标记由网页按坐标绘制：任务 1 看二维码框，任务 2 看三区域颜色/占比与 motion 折线图（当前帧参与 motion 计算的区域每区只保留最大连通块，轮廓经平滑后画出并标 `MOTION`），任务 3 看同心圆靶、检测 ROI 橙色虚线框与位姿。任务 2 帧无圆靶，任务 3 帧无三区域读数与 motion。
- 编码和发送在后台线程；慢浏览器会丢旧帧并被断开，不阻塞主循环。字段与字节布局全部见 `docs/debug-stream.md`，`frontend/` 只依赖该文档。
- 可配置 `web.port`（`0` 关闭）、`host`、`interval_ms`、`jpeg_quality`、`max_width`，以及 motion 折线图 y 轴上限 `web.motion_y_max`（正数固定该上限；`null` 或非正数时自动缩放）。
- 每完成一个任务（成功或失败/超时）都会把同一份结果帧连续发送 `timing.result_repeat_count` 次（正整数，缺省 1；每次帧 `seq` 递增，`echo_seq` 与正文相同）；电控重发同一请求时同样重发这么多次。

## 配置与现场标定

主要配置段（完整键与注释见 `config/default.yaml`）：

| 键 | 用途 |
|---|---|
| `camera` | 主摄/扫码相机索引、二维码模型目录、采集宽高与 `fps`（OpenCV 采集帧率） |
| `serial` | 串口端口与波特率 |
| `timing` | 轮询间隔、扫码/转盘超时、连续非法请求上限、结果重复发送次数 `result_repeat_count` |
| `target` | 同心圆靶检测参数（`search_radius`、`min_rings`、`roi` 取框支持 `[x,y,w,h]` 像素或 `{rect,relative,min_px}`、阈值、短弧、投票、精修等） |
| `circle` | 三圆位姿：半径、间距、`focal_px`、容差、`diff_x/y/z` |
| `turntable` | 三区域坐标、`presence` 判据、`motion_on/off`、`hold_s`、`move_hold_s`、`motion_roi` |
| `color` | `hsv_table`：1 红 2 黄 3 蓝 4 绿 5 黑 6 浅蓝，支持多段区间 |
| `log_dir` / `web` | 日志目录 / 网页调试流配置 |

赛前必须现场核对：

1. 量三圆 `circle.r_mm`、`spacing_mm` 与偏移 `diff_*`；换高度/镜头后重量 `turntable.regions`。
2. 逐色标定 `color.hsv_table`（红色色相跨 0 需两段；当前黑色按经验填写）。
3. 转盘转起来再用网页 motion 折线图标定 `motion_on/motion_off`、`move_hold_s`、`hold_s`；机械臂入镜时设置 `motion_roi`。
4. 实测一整圈加一次停留时间，确认 `timing.turntable_timeout_s`（缺省 12s）。
5. 用 `tools/calibrate_measure.py --camera 0 --known-mm 120 --height 600` 量尺标定 `circle.focal_px`（`--sample-hsv 6` 可给 HSV 建议；无相机用 `--image`）。
6. 设好扫码相机索引与 WeChatQRCode 模型目录 `camera.qr_model_dir`。

## 日志、工具与结构

运行时日志在 `logs/run_*.jsonl`，终端只显示关键中文摘要；任务失败或超时时会带上原因和排查数据（扫码检出情况、三区读数和 motion/门限、任务3 检出圆半径与期望范围等），完整逐帧细节仍在 JSONL 里。复盘：

```bash
python tools/replay_log.py logs/run_xxx.jsonl
```

逐帧排查任务 3 检测/解算：

```bash
python tools/debug_pose_video.py "meta/circle location4.mp4"
python tools/debug_pose_video.py video.mp4 --start 200 --step 5 --no-window --out debug_frames
```

窗口中 `Space` 暂停、`A/D` 步进、`S` 保存当前分步面板、`Q` 退出；参数读取 `config/default.yaml`。

日志包含请求/响应原始帧、状态迁移、扫码/计划、逐帧转盘读数与 motion、位姿实测值与配置门限等；关键事件名可在 `src/core/workers.py` 与 `src/logsetup.py` 查看。

```
config/            # default.yaml
src/algorithms/    # 纯函数：qr_parse/qr_decode/color_detect/ring_detect/turntable/circle_pose
src/devices/       # camera、vision、preview、webstream + webwire/websocket/webclient、link
src/core/          # crc、protocol、taskplan、workers、telemetry、labels、fsm
src/config.py      # 类型化配置
src/main.py        # 唯一入口：硬件装配、调试流、主循环、退出码
frontend/          # 零构建网页调试界面，只依赖 docs/debug-stream.md
tools/             # calibrate_measure.py、mock_controller.py、replay_log.py、debug_pose_video.py
docs/              # protocol.md、debug-stream.md、deploy-jetson.md
```

算法层保持纯函数化；相机与串口是必需硬件路径，失败即退出，不提供模拟兜底。旧的单圆对准、场地图等代码已删除。

## 已知限制

- `circle.focal_px` 必须现场标定；缺失或非法时任务 3 一律回 `ST_NOT_READY`（不会静默用固定尺度），任务 2 不受影响。
- 任务 2 的 motion 门限按 5 帧/秒录像量，真机必须重标；停稳时 HSV 边缘仍有小幅抖动，`motion_off` 太低可能推迟或漏判停止。
- 颜色表按现有素材标定，换光照/相机要重调；黑色物料没有实测素材。
- 任务 3 的半径/间距过滤与 yaw 尚未在真实靶纸上复测；`focal_px` 偏差会直接造成位置比例误差。
- 未在 Jetson、真实相机 + 串口上做联调；网页调试流只在 Windows 本机做过冒烟。
- 实时相机后台线程只保留最新一帧，轮询比相机帧率快时会重复拿到同一帧（按未变化处理）；慢帧会让实际取帧间隔大于 `frame_interval_ms`。
- 一次只处理一条请求，任务 2 与任务 3 不能同时进行。
