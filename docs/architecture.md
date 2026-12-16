# 系统架构图

视觉单元只做测量，电控负责全部执行。下面每一张图都对应仓库里真实存在的对象与方法，节点名即代码里的类名或函数名。

## 1. 分层总览

先看大块：外部只有一个对话方（机器人主控），内部四层自下而上依赖，配置与日志横切。

```mermaid
flowchart TB
    MCU["机器人主控（电控）<br/>自己规划行驶 / 底盘 / 升降 / 取放"]

    subgraph L1["入口层 src/main.py"]
        MAIN["main()<br/>argparse → load_config → setup_logging"]
        RUN["run(cfg, mode)<br/>sim 用虚拟时钟 dt=0.02<br/>live/replay 用墙钟"]
    end

    subgraph L2["调度层 src/core/"]
        FSM["MatchFSM<br/>SERVICE ⇄ SAFESTOP"]
        PROTO["protocol<br/>Frame / encode / decode_frame<br/>StreamDecoder / REQ_LEN / RES_LEN"]
        PLAN["taskplan<br/>build_task_plan / pair_staging_rings"]
    end

    subgraph L3["算法层 src/algorithms/（纯函数，不碰 I/O）"]
        CPOSE["circle_pose<br/>predict_radius_px / filter_by_radius<br/>solve_circle_pose"]
        TTALG["turntable<br/>make_judge / TurntableJudge<br/>FractionPresence / ContainmentPresence<br/>CentroidPresence"]
        RINGD["ring_detect（链式单路径）<br/>AlgorithmStep / Pipeline / Context<br/>build_pipeline / detect_targets / pick_main"]
        OTHERS["color_detect / qr_decode / qr_parse<br/>geometry / types"]
    end

    subgraph L4["设备层 src/devices/"]
        VIS["VisionPerceive<br/>qr() / turntable() / targets()<br/>mm_per_px / focal_px / preview()"]
        SIM["SimScene<br/>qr() / turntable() / targets()<br/>advance(dt) / frame()"]
        DBG["debugview<br/>DebugView / draw / hud_lines<br/>apply_params（默认关闭）"]
        WEB["webstream<br/>WebStream / push / build_frame<br/>--port，只读网页调试流（默认关闭）"]
        FE["frontend/（仓库外可独立使用）<br/>index.html / stream.js / overlay.js<br/>只依赖 docs/debug-stream-v1.md"]
        LINK["MockMcu<br/>request_scan / turntable / align<br/>tick / poll / send"]
        SELF["selfdrive.SelfDriveLink<br/>--debug-task 时顶替电控<br/>不打开串口"]
        SER["SerialLink<br/>pyserial + StreamDecoder"]
        CAM["camera<br/>USBCamera / VideoFile<br/>ImageFolder / MultiCamera"]
    end

    subgraph L5["横切：配置与日志"]
        CFG["config/default.yaml"]
        CALIB["config/camera_calib*.yaml"]
        LOG["logsetup<br/>setup_logging / JsonlFormatter"]
    end

    MCU <-->|"0x0010 请求 / 0x0011 结果，串口 115200"| LINK
    MCU <-->|"真实串口"| SER

    MAIN --> RUN
    RUN -->|"构造"| FSM
    RUN -->|"sim"| SIM
    RUN -->|"sim"| LINK
    RUN -->|"--debug-task"| SELF
    RUN -->|"live/replay"| SER
    RUN -->|"live/replay"| VIS
    RUN --> LOG

    FSM --> PROTO
    FSM --> PLAN
    FSM -->|"perceive[key]"| VIS
    FSM -->|"perceive[key]"| SIM
    FSM --> CPOSE
    FSM --> TTALG

    RUN -->|"debug_view.enabled 或 --debug"| DBG
    RUN -->|"--port 或 debug_view.port"| WEB
    DBG -->|"preview() 复用检出缓存"| VIS
    DBG -->|"preview() 无抖动观测"| SIM
    DBG -->|"原地改 target / color"| CFG
    DBG -->|"每帧同一份 PreviewData → push()"| WEB
    WEB -->|"ws://host:port/ws（JSON + JPEG）"| FE

    VIS --> RINGD
    VIS --> OTHERS
    VIS --> CAM
    SIM --> TTALG
    SIM --> OTHERS
    PROTO --> OTHERS

    CFG --> MAIN
    CFG --> FSM
    CFG --> VIS
    CALIB --> VIS
```

## 2. 调度层内部：MatchFSM 的方法与调用链

这是整个程序的中枢。每条请求都要经过「校验 → 去重 → 起作业 → 作答」四步。

```mermaid
flowchart TB
    STEP["step(now)"]
    DRAIN["_drain(now)"]
    ONREQ["_on_request(f, now)"]
    BAD["_bad(f, why, now)"]
    JOBSTART["_job_started(msg, now)"]
    ADVJOB["_advance_job(now)"]
    SEND["_send_result(...)"]
    RESEND["_resend_last(now)"]
    PERC["_perceive(key)<br/>dict 与对象两种容器都支持"]
    FRAMESIZE["_frame_size()"]

    SCAN["_start_scan / _poll_scan"]
    TT["_start_turntable / _poll_turntable"]
    POSE["_do_pose(msg, now)<br/>读 l、h 与 circle 段"]
    RPOSE["_reply_pose(pose, echo, now)"]
    SETTLEF["_make_judge()<br/>区域、到位判据、帧差门限都从配置读"]

    STEP --> DRAIN
    STEP --> ADVJOB
    DRAIN -->|"cmd_id == CMD_REQUEST"| ONREQ
    DRAIN -->|"其余命令码"| DROP["静默丢弃，不计数"]

    ONREQ -->|"空请求 / 未知任务码 / 长度不符"| BAD
    ONREQ -->|"同 seq 同载荷，已答完"| RESEND
    ONREQ -->|"同 seq 同载荷，处理中"| DUP["记 DUPLICATE_WHILE_BUSY<br/>不重置计时"]
    ONREQ -->|"新请求"| JOBSTART

    BAD -->|"连续 max_bad_requests"| SAFE["进入 SAFESTOP"]
    BAD -->|"否则"| SEND

    JOBSTART -->|"任务码 3"| POSE
    JOBSTART -->|"任务码 1"| SCAN
    JOBSTART -->|"任务码 2"| TT
    ADVJOB -->|"任务码 1"| SCAN
    ADVJOB -->|"任务码 2"| TT

    SCAN --> PERC
    TT --> PERC
    TT --> SETTLEF
    POSE --> PERC
    POSE --> FRAMESIZE
    POSE --> RPOSE
    RPOSE --> SEND
    RESEND --> SEND
```

## 3. 一次往返的时序（以任务码 3 为例）

```mermaid
flowchart LR
    A["电控<br/>request_align(l, h)"]
    B["MockMcu._request<br/>打包 Frame(seq, 0x0010)"]
    C["MatchFSM.step<br/>_drain → link.poll"]
    D["_on_request<br/>校验 REQ_LEN[TASK_ALIGN] = 5"]
    E["_do_pose<br/>struct.unpack('&lt;HH')"]
    F["_perceive('targets')<br/>→ VisionPerceive.targets / SimScene.targets"]
    G["solve_circle_pose<br/>半径过滤 → 挑三圆 → 尺度与 yaw"]
    H["_project<br/>body 口径 → circle 口径"]
    I["cam − D<br/>D = (diff_x, diff_y − l, H)"]
    J["_reply_pose<br/>struct.pack('&lt;hhh')"]
    K["_send_result<br/>补齐到 RES_LEN = 9"]
    L["encode<br/>CRC8 帧头 + CRC16 整包"]
    M["电控收到 0x0011<br/>按 echo_seq 去重"]

    A --> B --> C --> D --> E --> F --> G --> H --> I --> J --> K --> L --> M
    M -->|"等不到就重发同一 seq"| C
```

## 4. 任务码 3 的位姿解算：哪一步会拦住你

四个坐标系朝向相同（X = 画面左、Y = 画面下、Z = 朝上），相机正对地面，所以成像是一次相似变换，不需要 PnP。真正容易出错的是下面这几道关。

```mermaid
flowchart TB
    subgraph T3["任务码 3：三圆位姿"]
        S0{"有帧、有 focal_px、<br/>H = h + diff_z > 0?"}
        S1["predict_radius_px<br/>rpx = f · r / H"]
        S2["filter_by_radius<br/>保留 [(1−thr)·rpx, (1+thr)·rpx]"]
        S3{"合格的圆 ≥ 3 个?"}
        S4["实测尺度 k = r / 平均实测半径<br/>校验 |k ÷ (H/f) − 1| ≤ scale_tol"]
        S5{"尺度自洽?"}
        S6["_select_triple<br/>共线 + 相邻间距 = spacing_mm"]
        S7{"找到一组?"}
        S8["yaw = atan2(dv, −du)<br/>两个候选里取 |yaw| 小的"]
        S9["_project 把相机与 D 转进 circle 口径<br/>body = cam − D"]
        S0 -->|是| S1 --> S2 --> S3
        S0 -->|否| NR["ST_NOT_READY"]
        S3 -->|否| NR
        S3 -->|是| S4 --> S5
        S5 -->|否| NR
        S5 -->|是| S6 --> S7
        S7 -->|否| UN["ST_UNSOLVABLE"]
        S7 -->|是| S8 --> S9
    end

    subgraph T2["任务码 2：转盘三个区域的颜色"]
        T1["VisionPerceive.turntable()<br/>→ (readings, motion)"]
        T2a["measure_regions<br/>三个区域各是什么颜色、占比多少"]
        T3a{"帧差 ≥ motion_on?"}
        T3b{"帧差 < motion_off 持续 hold_s<br/>且读数不变?"}
        T4a["到位判据检查三个区域<br/>fraction / containment / centroid"]
        T5a{"三个区域都成立?"}
        T6a["ST_OK + 三个颜色"]
        T7a["ST_NOT_READY（颜色填 0）"]
        T1 --> T2a --> T3a
        T3a -->|是，见过运动| T3b
        T3a -->|否，继续等| T1
        T3b -->|是| T4a
        T3b -->|否| T1
        T4a --> T5a
        T5a -->|是| T6a
        T5a -->|否，有区域空着或认不出| T7a
    end
```

## 5. 任务码 1：从扫码到 16 字节任务计划

```mermaid
flowchart TB
    Q1["VisionPerceive.qr()<br/>MultiCamera.qr_read()，失败回落主摄"]
    Q2["qr_decode.decode_qr<br/>WeChatQRCode 惰性单例"]
    Q3["qr_parse.qr_parse<br/>四组三位数 + 取值范围校验"]
    Q4["taskplan.build_task_plan"]
    Q5["pair_staging_rings<br/>按颜色配第一批的靶号"]
    Q6{"三项自检全过?"}
    Q7["status |= 0x80，usable = True"]
    Q8["usable = False<br/>→ ST_NOT_READY"]
    Q9["TaskPlan.to_bytes()<br/>16 字节正文"]
    Q10["_send_result<br/>RES_LEN[TASK_SCAN] = 19"]

    Q1 --> Q2 --> Q3 --> Q4 --> Q5 --> Q6
    Q6 -->|是| Q7 --> Q9
    Q6 -->|否| Q8
    Q9 --> Q10
```

## 6. 配置对象与它的消费方

`config/default.yaml` 里每一个键都有唯一的主人，改错键名不会报错，只会静默失效。

```mermaid
flowchart LR
    CFG["config/default.yaml"]

    CFG --> C1["camera<br/>main_index / qr_index / qr_model_dir<br/>width / height / fps"]
    CFG --> C2["serial<br/>port / baudrate"]
    CFG --> C3["timing<br/>frame_interval_ms / scan_timeout_s<br/>turntable_timeout_s / max_bad_requests"]
    CFG --> C4["sim<br/>jitter_px / turntable_omega01<br/>turntable_stop_after_s"]
    CFG --> C5["target<br/>search_radius / min_rings / roi<br/>gaussian_* / open_* / threshold_*<br/>min_dark / min_drop / arc_* / seed_*"]
    CFG --> C10["circle<br/>r_mm / spacing_mm / radius_tol<br/>spacing_tol / collinear_tol_px / scale_tol<br/>diff_x / diff_y / diff_z"]
    CFG --> C6["turntable<br/>regions / presence / min_fraction<br/>max_runner_up / min_inside_ratio<br/>motion_on / motion_off / hold_s / motion_roi"]
    CFG --> C7["color<br/>min_area / hsv_table"]
    CFG --> C8["camera_calib_file / log_dir<br/>replay_path / sim_images"]
    CFG --> C9["debug_view<br/>enabled / interval_ms<br/>trackbars / scale"]

    C1 --> D1["camera.make_camera"]
    C2 --> D2["SerialLink"]
    C3 --> D3["MatchFSM._timeout_s / _due / _bad"]
    C4 --> D4["SimScene"]
    C5 --> D5["VisionPerceive._target_cfg → ring_detect"]
    C6 --> D6["MatchFSM._make_judge → turntable.make_judge<br/>VisionPerceive._regions / _motion_roi"]
    C7 --> D7["VisionPerceive._color_cfg → color_detect"]
    C8 --> D8["main._build_live<br/>load_camera_calib / setup_logging"]
    C9 --> D9["main._debug_enabled → debugview.DebugView"]
    C10 --> D10["MatchFSM._do_pose → circle_pose.solve_circle_pose"]
```

## 7. 数据类型：谁产出、谁消费

```mermaid
flowchart LR
    CD["color_detect.detect_colors"]
    BL["Blob<br/>center(px) / area / color"]
    MR["color_detect.measure_regions"]
    RS["RegionSpec<br/>index / center(px) / radius"]
    RR["RegionReading<br/>index / color / fraction<br/>runner_up / blob_center / inside_ratio"]
    TF["TurntableFrame<br/>t / readings / motion"]
    VD["Verdict<br/>state / colors / missing"]
    RD["ring_detect.detect_targets"]
    TO["TargetObs<br/>center(px) / radius_px / ring_count"]
    AS["CirclePose<br/>x_mm / y_mm / yaw_deg / status / grade"]
    QRP["qr_parse.qr_parse"]
    TPR["TaskPlanRaw<br/>四组原始元组"]
    TP["TaskPlan<br/>两批颜色+靶号 / status"]
    CC["CameraCalib<br/>image_to_robot / focal_px"]
    FR["Frame<br/>seq / cmd_id / data"]

    CD -->|产出| BL
    RS -->|"区域画在哪"| MR
    MR -->|产出| RR
    RR -->|"装进"| TF
    TF -->|"TurntableJudge.feed"| VD
    VD -->|"OK 时 bytes(colors)，6 字节"| FR
    RD -->|产出| TO
    QRP -->|产出| TPR
    TPR -->|"build_task_plan"| TP
    TP -->|"to_bytes()，16 字节"| FR
    AS -->|"_reply_pose 打包"| FR
    FR -->|"encode / decode_frame"| WIRE[("串口字节流")]
    CC -->|"focal_px，任务 3 预测半径与校验尺度"| AS
```

## 8. 状态机

```mermaid
stateDiagram-v2
    [*] --> SERVICE
    SERVICE: SERVICE（按需应答，平时一片安静）
    SAFESTOP: SAFESTOP（连续不合法请求，两侧实现已对不上）

    SERVICE --> SERVICE: 收到合法请求 → 测量 → 回 0x0011
    SERVICE --> SERVICE: 同 seq 同载荷 → 原样重发上次结果
    SERVICE --> SERVICE: 处理中重复到达 → 只记事件，不重置计时
    SERVICE --> SAFESTOP: 连续不合法请求达到 max_bad_requests
    SAFESTOP --> SAFESTOP: step() 直接返回，不再发任何帧
    SAFESTOP --> [*]: 需人工介入，两侧对齐后重启
```

## 9. 工具与产物的关系

```mermaid
flowchart LR
    CM["tools/calibrate_measure.py<br/>在画面上量已知长度"]
    CC["tools/calibrate_camera.py<br/>成对点拟合完整外参"]
    GEO["algorithms.geometry<br/>fit_similarity / fit_homography<br/>load_camera_calib"]
    CALIB[("config/camera_calib*.yaml<br/>scale_mm_per_px / focal_px<br/>rot_deg / tx_mm / ty_mm")]
    VIS["VisionPerceive"]
    RL["tools/replay_log.py"]
    JSONL[("logs/run_*.jsonl")]
    LOG["logsetup.setup_logging"]

    CM -->|"写 scale + focal_px<br/>保留已有 rot/tx/ty"| CALIB
    CC -->|"写完整外参或单应"| CALIB
    CM --> GEO
    CC --> GEO
    GEO -->|"load_camera_calib"| VIS
    CALIB -->|"main._build_live 读取"| VIS
    LOG -->|"写"| JSONL
    RL -->|"读"| JSONL
```

## 10. 实时叠加图的数据流

只在 `--debug` 或 `debug_view.enabled` 打开时存在。它从感知层**借**一帧和这一帧的检出结果，画在副本上，再把画面交给窗口；测量结果一个字节都不改。

```mermaid
flowchart LR
    subgraph SRC["画面来源"]
        VP["VisionPerceive.preview()<br/>live / replay"]
        SP["SimScene.preview()<br/>preview=True 不耗随机序列"]
    end

    subgraph PICK["取数与绘制（debugview）"]
        DP["data_from_perceive<br/>→ PreviewData"]
        DS["data_from_scene<br/>→ PreviewData"]
        HUD["hud_lines<br/>mm/px / focal_px / 偏移 / 阈值 / 计数"]
        DRAW["draw<br/>光轴 / 靶圈 / 离光轴最近的圆 / 三个区域 / 色块 / 二维码框<br/>字号由 font_px 换算，focus 决定画哪一条任务"]
        PANEL["draw_hud<br/>左上角半透明面板"]
    end

    subgraph WIN["窗口"]
        IM["cv2.imshow"]
        KEY["waitKey<br/>q / Esc 退出，p 暂停，s 存图"]
        TB["滑条 → apply_params<br/>原地改 cfg 的 target / color"]
    end

    VP --> DP --> HUD
    SP --> DS --> HUD
    DP --> DRAW
    DS --> DRAW
    DRAW --> PANEL --> IM
    IM --> KEY
    TB -.->|"下一帧立即生效"| VP
```

三条不能破的约束：画在**副本**上（否则绿圈会进下一帧的检测输入）；`preview()` 只读一帧并复用检出缓存（否则叠加图会让主流程多算一遍）；sim 走 `preview=True`（否则开着窗口跑出的位姿与关掉时不同）。

调任务 1（`--debug-task scan`）时来源换成扫码相机：`preview(source="qr")` 读 `MultiCamera.qr_read()`，不跑同心圆与色块，只在这一帧上用 `qr_decode.locate_qr` 检一次二维码，框与文本都取自这一次检出——框与文本若各取一次，画面上会出现「框在这、文本却是上一帧的」。

网页调试流（`--port`）挂在同一条取数链上：`DebugView.attach_sink(stream.push)` 之后，每次刷新的那一份 `PreviewData` 除了画到窗口，也交给 `WebStream.push()` 排进发送队列。`WebStream` 在独立线程里编码 JPEG、发 JSON，主循环只等一次入队。消息格式是独立契约 `docs/debug-stream-v1.md`，`frontend/` 只依赖那份文档；`tests/test_webstream.py` 用真实 socket 按文档收一遍并逐项对账。

