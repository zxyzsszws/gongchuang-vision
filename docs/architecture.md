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
        ARM["arm<br/>solve_align / mm_per_px_from_ring<br/>mm_per_px_from_height / scale_offset"]
        TTALG["turntable<br/>make_strategy / SettleByMotion<br/>SettleByContainment / blobs_in_mm"]
        RINGD["ring_detect<br/>detect_circles / cluster_concentric<br/>detect_targets / pick_main"]
        OTHERS["color_detect / qr_decode / qr_parse<br/>geometry / types"]
    end

    subgraph L4["设备层 src/devices/"]
        VIS["VisionPerceive<br/>qr() / turntable() / ring()<br/>mm_per_px / focal_px / preview()"]
        SIM["SimScene<br/>qr() / turntable() / ring()<br/>advance(dt) / frame() / preview()"]
        DBG["debugview<br/>DebugView / draw / hud_lines<br/>apply_params（默认关闭）"]
        LINK["MockMcu<br/>request_scan / turntable / align<br/>tick / poll / send"]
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
    RUN -->|"live/replay"| SER
    RUN -->|"live/replay"| VIS
    RUN --> LOG

    FSM --> PROTO
    FSM --> PLAN
    FSM -->|"perceive[key]"| VIS
    FSM -->|"perceive[key]"| SIM
    FSM --> ARM
    FSM --> TTALG

    RUN -->|"debug_view.enabled 或 --debug"| DBG
    DBG -->|"preview() 复用检出缓存"| VIS
    DBG -->|"preview() 无抖动观测"| SIM
    DBG -->|"原地改 target / color"| CFG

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
    ALIGN["_do_align(msg, now)"]
    ASCALE["_align_scale(radius_px, h)"]
    RALIGN["_reply_align(sol, echo, now)"]
    SETTLEF["_make_settle()"]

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

    JOBSTART -->|"任务码 3"| ALIGN
    JOBSTART -->|"任务码 1"| SCAN
    JOBSTART -->|"任务码 2"| TT
    ADVJOB -->|"任务码 1"| SCAN
    ADVJOB -->|"任务码 2"| TT

    SCAN --> PERC
    TT --> PERC
    TT --> SETTLEF
    ALIGN --> PERC
    ALIGN --> FRAMESIZE
    ALIGN --> ASCALE
    ALIGN --> RALIGN
    ASCALE --> PERC
    RALIGN --> SEND
    RESEND --> SEND
```

## 3. 一次往返的时序（以任务码 3 为例）

```mermaid
flowchart LR
    A["电控<br/>request_align(l, α, h)"]
    B["MockMcu._request<br/>打包 Frame(seq, 0x0010)"]
    C["MatchFSM.step<br/>_drain → link.poll"]
    D["_on_request<br/>校验 REQ_LEN[TASK_ALIGN] = 7"]
    E["_do_align<br/>struct.unpack('&lt;HHH')"]
    F["_perceive('ring')<br/>→ VisionPerceive.ring / SimScene.ring"]
    G["_align_scale<br/>外圈实测 → h ÷ focal_px → None"]
    H["scale_offset + R(α)<br/>再补相机位置 (l·cosα, l·sinα)"]
    I["solve_align<br/>α = asin(y/l)，d = x − l·cosα"]
    J["_reply_align<br/>struct.pack('&lt;hh')"]
    K["_send_result<br/>补齐到 RES_LEN = 7"]
    L["encode<br/>CRC8 帧头 + CRC16 整包"]
    M["电控收到 0x0011<br/>按 echo_seq 去重"]

    A --> B --> C --> D --> E --> F --> G --> H --> I --> J --> K --> L --> M
    M -->|"等不到就重发同一 seq"| C
```

## 4. 尺度来源：两条任务、两种命运

这是整个系统里最容易出错的地方。任务码 3 有三条路，任务码 2 只有一条。

```mermaid
flowchart TB
    subgraph T3["任务码 3：对准主圆"]
        S1{"主圆外圈<br/>radius_px ≥ 2px?"}
        S2["mm_per_px_from_ring<br/>外圈直径 ÷ 像素直径<br/>GRADE_GOOD"]
        S3{"请求带 h<br/>且标定有 focal_px?"}
        S4["mm_per_px_from_height<br/>h ÷ focal_px<br/>GRADE_MID"]
        S5["返回 None<br/>→ ST_NOT_READY，GRADE_BAD"]
        S6["scale_offset<br/>像素偏移 → 毫米"]
        S7["solve_align<br/>→ d 与 α"]
        S1 -->|是| S2
        S1 -->|否| S3
        S3 -->|是| S4
        S3 -->|否| S5
        S2 --> S6
        S4 --> S6
        S6 --> S7
    end

    subgraph T2["任务码 2：转盘取料点颜色"]
        T1["VisionPerceive.mm_per_px<br/>← CameraCalib.image_to_robot.scale"]
        T2a{"有外参?"}
        T3a["blobs_in_mm<br/>→ 毫米色块"]
        T4a["返回 (None, None)<br/>→ ST_NOT_READY"]
        T5a["SettleByMotion / SettleByContainment<br/>→ 颜色"]
        T1 --> T2a
        T2a -->|是| T3a
        T2a -->|否| T4a
        T3a --> T5a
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
    CFG --> C4["sim<br/>jitter_mm / turntable_omega01<br/>turntable_stop_after_s"]
    CFG --> C5["target<br/>search_radius / min_rings / ring_outer_mm<br/>min_circularity / min_fill / dedup_px"]
    CFG --> C6["turntable<br/>stop_strategy / pick_point_mm<br/>material_radius_mm / tol_mm / hold_s"]
    CFG --> C7["color<br/>min_area / hsv_table"]
    CFG --> C8["camera_calib_file / log_dir<br/>replay_path / sim_images"]
    CFG --> C9["debug_view<br/>enabled / interval_ms<br/>trackbars / scale"]

    C1 --> D1["camera.make_camera"]
    C2 --> D2["SerialLink"]
    C3 --> D3["MatchFSM._timeout_s / _due / _bad"]
    C4 --> D4["SimScene"]
    C5 --> D5["VisionPerceive._target_cfg → ring_detect"]
    C6 --> D6["MatchFSM._make_settle → turntable.make_strategy"]
    C7 --> D7["VisionPerceive._color_cfg → color_detect"]
    C8 --> D8["main._build_live<br/>load_camera_calib / setup_logging"]
    C9 --> D9["main._debug_enabled → debugview.DebugView"]
```

## 7. 数据类型：谁产出、谁消费

```mermaid
flowchart LR
    CD["color_detect.detect_colors"]
    BL["Blob<br/>center(px) / area / color"]
    BM["BlobMm<br/>center(mm) / radius / color"]
    TF["TurntableFrame<br/>t / blobs"]
    RD["ring_detect.detect_targets"]
    TO["TargetObs<br/>center(px) / radius_px / ring_count"]
    AS["AlignSolution<br/>d_mm / alpha_deg / status / grade"]
    QRP["qr_parse.qr_parse"]
    TPR["TaskPlanRaw<br/>四组原始元组"]
    TP["TaskPlan<br/>两批颜色+靶号 / status"]
    CC["CameraCalib<br/>image_to_robot / focal_px"]
    FR["Frame<br/>seq / cmd_id / data"]

    CD -->|产出| BL
    BL -->|"blobs_in_mm(k)"| BM
    BM -->|"装进"| TF
    RD -->|产出| TO
    QRP -->|产出| TPR
    TPR -->|"build_task_plan"| TP
    TP -->|"to_bytes()，16 字节"| FR
    AS -->|"_reply_align 打包"| FR
    FR -->|"encode / decode_frame"| WIRE[("串口字节流")]
    CC -->|"scale，任务 2"| BM
    CC -->|"focal_px，任务 3 兜底"| AS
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
        DRAW["draw<br/>光轴 / 靶圈 / 主圆 / 取料点 / 色块"]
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

三条不能破的约束：画在**副本**上（否则绿圈会进下一帧的检测输入）；`preview()` 只读一帧并复用检出缓存（否则叠加图会让主流程多算一遍）；sim 走 `preview=True`（否则开着窗口跑出的 `d` 与关掉时不同）。

