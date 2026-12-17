# 工创赛 · 智能搬运视觉系统（gongchuang-vision）

2026 年工程创新大赛「智能搬运」赛项的**视觉侧**软件。分工是「**视觉只测量、电控全规划**」，而且自 V2.2.0 起改成**完全按需应答**：视觉平时一句话都不说，电控发一条请求才回一帧结果。

- 视觉只回答三个问题：任务计划是什么、转盘停下那一刻 1、2、3 号区域各是什么颜色、车身相对三个圆构成的坐标系在哪、朝哪；
- 视觉不规划路径、不下发目标点、不判断动作是否完成，也不主动上报任何东西——那些全部由电控负责。

- 协议文档（交电控组冻结）：[`docs/protocol.md`](docs/protocol.md)
- 网页调试流格式：[`docs/debug-stream.md`](docs/debug-stream.md)
- 部署说明：[`docs/deploy-jetson.md`](docs/deploy-jetson.md)

## 1. 环境安装

开发环境为 Windows + Python 3.12（仓库内已带 `.venv`）：

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

依赖：`opencv-contrib-python`（**必须是 contrib 版**：扫码用 `cv2.wechat_qrcode_WeChatQRCode`，标准 opencv-python 没有该模块）、`numpy`、`pyyaml`、`pyserial`、`pytest`。

最终运行设备（Jetson Orin）见 [`docs/deploy-jetson.md`](docs/deploy-jetson.md)。所有硬件路径均已配置化，整个目录可拷贝迁移。

## 2. 运行测试

```powershell
.venv\Scripts\python.exe -m pytest -q
```

`pytest.ini` 已设 `pythonpath=.`、`testpaths=tests`，在仓库根目录运行即可。**当前仓库未包含 `tests/` 目录**（`tests/fixtures/imgs/` 也在 `.gitignore` 中被忽略），运行前需先补充测试；不要假定仓库里存在现成测试套件。

> Windows 注意：若 `python` 是 Microsoft Store 的占位符，命令会静默失败（退出码 1、无输出）。请直接写 `.venv\Scripts\python.exe`。

## 3. 运行方式

只有一种正常运行模式：相机 + 串口按需应答。入口没有命令行参数，直接运行：

```bash
python -m src.main
```

启动时读取 `config/default.yaml`，在终端打印生效配置并写入 `logs/run_*.jsonl`。**相机与串口都是必需的**：任一打不开、连不上或在运行中读取/写入失败，程序打印错误并以非零退出码退出（没有模拟/回放兜底路径）。运行到 `Ctrl-C` 是正常退出；进入 `SAFESTOP` 时退出码为 1。

装配链路：`CameraFactory`（`camera.main_index` 主摄 + `camera.qr_index` 扫码，二者相同则复用）→ `VisionPerceive` → `MatchFSM` ← `SerialLink`（`serial.port`/`baudrate`）。`camera_calib_file` 缺失或无效时只打印警告并记录日志，程序照常启动，但任务 3 一律回 `ST_NOT_READY`；任务 2 是像素域的，不受影响。

视觉单元是应答方，不判断比赛何时结束，因此没有「完成」这个终态。

### 网页调试（唯一的看画面方式）

配置里的 `web.port`（缺省 `8765`）就是网页调试流端口；启动后终端会打印可直接连接的地址，例如 `ws://192.168.31.135:8765/ws`。本地不弹任何 OpenCV 窗口（不调 `imshow`/`namedWindow`/`waitKey`），没有显示器的目标机也能用。用同一局域网里任意一台电脑的浏览器打开 `frontend/index.html`（托管方式见 `frontend/README.md`），在页面里填视觉那台机器的 `host:port` 就连上。

- **数据只取一次**：`DebugView` 按 `web.interval_ms` 取一份 `PreviewData` 交给 `WebStream.push()`，不是另外再读一帧，也不重新检出。网页拿到的是这一份的 JSON 与原始画面 JPEG，标记由网页按坐标自己画。
- **不改任何测量**：它只把数据放进队列，编码与发送在独立线程里做；卡住的浏览器会被断开而不是拖住主循环。
- **传什么**：一份 JSON（帧号、时间、画面尺寸、每个圆靶、每个区域的颜色与占比、位移与静止时长、二维码框、最近一次位姿、面板文字）加一张原始画面的 JPEG。字段与字节布局全部写在 **`docs/debug-stream.md`** 里；`frontend/` 只依赖那份文档，不引用仓库里任何别的文件。
- **配置项**：`web.port` 端口（设为 `0` 不开启）、`web.host` 监听网卡（缺省 `0.0.0.0`，同一局域网都能看；只想本机看填 `127.0.0.1`）、`web.interval_ms` 刷新间隔、`web.jpeg_quality` / `web.max_width` 推给网页的图片压缩质量与最长边上限。端口被占用时只打印警告，不影响主程序。
- **只读**：本版本视觉 → 网页是单向的，网页不能改参数、不能发请求。要改参数改 `config/default.yaml` 后重启。

### 网页上看什么（叠加图内容）

网页按 `frame` 里的坐标把识别结果画在原始画面上（网页里可分别开关「标记」「面板」）：

| 画的东西 | 颜色 | 含义 |
|---|---|---|
| 画面中心十字 | 白 | 光轴落点。像素偏移全部相对它算 |
| 每个同心圆靶 | 青细圈 + `T r=60 n=4` | 圈数 `n` 低于 `target.min_rings` 的不算靶 |
| 离光轴最近的那个 | 绿粗圈 + 十字 + 从光轴指过去的箭头 | 标签给半径、圈数、像素偏移与毫米偏移。它只是**参考**，不再是任务 3 的依据 |
| 任务 2 的三个区域 | 按认出的颜色上色 + `R1 c4 0.85` | 圆心与半径来自 `turntable.regions`；标签是区域号、此刻认出的色号与圆内占比。没认出颜色的区域画成灰圈 `R1 -` |
| 色块 | 按色号上色 + `c4` | `color_detect` 的原始输出，只作参考；任务 2 的颜色以区域读数为准 |
| 二维码 | 黄框 + `QR1 123+456…` | 来自主流程最近一次扫码检出（与 `qr.text` 同一帧，不是当前预览帧）；检出了却解不出来时标 `QR1 (not decoded)` |
| 区域下方的运动行 | 与区域同色 `move 3.4px  still 1.25s` | 每个区域**这一帧相对上一张叠加图帧**动了多少像素、已经静止了多久。量不出来写 `-`，不拿 0 充数 |

左上角面板给出 `mm/px`、`focal_px`、离光轴最近那个圆的偏移、三个区域此刻的读数（`regions R1:c4/0.85 …`）、当前检出参数，以及 FSM 的三条任务计数与 `bad`/`resend`。没有外参时 `mm/px` 会显式显示为 `-`，不会假装成 1.0。

**每个区域旁边写的是这一帧的实际值**，不是配置里的门限：

- 圆的上方 `R1 c4 0.85`：区域号、此刻认出的色号与**圆内占比**。
- 圆的下方 `move 3.4px  still 1.25s`：**相对上一张叠加图帧**动了多少像素、已经静止了多久。

位移取该区域主导色最大连通块的质心差（`VisionPerceive._track_overlay_motion`）。没用相位相关：区域里大部分是静止的卡座和背景，相位相关会锁在不动的那部分上，物料在动它也报 0。位移 ≥ 1px 算「在动」，静止时间从那一刻起算。这两个数**只给现场看，不参与任何判定**——任务 2 的「刚刚停止」仍由帧差门判。量不出来时（第一帧、区域里没物料、前后两帧认出的色号不同）写 `-`；前后两帧色号变了按「动过」重新计时。刷新间隔是 `web.interval_ms`（缺省 100ms），所以「上一帧」指上一张叠加图。

**没有窗口、没有滑条、没有按键。** 本地不显示任何画面（不调 `cv2.imshow` / `namedWindow` / `waitKey`），也不在 OpenCV 窗口里改参数：改 `config/default.yaml` 里的 `target` / `color` 等参数后重启，网页上立刻看到新参数的效果（面板 `target r=[…] …` / `color min_area=…` 两行就是当前生效的值）。

两点实现上的约束，都是「不这么做就会悄悄出错」：

- 叠加图**画在帧的副本上**（网页端拿原始画面的 JPEG 与坐标自己画）。画到原帧上，绿圈会留在下一帧的输入里，被当成真的同心圆检出，于是参数越调越偏。
- 文字标签**避开左上角面板**；网页端面板由 HTML 浮层显示在左上角。


### 主圆检测：只有虚线环这一条路径（链式流水线）

`src/algorithms/ring_detect/` 现在是链式实现（按职责拆成 `base/context/preprocess/centers/rings/drawing` 等模块），每一步只读上游产物、写自己的产物：

```
CropROI | GaussianBlur | AdaptiveThreshold | MorphOpen
| ExtractShortArcs | VoteCenters | SelectPeaks | RefineCenters
| SampleProfiles | DetectRings | BuildTargets | PickMainTarget
| MapResultsToFullImage
```

早期有两条路径：闭合轮廓拟合（一条环带必须首尾相接成一条闭合曲线）与虚线环。
靶纸上的环印成虚线时，闭合轮廓那一路**一条都认不出来**——圆度与充满度只有
0.02~0.1，离门限差一个数量级；闭运算 3×3~11×11、高斯模糊 sigma 1~3、阈值块
25/51/101、先缩到 1/4~1 倍再检测，全试过，最好的一档只是把相邻两圈粘成一片。
既然靶纸就是虚线的，那一路留着只是每帧白花时间，所以只留虚线环这一条：

1. 每一段短弧的主轴方向是环的切向，圆心在它的法向上。**同一个靶的所有环共用一个
   圆心**，所以让每段短弧沿自己的法向整条线投票，票数峰值就是候选圆心。这一步
   不需要知道半径。
2. 对每个候选圆心，沿圆周在二值图上采样：半径 r 处「暗」的占比就是这一圈的完整度。
   真环 0.8~1.0，纸面纹理堆出来的假峰 0.44~0.58，空白处 0。
3. 一圈还要**细**：两侧 ±2~6 px 必须明显是白的（谷要比峰低 `min_drop`）。纹理是
   成片的白点，剖面上到处都亮，这一关直接把它们挡掉。

**实线靶这条路径认不出来**：闭合环的轮廓面积远超 `arc_max_area`，不会成为短弧，
也就没有票投给圆心。这是单路径的代价，靶纸是虚线的所以接受。

| 键 | 缺省 | 含义 |
|---|---|---|
| `search_radius` | `[10, 120]` | 半径搜索范围（像素），须覆盖最小圈到最外圈 |
| `min_rings` | `3` | 至少几圈才认作一个靶 |
| `roi` | `null` | 取框：`{rect: [x, y, w, h], relative: true, min_px: 32}`，缺省用整幅图 |
| `gaussian_ksize` / `gaussian_sigma` | `5` / `0.0` | 二值化之前的高斯模糊；核 <=1 就是不模糊 |
| `open_ksize` / `open_iter` | `3` / `1` | 找轮廓之前的开运算；**核太大会擦掉虚线短划** |
| `threshold_block` / `threshold_c` | `25` / `10` | 自适应阈值的块大小（奇数）与常数 |
| `min_dark` | `0.70` | 一圈上「暗」的占比下限 |
| `min_drop` | `0.30` | 环两侧的谷要比峰低这么多 |
| `arc_min_area` / `arc_max_area` | `8` / `2500` | 短弧的面积范围：太小是噪点，太大是长条 / 大块背景 |
| `arc_min_aspect` / `arc_max_len` | `1.6` / `70` | 短弧至少多细长、最长多少。圆点没有可靠方向，长直边（机器外壳、纸边）的法向不指向任何圆心 |
| `seed_top` / `seed_sep_px` | `6` / `40` | 法向投票取几个峰值当候选圆心，峰值之间至少隔多远 |
| `profile_angle` / `profile_bands` | `120` / `[-1.5, 0, 1.5]` | 沿圆周采样多少个角度、半径方向取几条线 |
| `vote_blur` / `peak_rel` | `9` / `0.35` | 票数图的模糊核；只看最大票数的这个倍数以上再取峰 |
| `refine_step` / `refine_rounds` / `refine_top_k` | `2.0` / `5` / `6` | 圆心爬山 |
| `profile_margin` / `ring_merge_px` | `7` / `3.0` | 剖面认环 |

**认环时不能用相对差判「同一圈」。** 相对差 0.12 在半径 90 上就是 11px，足以把相邻
两圈真环并成一圈——实测这张靶纸的环在 55 / 61 / 68 / 79 / 90 / 101，相邻两圈只差
6~11px，用相对差会把最外圈（101）并进 90.9 里，尺度跟着偏 10%。所以用的是绝对
容差 `ring_merge_px`（缺省 3px）。

**逐步出图调试**：`build_pipeline(cfg)` 组装的就是上面这条链，`Context.stepper` 传一个
带 `show(title, canvas, lines)` 与 `show_plot(title, canvas)` 的对象，每一步就会把中间结果
交给它（`stepper` 为 `None` 时纯算法跑一遍，主流程就是这样）。运行时看画面与调试信息
统一走 `web.port` 对应的网页调试流，不弹本地窗口。

## 4. 通信要点（细节见协议文档）

只有两条命令，用任务码区分三件事：

| 命令码 | 方向 | data 长度 | 说明 |
|---|---|---|---|
| `0x0010` | 电控→视觉 | 1 / 1 / 5 | 请求，首字节是任务码，其余随任务而定 |
| `0x0011` | 视觉→电控 | 19 / 6 / 9 | 结果，前 3 字节固定为 `echo_seq`、任务码、状态码 |

三个任务码：

| 任务码 | 用途 | 请求 data | 结果 data |
|---|---|---|---|
| 1 | 扫码，要任务计划 | 任务码 | 3 + **16 字节计划** |
| 2 | 转盘停下那一刻 1、2、3 号区域各是什么颜色 | 任务码 | 3 + 三个颜色各 1 字节 |
| 3 | 车身位姿，要 x、y 与 yaw | 任务码 + l(2) + h(2) | 3 + x(2) + y(2) + yaw(2) |

结果长度对同一任务码是**固定**的：失败时缺的内容填 0，电控按任务码一次读满 N 字节即可，不必处理「正文短了」的分支。

状态码只有四个：`0 ST_OK`（成功）、`1 ST_NOT_READY`（没测到，可重发）、`2 ST_UNSOLVABLE`（测到了但无解，别沿用）、`3 ST_BAD_REQUEST`（实现不匹配，需要人查）。

**没有任何主动上报**：没有心跳、没有位姿、没有转盘模型、没有 done。V2.1.0 的 `0x0002`~`0x0008` 与更早的 `0x0001`、`0x0201`~`0x0203` 全部下架，收到时静默丢弃。

**只有一个重试者**：电控等不到结果就重发**原帧**（seq 与内容都不变），视觉见到同一个请求就把上次结果原样再发一遍。视觉从不主动重发。去重键是 `(seq, 任务码, 载荷)` 三元组——只看 seq 不够，seq 会回绕。

**视觉在电控重发时会继续等，不重置计时**。这一条是必需的：电控的重发间隔可能比视觉的处理时间短，若每次都重置计时，转盘永远等不到超时、扫码也永远等不到超时，表现为「视觉永远不回」。

### 任务 2 问的是「刚刚停止」那一刻的三个颜色

电控把臂悬停好之后发请求（只有 1 字节任务码），视觉连续取帧，等转盘**下一次停止**才回帧，这段等待最长到 `timing.turntable_timeout_s`（缺省 12 秒）。停止判定完全由视觉看画面完成，电控**不需要也不应该**告知「现在已经停了」。

三个区域是画在**画面**上的固定圆（`turntable.regions`：1 号 (770,644)、2 号 (495,231)、3 号 (997,205)，半径 85px，按标注图量出）。取料时相机悬停不动，所以「1 号区域」永远是画面里同一个圆，与相机离地多高无关——**任务 2 整条路都在像素域，不需要相机外参**。

判定拆成两道门：

1. **先必须看到它在转**：帧差 ≥ `motion_on` 才算「见过运动」。
2. **再确认它静止**：帧差 < `motion_off` 持续 `hold_s` 秒，且这三个区域读到的颜色不变。

「请求到达时转盘如果已经停着，那一次不算数，要等它再转、再停」不是单独写的分支，而是这两道门的推论：没见过运动，就永远等不到「运动 → 静止」这个跳变。所以等待上限要按「一整圈加一次停留」来估——实测两次停止之间转 4~5 秒，缺省超时 12 秒。

运动信号用**帧差**（灰度缩小后的平均绝对差），不用颜色占比：认不出某个物料的颜色时占比恒为 0，判不出转盘在不在转；帧差只看画面变没变，与颜色分割无关。`turntable.motion_roi` 可以把帧差限定在转盘范围，把机械臂的运动排除在外。

停稳之后按**到位判据**检查三个区域，三种口径用 `turntable.presence` 切换：

| 取值 | 判据 |
|---|---|
| `fraction`（缺省） | 圆内主导色占比 ≥ `min_fraction`，且第二名 ≤ `max_runner_up` |
| `containment` | 该色最大连通块整个落在圆里（`min_inside_ratio`） |
| `centroid` | 该色最大连通块的质心落在圆里 |

三个区域**都要成立**。停稳时只要有一个区域空着或认不出颜色，整帧回 `ST_NOT_READY`，不会只报另外两个；到超时仍等不到停止，也回 `ST_NOT_READY`，三个颜色字节填 0。

按现在的区域半径（85px）与物料半径（约 90px），`containment` 永远判不过——留着是为了现场把圆放大之后能直接切过去。

三段现场录像（`meta/color detect1/2/3.mp4`）跑下来：每次停稳三个区域都有物料，判出的三个颜色与画面一致。帧差门限是按 5 帧/秒的录像量的，**真机 20ms 取一帧时必须重新标定**，详见第 9 节。

### 三圆位姿的解算（任务码 3）

V2.3.0 把「对准一个主圆」换成了「**认三个共线圆，解出车身在哪、朝哪**」。

#### 四个坐标系朝向完全相同

为了好理解、也好设参数，所有坐标系都是同一套朝向：

```
X = 相机画面水平向左
Y = 相机画面垂直向下
Z = 垂直地面朝上（朝向相机）
```

X × Y = Z，是标准右手系。四个坐标系两两之间只有平移，唯一的转角是 body 与 circle 之间的 `yaw`。

| 坐标系 | 原点 | 说明 |
|---|---|---|
| camera | 相机光轴（画面中心） | 像素到地面的换算以它为基准 |
| machine | 臂的转轴 | 相机相对它偏移 `(0, −l, h)` |
| body | 地面上的点 | 结果里的 x、y 就是它的原点在 circle 坐标系里的位置 |
| circle | 三个共线圆中间那个的圆心（地面上） | X 指向 `yaw≈0` 时画面左侧的那个圆，Y 垂直于三圆连线 |

相机相对 body 原点的偏移是 `(diff_x, diff_y − l, h + diff_z)`，其中 `diff_x/diff_y/diff_z` 写在配置 `circle` 段里。

#### 为什么不需要 PnP

相机正对地面（不存在绕 x、y 的倾斜），三圆所在平面就是地面，与成像面平行。**与光轴垂直的平面成像是一次相似变换**：统一尺度 + 一个转角 + 平移，没有透视压缩。所以不需要解 PnP，也不需要主点以外的任何内参——外参里的 `focal_px` 一个数就够。

代价是 `focal_px` 的精度直接决定 x、y 的精度：尺度错了，位置整体按比例偏，方向却完全正常，**不会有任何报错**。

#### 解算步骤

1. **预测半径过滤**：相机离地高度 `H = h + diff_z`，预测像素半径 `rpx = f · r / H`。检出圆的半径必须落在 `[(1−thr)·rpx, (1+thr)·rpx]` 内，否则舍去。这一步挡掉靶纸上的圆环、转盘上的圆、被切掉一半的圆。
2. **挑三个圆**：剩下的圆里找一组**共线且相邻间距都等于 `circle.spacing_mm`** 的。找不到就是 `ST_UNSOLVABLE`（认到了圆但对不上，重试没意义）。
3. **求尺度与 yaw**：尺度用**实测半径** `mm/px = r / 实测半径（三圆平均）`，不依赖 h 报得准不准；`H / f` 只做一致性校验，两者差太多说明 h 或 `focal_px` 填错了，回 `ST_NOT_READY`。`yaw` 是三圆连线相对画面水平向左的夹角，逆时针为正。
4. **消 180° 歧义**：三圆共线、等距、等半径，绕中间圆转半圈后和原来一模一样，画面里分不出「左圆」和「右圆」，两个候选解的 yaw 相差 180°。纠正场景下误差不至于大到让 yaw 翻过去，所以**取 `|yaw|` 小的那个**。
5. **换算到 body**：把相机光轴落点换到 circle sys，再减掉相机相对 body 原点的偏移（转进 circle 口径），就是 body 原点的 `(x, y)`。

`yaw` 同时就是**车身绕地面法线的转角**。结果里已经是这个口径，电控拿到后不需要做任何轴向翻转或符号修正。

#### 状态码怎么用

| 情况 | 状态码 |
|---|---|
| 画面里没帧、`focal_px` 缺失、`h` 填 0、半径合格的圆不足 3 个 | `ST_NOT_READY`（换个时机重发） |
| 实测尺度与 `H / f` 差太多 | `ST_NOT_READY`（h 或 `focal_px` 填错了） |
| 认到了 3 个圆但共线或间距对不上 | `ST_UNSOLVABLE`（测到了但不可信，别沿用） |

失败时 x、y、yaw 一律填 0，长度仍是 9 字节。

## 5. 配置文件指南（`config/default.yaml`）

| 键 | 含义 |
|---|---|
| `camera` | `main_index` 主摄索引、`qr_index` 扫码相机索引（与主摄相同则复用）、`qr_model_dir` WeChatQRCode 模型目录、`width`/`height` 采集分辨率 |
| `serial` | `port`（如 COM3 / `/dev/ttyTHS1`）、`baudrate`（默认 115200） |
| `camera_calib_file` | 相机外参（像素→毫米与 `focal_px`）。任务 2 不用它（区域是像素域的圆）；**任务 3 必须有效**：缺了或无效时程序照常启动并警告，但任务 3 一律回「没准备好」，见下节 |
| `timing` | 与协议表 1-12 一一对应：`frame_interval_ms` 主循环/取帧轮询间隔、`scan_timeout_s` 扫码超时、`turntable_timeout_s` 转盘超时、`max_bad_requests` 连续不合法上限 |
| `target` | 主圆检出参数（链式单路径，全部键见上文「主圆检测」一节）：`search_radius` 半径搜索范围（像素）、`min_rings` 至少几圈才认作靶、`roi` 取框、`gaussian_*` / `open_*` 预处理、`threshold_block`/`threshold_c` 自适应阈值、`min_dark`/`min_drop` 认环、`arc_*` 短弧筛选、`seed_*` 投票取峰、`profile_*` / `vote_blur` / `peak_rel` / `refine_*` / `ring_merge_px` |
| `circle` | 三圆位姿：`r_mm` 三个圆外圈的实际半径、**`spacing_mm` 相邻圆心距**、`radius_tol` 半径过滤容差 thr、`spacing_tol` 间距相对容差、`collinear_tol_px` 共线容差、`scale_tol` 尺度一致性上限、`diff_x/diff_y/diff_z` machine 原点相对 body 原点的偏移 |
| `turntable` | 任务 2 的全部参数：`regions` 三个区域在画面里的圆心与半径（像素）、`presence` 到位判据（`fraction`/`containment`/`centroid`）、`min_fraction`/`max_runner_up`/`min_inside_ratio` 三个判据各自的门限、`motion_on`/`motion_off` 帧差门限、`hold_s` 静止要保持多久、`motion_roi` 帧差只看哪一块 |
| `color` | `min_area` 色块面积下限；`hsv_table` 1-6 号颜色的 HSV [下限,上限]（OpenCV H 范围 0-180，一个色号可以给多段）——**现场光照下必调** |
| `log_dir` | 结构化运行日志目录，产出 `run_<日期_时间>_<毫秒>.jsonl`，启动时也会打印生效配置 |
| `web` | 网页调试流（只读，不弹窗口）：`port` 端口（缺省 `8765`；设 `0` 不开启）、`host` 监听网卡（缺省 `0.0.0.0`）、`interval_ms` 刷新间隔、`jpeg_quality` / `max_width` 推给网页的图片压缩质量与最长边上限 |

## 6. 赛前现场标定 Checklist

1. **量三个圆**：外圈实际半径填进 `circle.r_mm`，相邻圆心距填进 `circle.spacing_mm`。**这两个数是位姿精度的根**：填错时位置整体按比例偏，而且不报错。同时确认三个圆在画面里的像素半径不低于 2px——太小则相对误差被放大。
2. **量三个区域**：在标注图上读出 1、2、3 号区域的圆心与半径（像素），填进 `turntable.regions`。缺省值是按现有标注图量的：1 号 (770,644)、2 号 (495,231)、3 号 (997,205)，半径 85。**换镜头、换相机高度、换分辨率都要重量**——区域是画面上的固定圆。
3. **标颜色表**：对着真实物料逐色取样，填 `color.hsv_table`。六个色号是 1 红、2 黄、3 蓝、4 绿、5 黑、6 浅蓝。注意三点：红色在色相环上跨 0，要给两段；蓝与浅蓝的分界按实测放在色相 103/104（藏青 105~116、青蓝 92~103）；黄色物料有亮面与米色两种，饱和度下限要放低。
4. **标帧差门限**：让转盘转起来再停下，运行 `python -m src.main` 后在 `web.port` 的网页上看画面并对照 `logs/` 里记录的实测帧差，把 `turntable.motion_on` / `motion_off` 调到「转着明显高于、停着明显低于」的位置。机械臂在画面里动时，把 `turntable.motion_roi` 设成转盘范围。
5. **量转盘停机时长**：据此确认 `timing.turntable_timeout_s` 是否盖得住「一整圈加一次停留」——请求到达时转盘若已经停着，要等下一次停止。缺省 12s，现场要实测。
6. **标相机（任务 3 必做，否则一直答不出位姿）**，两条命令按用途选：

   **a. 量尺标定 `calibrate_measure.py`——在画面上量一段已知长度。** 日常用这个：
   ```bash
   python tools/calibrate_measure.py --camera 0 \
       --known-mm 120 --height 600 --out config/camera_calib.yaml
   ```
   依次点参考长度的两个端点（主圆外圈直径、物料直径、直尺都行），就得到 `scale_mm_per_px`；`--height` 填**量的时候**相机离地高度，工具同时写进 `focal_px = 高度 ÷ 尺度`，此后高度变化时任务码 3 的尺度会自动跟着算，不必重标。加 `--sample-hsv 6` 可点 6 下物料输出 HSV 阈值建议。没相机时用 `--image frame.png`，或 `--from-points x1,y1,x2,y2` 走非交互。

   **b. 成对点标定 `calibrate_camera.py`——已知若干点在电机坐标系里的位置。** 需要旋转/平移或要用单应时才用它：
   ```bash
   python tools/calibrate_camera.py \
       --pair 170,240,-150,0 --pair 470,240,150,0 \
       --out config/camera_calib.yaml
   ```

   两者的 `mm_x, mm_y` 都是**电机坐标系里的位置**（x 沿车头、y 朝车身外，mm）。注意 `calibrate_measure.py` 只覆盖 `scale_mm_per_px` 与 `focal_px`，文件里原有的 `rot_deg`/`tx_mm`/`ty_mm` 会保留下来。工具打印每点残差，**>10mm 说明点配对错了或单位不是 mm**，别急着上车。标完把 `camera_calib_file` 指向这个文件——任务 3 没有外参就永远答不出位姿，而程序不会因为缺外参而拒绝启动，现场很难分辨是「没标定」还是「没看到东西」。任务 2 不受这一条影响。
7. **调检出参数**：网页调试流（`web.port`）比只看日志快得多——改 `config/default.yaml` 里的 `target.search_radius`（必须覆盖最小圈到最外圈）、`threshold_c`（光照不均时调大）、`min_rings`（杂散圆多时调大）后重启程序，网页上会立刻显示每个圆的半径与圈数（面板两行 `target r=[…] …` 就是当前值）。
8. **调颜色**：`color.hsv_table` 对着真实物料色块逐色调 HSV 上下限；改 `color.min_area` 后重启，网页上会立刻多出/少掉色块圈，左上角面板给出三个区域此刻的色号与圆内占比。
9. **扫码相机**：`camera.qr_index` 指向花雀广角相机索引；把 WeChatQRCode 的 4 个模型文件放好，`camera.qr_model_dir` 指向该目录——**留空会退化成 OpenCV 内建缺省模型，远距离小码识读率明显下降**。

## 7. 赛后日志复盘

运行时在 `log_dir`（默认 `logs/`）按 `run_<日期_时间>_<毫秒>.jsonl` 记录结构化日志。复盘：

```bash
python tools/replay_log.py logs/run_xxx.jsonl
```

逐行打印 `t state event` 摘要（`state` 来自 `fsm_state` 字段）。每行 JSONL 同时包含可读 `msg` 与结构化字段；成功与失败路径都记录实测值和配置门限。值得盯的事件（`event` 字段）：

| 事件 | 含义 |
|---|---|
| `STARTUP_CONFIG` / `CALIB_LOADED` / `CALIB_MISSING` / `CALIB_INVALID` | 启动生效参数、外参加载或缺失警告 |
| `WEB_STREAM_START` / `WEB_STREAM_DISABLED` / `WEB_STREAM_FAILED` | 网页调试流实际地址/参数或未开启原因 |
| `REQUEST` / `RESULT_SENT` / `RESULT_RESEND` | 收到请求、回结果（任务码、状态码、`echo_seq`、长度、十六进制正文）、重发上次答案 |
| `DUPLICATE_WHILE_BUSY` | 同一个请求在**还在处理时**又来了；日志带已等待时间与超时门限 |
| `TRANSITION` / `BAD_REQUEST` / `PROTOCOL_MISMATCH` | 状态迁移、不合法请求（实际/期望长度、累计次数与上限）、连续不合法进入安全停止 |
| `QR_RESULT` / `QR_SCAN_WAIT` / `SCAN_TIMEOUT` | 扫码结果、等待进度、超时（耗时、超时门限、尝试次数、`found`/`text`、模型目录与检测器来源） |
| `PLAN` / `PLAN_REJECTED` / `PLAN_UNUSABLE` | 计划装配成功、内容不合法、自检没过 |
| `TURNTABLE_FRAME` | 转盘每帧实测帧差、各区域颜色/占比/第二名/连通块质心、判定与实际门限 |
| `PICK_COLORS` / `TURNTABLE_INCOMPLETE` / `TURNTABLE_TIMEOUT` | 停稳三色齐全、停稳但区域缺失/认不出、超时（含实测值与门限） |
| `POSE_OK` / `POSE_FAIL` | 三圆位姿成功/失败，含 `l`/`h`/`focal_px`、实测/门限、`x/y/yaw`、质量档、各步 trace |
| `POSE_NO_HEIGHT` / `POSE_NO_FOCAL` | 请求里的 h 填 0，或外参里没有 `focal_px` |
| `FINAL_STATE` / `INTERRUPTED` / `FATAL` | 退出汇总、Ctrl-C、相机/串口致命错误 |

## 8. 工程结构

```
config/            # default.yaml（全部参数）+ camera_calib*.yaml（相机外参）
src/algorithms/    # ① 纯函数层：qr_parse/qr_decode/color_detect/ring_detect/（包）turntable/
                   #    circle_pose（三圆位姿）/geometry
src/devices/       # ② 设备层：camera（USB 相机 + 双目复用/失败即退出）、vision（感知管线）、
                   #    preview（PreviewData/DebugView，不弹窗口）、overlay_draw、debugview（兼容导出）、
                   #    webstream + webwire/websocket/webclient（网页调试流）、link（串口）
src/core/          # ③ 调度层：crc、protocol（帧编解码与任务码）、taskplan（二维码语义）、
                   #    workers（任务作业）、telemetry（结构化日志）、labels、fsm（状态机）
src/config.py      # ④ 类型化配置加载与校验
src/main.py        # ⑤ 唯一入口（无命令行参数）：硬件装配、调试流、主循环、退出码
frontend/          # ⑥ 网页调试界面（零构建零依赖，只依赖 docs/debug-stream.md）
tools/             # calibrate_measure.py 量尺标定（scale + focal_px）、
                   # calibrate_camera.py 成对点外参拟合、replay_log.py 日志复盘
docs/              # protocol.md（电控冻结协议）、debug-stream.md（网页调试流格式）、
                   # deploy-jetson.md（Jetson 部署说明）
```

两条硬性规则：算法层纯函数化（合成数据即可验证精度、不依赖真车）；相机与串口是必须的硬件路径（打开/读取失败即报错并非零退出，不提供模拟兜底）。

`src/algorithms/circle_pose.py` 只算「三个圆 → body 的 (x, y) 与 yaw」，`src/algorithms/turntable.py` 只判「转盘是不是刚刚停下、三个区域各是什么颜色」。旧的单圆对准 `arm.py` 已随 V2.3.0 删除；更早的 `localize.py`、`fieldmap.py` 与场地图配置在 V2.2.0 就已删除。

## 9. 已知限制（如实记录）

- **相机外参要标定，但缺了也能启动**：缺 `camera_calib_file` 时程序照常跑起来。此时 **任务 3（三圆位姿）一律回 `ST_NOT_READY`**——它要靠 `focal_px` 预测圆的像素半径并校验尺度，没有它就认不出那三个圆；**不会**静默拿 1.0mm/px 或旧的固定尺度去算——那样像素当毫米发出去会让电控把车开歪，而且不报错。任务 2 不受影响：三个区域是画面上的固定圆，整条路都在像素域。标定只需量尺子（两点即可），不需要棋盘格与相机内参。
- **任务 3 的请求必须带相机高度 h**：视觉靠它预测圆的像素半径并校验尺度。h 填 0 视同「没量到」，视觉回 `ST_NOT_READY` 而不是拿旧值顶替。任务 2 的请求没有 h 字段，也不需要——但**取料时的相机高度变了，区域坐标就要重量**，因为区域是按画面像素量的。
- **圆的真实尺寸需现场核实**：当前 `config/default.yaml` 里 `circle.r_mm` 为 47.5mm、`circle.spacing_mm` 为 150mm、`circle.diff_x/diff_y/diff_z` 为 0，必须在场地实测后核对。**圆半径与间距是位姿精度的根**，填错会让 x、y 整体按比例偏；`diff_*` 填错会让 body 原点的位置整体偏移。`turntable.regions` 是按现有标注图量出来的，但换镜头或换高度后同样要重量。
- **转盘颜色只在三段现场录像上验证过**：每次停稳三个区域都有物料，判出的三个颜色与画面一致；没有在真机（20ms 一帧）上跑过。两个已知风险：一是 `motion_on` / `motion_off` 按 5 帧/秒的录像量，真机必须重新标定；二是录像里已经出现过漏判——停稳期间画面别处在动，帧差 1.0~1.4 高于 `motion_off` 的 1.0，那一次停止就没被判出来（表现为等到超时回 `ST_NOT_READY`）。现场用 `turntable.motion_roi` 把帧差限定在转盘范围，或把门限调到停稳时的帧差之上。
- **颜色表按现有素材标定**：`color.hsv_table` 的数值来自 `meta/` 里三段录像，换光照、换相机设置都要重调。素材里没出现过黑色物料，5 号色的区间是按经验写的，没有实测依据。
- **未在 Jetson 上复测**：目标机当时不可用，本地验证不等于目标机可用。当前仓库也没有现成 `tests/` 测试套件可跑；重构后只做了编译/导入、启动失败路径、FSM 协议级（与重构前实现逐字节对比）以及调试流协议级冒烟，未在真实相机 + 串口上做联调。
- **网页调试流只在本地验证过**：WebSocket 服务端与网页前端在 Windows 本机做过冒烟，Jetson 上未复测，也未在真实浏览器里重跑全流程。本地不依赖任何 GUI：没有窗口也就不挑 OpenCV 有没有 GUI 后端。
- **相机读取为同步单线程**：`CameraFactory` 产出的相机 `read()` + 检测在 `fsm.step` 内联执行，未做相机线程→帧队列。慢帧期间取帧间隔会顺延，转盘停止判定的实际帧率低于 `frame_interval_ms` 的名义值。
- **三圆位姿尚未在真实靶纸上复测**：三个圆的半径过滤、共线与间距校验、yaw 解算只有算法层验证，**没有在真实靶纸上试过**。真实工况的两个已知风险：标定的 `focal_px` 若偏了，半径过滤会先把三个圆筛掉（表现为「没认齐」），或者被尺度校验拦下；三个圆若被反光切断某圈，`min_rings` 与 `radius_tol` 需要现场调。
- **转盘颜色与位姿不能同时做**：一次只处理一条请求，新请求会丢掉还没完成的旧作业。电控要连续问两件事必须等前一条答完。
