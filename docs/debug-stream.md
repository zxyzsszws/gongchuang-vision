# 网页调试流 vision-debug-stream/v1

视觉进程把运行时的画面与调试信息推到一个端口上，任何按本文件实现的网页都能显示。
前端（`frontend/`）**只依赖本文件**，不引用项目的任何代码、配置或路径；本文件改了，
两端一起改。

它与串口协议（`protocol.md`）无关：电控那边的约定一个字节都不受影响。

## 1. 边界

| 项 | 约定 |
|---|---|
| 方向 | **单向**：视觉 → 网页。本版本不定义网页 → 视觉的任何消息，视觉忽略网页发来的数据帧 |
| 能力 | 只读。网页不能改参数、不能发请求、不能停程序 |
| 内容 | 调试用。每条消息都是某一时刻的快照，丢了或晚了都不影响比赛程序 |
| 坐标 | 画面像素，原点在左上角，x 向右、y 向下，与 OpenCV 一致 |
| 单位 | 写在字段名里：`_px` 像素、`_mm` 毫米、`_s` 秒、`_deg` 度、`_ms` 毫秒 |
| 量不出来 | 用 `null`。**不会用 0 代替「量不出来」**；`0` 就是实测的 0 |
| 数值 | 只发有限数；NaN 与无穷大一律发 `null` |

## 2. 传输

| 入口 | 用途 |
|---|---|
| `ws://host:port/ws` | WebSocket。连上后视觉持续推送，见 §3 |
| `http://host:port/` | 用浏览器或 `curl` 看一眼这个端口上是不是视觉，见 §6 |

WebSocket 上有两种帧：

- **文本帧**：UTF-8 编码的 JSON 对象，每条都有 `type` 字段；
- **二进制帧**：一张图片，帧头见 §5。

## 3. 消息总表

| `type` | 方向 | 何时发 |
|---|---|---|
| `hello` | 文本 | 连接建立后的**第一条**消息，只发一次 |
| `frame` | 文本 | 每次刷新一条：这一帧的全部结构化调试信息 |
| `qr_frame` | 文本 | 每次刷新一条：扫码相机这一帧的结构化信息（无独立扫码相机时 `available` 为 `false`） |
| （二进制） | 二进制 | 每次刷新零条或多条：`stream=0` 对应 `frame`，`stream=1` 对应 `qr_frame` |
| `events` | 文本 | 有新事件时；刚连上时先补发一段历史 |
| `config` | 文本 | 参数变了的时候；连上时的那份在 `hello.config` 里。只保留最新的一份 |

**兼容规则**

- 网页遇到不认识的 `type` 或不认识的字段，**忽略**，不能报错断开。
- 加字段、加 `type`、加 `kind` 不算改版本；改已有字段的含义、删字段、改取值范围要升 `version`。
- 网页在 `hello.version` 大于自己支持的版本时提示「视觉端的调试流版本更新」，其余照常显示。

## 4. 文本消息

### 4.1 `hello`

```json
{
  "type": "hello",
  "protocol": "vision-debug-stream",
  "version": 1,
  "interval_ms": 100,
  "labels": {
    "colors": {
      "0": {"name": "认不出", "hex": "#505050"},
      "1": {"name": "红", "hex": "#f03c3c"}
    },
    "tasks": {"1": {"id": "scan", "name": "扫码"}},
    "statuses": {"0": "成功"}
    },
  "qr": {"available": true, "from_main": false},
  "config": {}
}
```

| 字段 | 类型 | 含义 |
|---|---|---|
| `protocol` | string | 固定为 `vision-debug-stream` |
| `version` | int | 本文件的版本号，现为 `1` |
| `interval_ms` | int | `frame` 的推送间隔 |
| `labels.colors` | 对象 | 键是色号的字符串形式。`hex` 是画这个颜色用的颜色（`#rrggbb`） |
| `labels.tasks` | 对象 | 键是任务码的字符串形式；`id` 是任务的英文标识（`scan`/`turntable`/`align`） |
| `labels.statuses` | 对象 | 结果帧状态码的中文名 |
| `qr` | object | 扫码相机信息：`available`（bool，是否有独立扫码相机或当前主相机兼作扫码）、`from_main`（bool，扫码是否复用主相机）。未推送过 `qr_frame` 时为 `{"available": false, "from_main": false}` |
| `config` | object | 视觉当前加载的全部参数，同 `config` 消息 |

显示用的中文名（颜色名、任务名、状态名）都由视觉给出，网页不自己硬编码一份。

### 4.2 `frame`

```json
{
  "type": "frame",
  "seq": 12,
  "t": 3.42,
  "fps": 9.8,
  "has_image": true,
  "note": null,
  "frame_size": [1600, 1300],
  "scale": {"mm_per_px": null, "focal_px": 380.0},
  "hud": ["fsm=SERVICE task1/2/3=1:2/2:0/3:0 bad=0 resend=0"],
  "targets": [
    {"center": [748.5, 489.0], "radius_px": 95.2, "rings": 5, "main": true}
  ],
  "regions": [
    {
      "index": 1, "center": [770.0, 644.0], "radius": 85.0,
      "color": 1, "fraction": 0.84, "runner_up": 0, "runner_up_fraction": 0.0,
      "inside_ratio": 1.0, "blob_center": [770.0, 644.0],
      "shift_px": [3.2, -1.1], "move_px": 3.4, "still_s": 0.0
    }
  ],
  "qr": {"text": "452+321+254+312", "boxes": []},
  "pose": null
}
```

| 字段 | 类型 | 含义 |
|---|---|---|
| `seq` | int | 帧序号，从 1 起递增，到 2³²−1 后回绕。与这一帧图片二进制帧头里的 `seq` 相同 |
| `t` | int/float | 视觉主循环时钟（秒） |
| `fps` | number | `frame` 的实际推送速率，不是相机的帧率 |
| `has_image` | bool | 为 `false` 时这一帧没有图片，网页自己画一张底图 |
| `note` | string 或 null | `has_image` 为 `false` 的原因，例如 `"no frame from camera"` |
| `frame_size` | `[w, h]` 或 null | 画面尺寸（像素）。**所有坐标都在这个尺寸下**；没有画面时为 `null` |
| `scale` | object | 标定参数，见下两行 |
| `scale.mm_per_px` | number 或 null | 保留字段：当前运行时不再加载像素→毫米外参，恒为 `null` |
| `scale.focal_px` | number 或 null | 来自配置 `circle.focal_px`（焦距换算到像素）；未配置或非正就是 `null` |
| `hud` | [string] | 面板文字，全是 ASCII，网页左上角浮层原样显示 |
| `targets` | [对象] | 检出的同心圆靶，按外圈半径从大到小 |
| `targets[].center` | `[x, y]` | 圆心 |
| `targets[].radius_px` | number | 最外一圈的半径 |
| `targets[].rings` | int | 认出的圈数 |
| `targets[].main` | bool | 是否离画面中心最近的那一个 |
| `blobs` | [对象] | 保留字段：当前运行时不再检测整幅画面色块，恒为空数组 |
| `regions` | [对象] | 转盘三个区域，按区域号排 |
| `regions[].index` | int | 区域号，1、2、3 |
| `regions[].center` / `radius` | | 区域的圆心与半径 |
| `regions[].color` | int | 圆内占比最大的色号；`0` 表示没认出颜色 |
| `regions[].fraction` | number | 该色占整个圆面积的比例 |
| `regions[].runner_up` / `runner_up_fraction` | | 占比第二大的色号及其占比 |
| `regions[].inside_ratio` | number | 该色最大连通块落在圆内的比例 |
| `regions[].blob_center` | `[x, y]` 或 null | 该色最大连通块的质心 |
| `regions[].shift_px` | `[dx, dy]` 或 null | 相对上一条 `frame` 移动了多少像素 |
| `regions[].move_px` | number 或 null | `shift_px` 的长度 |
| `regions[].still_s` | number 或 null | 已经静止了多久 |
| `qr` | object | 二维码，见下三行 |
| `qr.text` | string 或 null | 主流程**最近一次**解码出的文本，不是这一帧的 |
| `qr.boxes` | [对象] | 与 `qr.text` 同一次扫码检出到的二维码框，不是当前预览帧的 |
| `qr.boxes[].text` | string | 解出的文本；检出了但解不出来时是空串 |
| `qr.boxes[].points` | `[[x, y], …]` | 四个角点，顺时针或逆时针 |
| `pose` | 对象或 null | 任务 3 **最近一次**解算的结果，见下；还没解过就是 `null` |

`pose` 的字段：

| 字段 | 类型 | 含义 |
|---|---|---|
| `ok` | bool | 是否解出来了 |
| `status` / `grade` | int | 结果帧的状态码；质量档 0（差）到 3（最好） |
| `x_mm` / `y_mm` / `yaw_deg` | number | 解出的位置与朝向；`ok` 为 `false` 时是 `0`，不能用 |
| `mm_per_px` | number | 这次解算用的尺度 |
| `origin_px` | `[x, y]` | 中间那个圆的圆心 |
| `body_px` | `[x, y]` 或 null | 解出的车身原点在画面里的位置 |
| `judged` | [对象] | 每个检出圆的去留：`center`、`radius_px`、`kept`（bool）、`why`（string，舍去的原因） |

> 本版本起不再发 `trace` 字段（解算过程改为运行日志里的事件与摘要字段）。

### 4.3 `qr_frame`

扫码相机画面：每刷新一条，视觉在 `frame` 之后发送 `qr_frame` JSON，并能发时紧跟一张 `stream=1` 的 JPEG（像素尺寸与 `frame_size` 同约定）。`seq` 与该次刷新主 `frame.seq` 相同。

```json
{
  "type": "qr_frame",
  "seq": 12,
  "available": true,
  "from_main": false,
  "has_image": true,
  "note": null,
  "frame_size": [1600, 1300],
  "text": "452+321+254+312",
  "boxes": [
    {"text": "452+321+254+312", "points": [[100.0, 120.0], [300.0, 121.0], [301.0, 320.0], [99.0, 319.0]]}
  ]
}
```

| 字段 | 类型 | 含义 |
|---|---|---|
| `seq` | int | 与同一刷新的 `frame.seq` 相同，也等于 `stream=1` 图片帧头里的 `seq` |
| `available` | bool | 是否有扫码相机。没有独立扫码相机且主相机不兼作扫码时为 `false`，此时其余图像字段均为空/`null`，网页隐藏扫码栏 |
| `from_main` | bool | 扫码是否复用主相机（`camera.qr_index` 未配置或与 `main_index` 相同） |
| `has_image` | bool | 为 `false` 时这一帧没有二维码画面，网页画底图并显示 `note` |
| `note` | string 或 null | `has_image` 为 `false` 的原因，例如 `"QR camera unavailable"` 或读取/解码错误说明 |
| `frame_size` | `[w, h]` 或 null | 扫码相机画面尺寸（像素）；无画面时为 `null` |
| `text` | string 或 null | 这一帧第一段解码出的二维码文本；没有解出时为 `null` |
| `boxes` | [对象] | 这一帧检出的二维码框（不要求已解码），结构同 `qr.boxes` |

没有独立扫码相机时只发 `available: false` 的一条 `qr_frame`，不发 `stream=1` 图片。

### 4.4 `events`

```json
{
  "type": "events",
  "replay": false,
  "events": [
    {"id": 57, "t": 3.42, "kind": "RESULT", "text": "任务 2 转盘三区域颜色 → 成功（echo_seq=17）",
     "task": 2, "status": 0, "echo_seq": 17}
  ]
}
```

| 字段 | 类型 | 含义 |
|---|---|---|
| `replay` | bool | `true` 表示这是连上之前发生的历史，`false` 表示刚发生的 |
| `events[].id` | int | 事件编号，视觉启动后从 1 起递增。网页用它去重、排序 |
| `events[].t` | number | 发生时刻，与 `frame.t` 是同一个时钟 |
| `events[].kind` | string | 事件类型，见下表 |
| `events[].text` | string | 给人看的一行中文说明，**网页直接显示它**，不要自己拼 |

除了 `id`、`t`、`kind`、`text`，其余字段按需出现：`task`、`status`、`echo_seq`、`x_mm`、`y_mm`、`yaw_deg`。

| `kind` | 含义 | 带的额外字段 |
|---|---|---|
| `RESULT` | 回了一帧结果 | `task`、`status`、`echo_seq` |
| `RESULT_RESEND` | 同一请求又来了一次，原样重发上次的结果 | `echo_seq` |
| `TRANSITION` | 状态机迁移 | |
| `DUPLICATE_WHILE_BUSY` | 还在处理时又收到同一条请求，没有重新计时 | `task`、`echo_seq` |
| `BAD_REQUEST` | 请求不合法 | |
| `PROTOCOL_MISMATCH` | 连续不合法，进入安全停止 | |
| `PLAN` / `PLAN_REJECTED` / `PLAN_UNUSABLE` | 任务计划装配成功 / 内容不合法 / 自检没过 | |
| `SCAN_TIMEOUT` | 扫码等到超时 | |
| `PICK_COLORS` | 转盘停稳，三个区域都认出了颜色 | |
| `TURNTABLE_INCOMPLETE` | 转盘停稳，但有区域没有物料或认不出 | |
| `TURNTABLE_TIMEOUT` | 等不到转盘的下一次停止 | |
| `POSE` / `POSE_FAIL` | 任务 3 解算成功 / 失败 | 成功时带 `x_mm`、`y_mm`、`yaw_deg` |
| `POSE_NO_HEIGHT` / `POSE_NO_FOCAL` | 任务 3 缺少依据（h 为 0 或配置里没有合法 `circle.focal_px`），没有解 | |

网页必须容忍表外的 `kind`：照常显示 `text`，类型标签直接写 `kind`。

### 4.5 `config`

```json
{"type": "config", "config": {}}
```

`config` 是视觉当前加载的全部参数，与 `hello.config` 同形：键是配置文件里的一级段落（`camera`、`serial`、`timing`、`target`、`circle`、`turntable`、`color`、`web`、`log_dir`），值就是那一段的内容。参数在运行中改变时会再发一条（本版本没有改参数的入口，连上时收到的那份就是全部）。

## 5. 二进制帧

一条二进制帧就是一张图，没有别的载荷。

| 偏移 | 长度 | 字段 | 取值 |
|---|---|---|---|
| 0 | 2 | `magic` | 固定 `0x47 0x56`（ASCII 的 `GV`），不是这两个字节就整帧丢弃 |
| 2 | 1 | `version` | 本文件的版本号，现为 `1` |
| 3 | 1 | `kind` | 图片编码：`1` = JPEG |
| 4 | 1 | `stream` | 画面来源：`0` = 主相机画面（配 `frame`），`1` = 扫码相机画面（配 `qr_frame`）。其余取值本版本不发，网页忽略 |
| 5 | 1 | 保留 | `0` |
| 6 | 4 | `seq` | 小端 uint32，与这一张图对应的 `frame.seq`（`stream=1` 时为 `qr_frame.seq`）相同 |
| 10 | … | 图片 | JPEG 字节流 |

多字节整数一律小端。图片是**原始画面**，上面没有任何叠加标记：圆、框、文字都由网页按 `frame` 里的坐标自己画。

## 6. 状态查询

`GET http://host:port/` 返回：

```json
{"protocol": "vision-debug-stream", "version": 1, "endpoint": "/ws", "service": "gongchuang-vision"}
```

响应带 `Access-Control-Allow-Origin: *`，所以网页可以先 GET 一次再决定要不要连 WebSocket，并据此区分「端口上没有视觉」与「连接被拒绝」。其它路径返回 404。

## 7. 顺序与丢失

- `hello` 一定最先到。
- 一条 `frame` 的 JSON 与它的图片按 `seq` 配对。视觉先发 JSON 再发图片，但网页**不能依赖这个先后**，要两种顺序都能处理。
- **画面丢旧帧，事件不丢**。网页收得慢时，视觉只保留还没发出去的最新一条 `frame`；`events` 一定按 `id` 顺序全部送达。积压的事件超过 1000 条的连接会被视觉断开。
- 重新连上后会收到新的 `hello`，随后是至多 300 条历史事件（`replay` 为 `true`），然后才是新事件。历史与新增之间可能重复，网页按 `id` 去重。
- 超过 `max(3s, 6 × interval_ms)` 没收到任何消息，可以把连接标成「没有数据」，但不能据此断定视觉已经退出。
