# 网页调试流 vision-debug-stream/v1

视觉进程把**请求解算帧**的画面与调试信息推到一个端口上，任何按本文件实现的网页都能显示。
没有收到视觉请求时不读相机、不推送 `frame`；每个 `frame` 都对应一次请求解算所用的那一帧。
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
| `ws://host:port/ws` | WebSocket。连上后视觉按事件推送，解算请求帧时推送画面，见 §3 |
| `http://host:port/` | 用浏览器或 `curl` 看一眼这个端口上是不是视觉，见 §6 |

WebSocket 上有两种帧：

- **文本帧**：UTF-8 编码的 JSON 对象，每条都有 `type` 字段；
- **二进制帧**：一张图片，帧头见 §5。

## 3. 消息总表

| `type` | 方向 | 何时发 |
|---|---|---|
| `hello` | 文本 | 连接建立后的**第一条**消息，只发一次 |
| `frame` | 文本 | 收到视觉请求并解算完该帧时一条：这一帧的全部结构化调试信息；没有请求时不发 |
| （二进制） | 二进制 | 有 `frame` 时零条或一条：该 `frame` 对应的画面 |
| `events` | 文本 | 有新事件时；刚连上时先补发一段历史。空闲时没有 `frame` 也照常发 |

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
    "statuses": {"0": "成功"}
    },
  "config": {}
}
```

| 字段 | 类型 | 含义 |
|---|---|---|
| `protocol` | string | 固定为 `vision-debug-stream` |
| `version` | int | 本文件的版本号，现为 `1` |
| `interval_ms` | int | 来自 `web.interval_ms` 的参考间隔；`frame` 只在请求解算时推送，不按固定间隔刷新。网页用它估算多久没消息算空闲/无数据 |
| `labels.colors` | 对象 | 键是色号的字符串形式。`hex` 是画这个颜色用的颜色（`#rrggbb`） |
| `labels.statuses` | 对象 | 结果帧状态码的中文名 |
| `config` | object | 视觉当前加载的全部参数（只在这里发一次）；其中 `config.web.motion_y_max` 是任务 2 motion 折线图的 y 轴上限（正数固定该值，`null` 或非正数自动缩放） |

显示用的中文名（颜色名、状态名）都由视觉给出，网页不自己硬编码一份。

### 4.2 `frame`

```json
{
  "type": "frame",
  "seq": 12,
  "t": 3.42,
  "fps": 9.8,
  "capture_fps": 29.9,
  "source": "main",
  "task": 2,
  "has_image": true,
  "note": null,
  "frame_size": [1600, 1300],
  "scale": {"mm_per_px": null, "focal_px": 380.0},
  "motion": 18.4,
  "motion_regions": [1],
  "motion_contours": [
    {
      "index": 1, "color": 1,
      "contours": [[[690, 570], [835, 566], [850, 640], [760, 705], [688, 662]]]
    }
  ],
  "hud": ["fsm=SERVICE task1/2/3=1:2/2:0/3:0 bad=0 resend=0", "1600x1300  push_fps=9.8  capture_fps=29.9  src=main"],
  "targets": [
    {"center": [748.5, 489.0], "radius_px": 95.2, "rings": 5, "main": true}
  ],
  "roi": null,
  "regions": [
    {
      "index": 1, "center": [770.0, 644.0], "radius": 85.0,
      "color": 1, "fraction": 0.84, "runner_up": 0, "runner_up_fraction": 0.0,
      "inside_ratio": 1.0, "blob_center": [770.0, 644.0]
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
| `fps` | number | 最近解算帧的实际推送速率，不是相机的帧率 |
| `capture_fps` | number 或 null | `source` 对应相机后台采集线程的实测帧率（最近约 1 秒窗口内的平均帧率）；本地视频文件源同步读取、没有独立采集线程时为 `null` |
| `source` | string | 这一帧来自哪台相机：`"main"` 主摄（任务 2/3），`"qr"` 扫码相机（任务 1） |
| `task` | int 或 null | 触发这一帧的请求任务码：`1` 扫码、`2` 转盘目标区域、`3` 三圆位姿；没有任务上下文时为 `null` |
| `has_image` | bool | 为 `false` 时这一帧没有图片，网页自己画一张底图 |
| `note` | string 或 null | `has_image` 为 `false` 的原因，例如 `"image encoding failed"` |
| `frame_size` | `[w, h]` 或 null | 画面尺寸（像素）。**所有坐标都在这个尺寸下**；没有画面时为 `null` |
| `scale` | object | 标定参数，见下两行 |
| `scale.mm_per_px` | number 或 null | 保留字段：当前运行时不再加载像素→毫米外参，恒为 `null` |
| `scale.focal_px` | number 或 null | 来自配置 `circle.focal_px`（焦距换算到像素）；未配置或非正就是 `null` |
| `motion` | number 或 null | 这一帧有物料区域主色块色号掩膜的变化百分比（0~100）：三个区域圆内各自主导色块（只含满足到位判据的主色：`presence=centroid` 时全部主导色，`containment` 时 `inside_ratio >= min_inside_ratio`，`fraction` 时 `fraction >= min_fraction` 且 `runner_up_fraction <= max_runner_up`）置为色号（1~6）、其他为 0 的缩小图与上一帧色号或有无不同的像素数 ÷（当前或上一帧存在物料的区域面积之和，等半径即区域个数 × 单个区域面积；单个区域面积按 `π·(radius·scale_x)·(radius·scale_y)` 计算）× 100，与任务 2 停止判据同源；只有任务 2 的主摄帧有值，扫码帧、任务 3 帧为 `null`。门限见 `hello.config.turntable.motion_on` / `motion_off` |
| `motion_regions` | [int] | 当前帧参与 `motion` 色号掩膜计算的区域号列表（只含本帧通过到位判据并写入掩膜的区域，按区域号排）；只有任务 2 的主摄帧可能非空，其他任务或没有可用区域时为空数组 |
| `motion_contours` | [对象] | 当前帧参与 `motion` 计算的颜色轮廓，只有任务 2 主摄帧可能非空；空数组表示当前帧没有参与计算的区域 |
| `motion_contours[].index` | int | 区域号 |
| `motion_contours[].color` | int | 该区域写入 motion 掩膜的主色色号 |
| `motion_contours[].contours` | [[[x, y], …]] | 该区域颜色掩膜的闭合多边形列表（画面像素坐标）；每个区域**只保留面积最大的一个连通块**，其他颜色轮廓丢弃且不参与 motion 计算，因此列表固定只有 1 个多边形。边界在掩膜上做单连通块筛选 + 高斯模糊（σ=3）阈值平滑并填孔，再按约 2px 简化轮廓点，以减小边缘噪声带来的 motion 抖动 |
| `hud` | [string] | 面板文字，全是 ASCII，网页左上角浮层原样显示 |
| `targets` | [对象] | 这一帧检出的同心圆靶，按外圈半径从大到小；只有任务 3 的主摄帧会跑圆靶检测，任务 2 帧与 `source` 为 `"qr"` 的帧为空数组 |
| `targets[].center` | `[x, y]` | 圆心 |
| `targets[].radius_px` | number | 最外一圈的半径 |
| `targets[].rings` | int | 认出的圈数 |
| `targets[].main` | bool | 是否离画面中心最近的那一个 |
| `roi` | `[x, y, w, h]` 或 null | 任务 3 同心圆靶检测实际使用的 ROI（画面像素）；只有任务 3 的主摄帧有值，`target.roi` 为空时是整幅画面 `[0, 0, 宽, 高]`；其他帧为 `null` |
| `blobs` | [对象] | 保留字段：当前运行时不再检测整幅画面色块，恒为空数组 |
| `regions` | [对象] | 这一帧量到的转盘三个区域，按区域号排；只有任务 2 的主摄帧会量三区域，任务 3 帧与 `source` 为 `"qr"` 的帧为空数组 |
| `regions[].index` | int | 区域号，1、2、3 |
| `regions[].center` / `radius` | | 区域的圆心与半径 |
| `regions[].color` | int | 圆内占比最大的色号；`0` 表示没认出颜色 |
| `regions[].fraction` | number | 该色占整个圆面积的比例 |
| `regions[].runner_up` / `runner_up_fraction` | | 占比第二大的色号及其占比 |
| `regions[].inside_ratio` | number | 该色最大连通块落在圆内的比例 |
| `regions[].blob_center` | `[x, y]` 或 null | 该色最大连通块的质心 |
| `qr` | object | 二维码，见下三行 |
| `qr.text` | string 或 null | 解码出的文本。`source` 为 `"qr"` 时就是这一帧的解码结果；为 `"main"` 时是最近一次扫码结果 |
| `qr.boxes` | [对象] | 与 `qr.text` 对应的二维码框；`source` 为 `"qr"` 时坐标相对这一帧画面 |
| `qr.boxes[].text` | string | 解出的文本；检出了但解不出来时是空串 |
| `qr.boxes[].points` | `[[x, y], …]` | 四个角点，顺时针或逆时针 |
| `pose` | 对象或 null | 任务 3 **最近一次**解算的结果，见下；当前 `frame` 是任务 3 的那一帧时就是这一帧的结果；还没解过就是 `null` |

`pose` 的字段：

| 字段 | 类型 | 含义 |
|---|---|---|
| `ok` | bool | 是否解出来了 |
| `status` / `grade` | int | 结果帧的状态码；质量档 0（差）或 2（好） |
| `x_mm` / `y_mm` / `yaw_deg` | number | 解出的位置与朝向；`ok` 为 `false` 时是 `0`，不能用 |
| `mm_per_px` | number | 这次解算用的尺度 |
| `origin_px` | `[x, y]` | 中间那个圆的圆心 |
| `body_px` | `[x, y]` 或 null | 解出的车身原点在画面里的位置 |
| `judged` | [对象] | 每个检出圆的去留：`center`、`radius_px`、`kept`（bool）、`why`（string，舍去的原因） |

> 本版本起不再发 `trace` 字段（解算过程改为运行日志里的事件与摘要字段）。

### 4.3 `events`

```json
{
  "type": "events",
  "replay": false,
  "events": [
    {"id": 57, "t": 3.42, "kind": "RESULT", "text": "任务 2 转盘目标区域 → 成功（echo_seq=17）",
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
| `PICK_REGION` | 转盘停稳，目标色恰好出现在一个通过到位判据的区域 | |
| `TURNTABLE_INCOMPLETE` | 转盘停稳，但目标色没找到或同时出现在多个区域 | |
| `TURNTABLE_TIMEOUT` | 等到超时也没等到符合条件的转盘停止/目标色 | |
| `TURNTABLE_NO_TARGETS` | 任务 2 请求到来时还没有成功扫码得到 targets | |
| `POSE` / `POSE_FAIL` | 任务 3 解算成功 / 失败 | 成功时带 `x_mm`、`y_mm`、`yaw_deg` |
| `POSE_NO_FOCAL` | 任务 3 需要按高度预测半径但配置里没有合法 `circle.focal_px`，没有解 | |

网页必须容忍表外的 `kind`：照常显示 `text`，类型标签直接写 `kind`。

## 5. 二进制帧

一条二进制帧就是一张图，没有别的载荷。

| 偏移 | 长度 | 字段 | 取值 |
|---|---|---|---|
| 0 | 2 | `magic` | 固定 `0x47 0x56`（ASCII 的 `GV`），不是这两个字节就整帧丢弃 |
| 2 | 1 | `version` | 本文件的版本号，现为 `1` |
| 3 | 1 | `kind` | 图片编码：`1` = JPEG |
| 4 | 1 | `stream` | 画面来源：`0` = `frame` 那一路画面。其余取值本版本不发，网页忽略 |
| 5 | 1 | 保留 | `0` |
| 6 | 4 | `seq` | 小端 uint32，与这一张图对应的 `frame.seq` 相同 |
| 10 | … | 图片 | JPEG 字节流 |

多字节整数一律小端。图片是**这一帧原始画面**（由 `frame.source` 标明主摄还是扫码相机），上面没有任何叠加标记：圆、框、文字都由网页按 `frame` 里的坐标自己画。

## 6. 状态查询

`GET http://host:port/` 返回：

```json
{"protocol": "vision-debug-stream", "version": 1, "endpoint": "/ws", "service": "gongchuang-vision"}
```

响应带 `Access-Control-Allow-Origin: *`，所以网页可以先 GET 一次再决定要不要连 WebSocket，并据此区分「端口上没有视觉」与「连接被拒绝」。其它路径返回 404。

## 7. 顺序与丢失

- `hello` 一定最先到。
- 一条 `frame` 的 JSON 与它的图片按 `seq` 配对。视觉先发 JSON 再发图片，但网页**不能依赖这个先后**，要两种顺序都能处理。
- 没有视觉请求时既不读相机也不发 `frame`；刚连上或长时间空闲时收不到 `frame` 是正常的，事件仍会单独送达。
- **画面丢旧帧，事件不丢**。网页收得慢时，视觉只保留还没发出去的最新一条 `frame`；`events` 一定按 `id` 顺序全部送达。积压的事件超过 1000 条的连接会被视觉断开。
- 重新连上后会收到新的 `hello`，随后是至多 300 条历史事件（`replay` 为 `true`），然后才是新事件。历史与新增之间可能重复，网页按 `id` 去重。
- 超过 `max(3s, 6 × interval_ms)` 没收到任何消息，可以提示「一段时间没有新画面」；空闲时本来就没有请求帧，不能据此断定视觉已经退出。
