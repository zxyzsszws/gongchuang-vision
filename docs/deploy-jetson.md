# Jetson 部署记录（实测环境，2026-10-31）

目标机：`uav@192.168.137.88`（SSH，密码见组内文档，勿提交到仓库）

## 1. 机器规格（实测）

| 项 | 值 |
|---|---|
| 型号 | Jetson Orin 系列（`uname -m` = aarch64，内核 `5.15.148-tegra`） |
| L4T | R36.4.4（JetPack 6.2） |
| 系统 | Ubuntu 22.04.5 LTS |
| Python | 3.10.12（系统自带，满足项目 `>=3.10`） |
| OpenCV | **4.5.4，JetPack 自带，已含 `cv2.wechat_qrcode_WeChatQRCode`** |
| 内存/磁盘 | 充足（本项目仅需 ~100KB 源码 + 依赖） |

关键结论：**不要 `pip install opencv-python`**。JetPack 自带的 `python3-opencv`
是 NVIDIA 编译版本且自带 WeChatQRCode 模块，覆盖安装会破坏 CUDA 绑定。

## 2. 已完成的安装步骤

```bash
# pip（Ubuntu 22.04 默认没有）
python3 /tmp/get-pip.py --user

# 项目依赖（只补缺的，cv2 不动）
python3 -m pip install --user pyserial pyyaml

# pytest 升到 8.x（6.2.5 不认 pytest.ini 的 pythonpath 选项；
# 代码已在 conftest.py 里做了 sys.path 兜底，故 6.2.5 也能跑）
python3 -m pip install --user "pytest>=7,<9"
```

已装版本：pyserial 3.5、pyyaml 5.4.1、pytest 8.4.2、numpy 1.21.5、opencv 4.5.4。

## 3. 部署与验证

代码位于 `/home/uav/gongchuang-vision`。上传方式为打包源码（排除 `.git`、
`__pycache__`、`logs`、`图片和附件/`）后 SFTP 传输并解包。

```bash
cd /home/uav/gongchuang-vision
python3 -m src.main
```

程序没有命令行参数，启动后读取 `config/default.yaml`；相机与串口任一不可用会直接报错并非零退出。重构后本地只做了编译/导入/启动失败路径与调试流冒烟，**当前仓库没有 `tests/` 测试套件**；目标机当时不可用，**尚未在 Jetson 上复测**。

> **待复测**：串口帧格式为 `A5 | data_length(2B) | seq | CRC8 |
> cmd_id(2B) | data | CRC16`，命令集按 `docs/protocol.md` 为
> **完全按需应答**：只剩 `0x0010`（请求）与 `0x0011`（结果）两条命令，用任务码
> 区分扫码（1）、转盘目标色所在区域（2）、车身位姿（3）。状态机只剩 `SERVICE`/`SAFESTOP`。

## 4. 尚未完成（上赛场前必须做）

1. **WeChatQRCode 模型文件未部署**：机器上没有任何 `.prototxt/.caffemodel`
   （`/usr/share/opencv4` 下也没有）。当前 `decode_qr` 会退回无参构造，
   使用 OpenCV 内置缺省模型——**辨识率明显低于加载模型**。需从
   https://github.com/WeChatCV/opencv_3rdparty/tree/wechat_qrcode 下载
   `detect.prototxt` / `detect.caffemodel` / `sr.prototxt` / `sr.caffemodel`，
   放到项目内（如 `models/wechat_qr/`），并设置 `camera.qr_model_dir`。
2. **无相机设备**：`/dev/video*` 当前为空（未插相机），无法验证真实相机链路（相机是必需硬件，缺失时程序会快速失败）。
3. **相机焦距未现场标定**：`config/default.yaml` 里 `circle.focal_px` 当前值是占位/估计值（380.0），
   需按实际相机高度与尺度实测核对；标定值不准时任务 3（三圆位姿）的半径过滤或
   尺度校验会拦下并回 `ST_NOT_READY`，或给出按比例偏的位置。把 `circle.focal_px`
   设为空或非正时程序照常启动，但任务 3 一律回 `ST_NOT_READY`。任务 2（转盘目标色
   所在区域）是像素域的，不受焦距影响。现场需按 README §6 用 `tools/calibrate_measure.py`
   实测并用打印值更新 `circle.focal_px`。
4. **串口未接**：`serial.port` 默认 `/dev/uav_acm`，需按实际主控连接确认（Linux 下也可能
   是 `/dev/ttyTHS1` 或 `/dev/ttyUSB0` 之类）。联调以 `docs/protocol.md` 为准；更早的
   `AA 55 … xor 0D` 格式不再兼容。
5. **反向隧道未使用**：机器可直连 PyPI（已配 USTC 镜像），
   `ssh -R 7890:127.0.0.1:7897` 在本场景非必需。
