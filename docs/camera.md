### 🐧 在 Linux 下，解决相机映射的问题

Linux 提供了原生的设备软链接机制，OpenCV 完全支持直接传入路径字符串。

1.  打开终端，插入相机，查看系统识别到的稳定设备路径：
    ```bash
    ls -l /dev/v4l/by-id/
    ```

2.  你会看到类似这样的输出（包含相机的 VID/PID 和序列号）：
    * usb-046d_HD_Pro_Webcam_C920_12345678-video-index0 -> ../../video0
    * usb-Arducam_OV9281_98765432-video-index0 -> ../../video2

3.  **在 Python 代码中直接传入这个长路径**：
    ```python
    import cv2

    # 这样无论系统分配的是 video0 还是 video2，都能精准打开
    cam_left = cv2.VideoCapture("/dev/v4l/by-id/usb-046d_HD_Pro_Webcam_C920_12345678-video-index0")
    cam_right = cv2.VideoCapture("/dev/v4l/by-id/usb-Arducam_OV9281_98765432-video-index0")
    ```

> 具体参考文章：[如何稳定识别多个网络摄像头](https://note.com/npaka/n/n29485c568012?hl=en)


### 🐧 Linux 下的 Udev 规则

在 Linux 中，给串口创建一个固定的“别名”。

1. 查看当前存在的串口：
    ```bash
    ls /dev/ttyUSB* /dev/ttyACM*
    ```
2. 插入串口，终端输入 `lsusb` 或 `udevadm info -a -n /dev/ttyUSB0`，找到它的 `idVendor`（如 `1a86`）和 `idProduct`（如 `7523`）。
3. 在 `/etc/udev/rules.d/` 目录下创建一个规则文件：
    ```bash
    sudo nano /etc/udev/rules.d/99-usb-serial.rules
    ```
4. 写入以下内容（把 VID 和 PID 换成你自己的）：
    ```text
    SUBSYSTEM==\"tty\", ATTRS{idVendor}==\"1a86\", ATTRS{idProduct}==\"7523\", SYMLINK+=\"ttySTM32\"
    ```
5. 重新加载规则：
    ```bash
    sudo udevadm control --reload-rules
    sudo udevadm trigger
    ```
6. 以后你在代码里永远写 `serial.Serial('/dev/ttySTM32')`。