# 远程连续跟踪 API

[English](api.md) | 中文 | [返回 README](../README.zh-CN.md)

此 API 用于 humanoid 的 Jetson 相机客户端：机器人采集并上传 RGB-D，服务端执行连续位姿跟踪。以下命令均在仓库根目录执行。

## 启动服务端

先按 [README 安装说明](../README.zh-CN.md#1-准备环境和目标模型)准备推理环境和模型资源。

推理服务端启动：

```bash
source .venv/bin/activate
export WAPR_CACHE_DIR="$PWD/.wapr_runtime"
python -m wapr_realsense --config configs/box.example.yaml --api --web-host 0.0.0.0 --web-port 8000
hostname -I
```

## 安装与运行客户端

在机器人的 Jetson 上创建并激活客户端环境：

```bash
uv venv .venv-client --python=3.10
source .venv-client/bin/activate
```

将下面的 `<服务端IP>` 替换为推理服务端的实际 IP。

### 1. Agibot X2 + Orbbec Gemini355

```bash
uv pip install --upgrade pyorbbecsdk2
unset LD_LIBRARY_PATH
aima em stop-app orbbec_camera
python -m wapr_realsense.client --url "http://<服务端IP>:8000" --camera orbbec
```

`unset LD_LIBRARY_PATH` 避免加载其他版本的 Orbbec SDK 动态库。

### 2. Unitree G1 + RealSense

```bash
uv pip install pyrealsense2
python -m wapr_realsense.client --url "http://<服务端IP>:8000" --camera realsense
```

## 预览与常用参数

浏览器打开 `http://<服务端IP>:8000` 查看跟踪画面和位姿。一个服务端同时处理一个客户端，客户端启动后持续上传最新 RGB-D 帧。

启动命令可追加 `--serial SERIAL` 选择相机，或 `--width 640 --height 480 --fps 30` 设置采集尺寸和帧率。

<details>
<summary>HTTP / Python 接口参考（自定义客户端）</summary>

## HTTP API

### 上传帧

`POST /api/frame` 使用 `multipart/form-data`，上传 `rgb`（PNG/JPEG）、`depth`（float32/float64/uint16 NPY，或 uint16 PNG）和 `metadata`（JSON）：

```json
{
  "K": [[600, 0, 320], [0, 600, 240], [0, 0, 1]],
  "depth_scale_m": 0.001,
  "frame_number": 1,
  "timestamp_ms": 1000.0,
  "timestamp_domain": "remote_sensor",
  "reset": false
}
```

`depth_scale_m: 0.001` 表示深度值单位为毫米；深度已经是米时填 `1.0`。RGB 和深度必须同步、去畸变、对齐且尺寸一致，内参 `K` 对应上传图片，无效深度填零。同一数据流的帧号和传感器时间戳应递增。来源重启、时间戳域变化、帧号/时间戳不递增、图像尺寸或内参变化时会重置跟踪；也可通过 `reset: true` 主动开始新的数据流。请求最大 32 MiB。

手动模式在服务端加 `--init roi --no-yoloe`，首帧 metadata 提供 `"bbox": [x, y, width, height]`（示例客户端可加 `--bbox X Y W H`），后续帧不传 bbox。任何新的 bbox 都会在该请求图像上重新初始化。手动模式目标丢失后需提供新的 bbox，不自动检测。

### 位姿响应

同步返回 JSON，包含 `status`、`valid`、`frame_number`、`pose_4x4`、`R`、`t_m`、`quaternion_xyzw`、`score_6d`、`processing_ms` 和 `preview_url`。位姿将原始缩放后 mesh 坐标映射到上传 RGB 的光学相机坐标：`p_camera = R @ p_mesh + t_m`，平移单位米，四元数顺序 `xyzw`。未通过有效性检查时 `valid: false`，位姿字段为 null；`score_6d` 是启发式评分，不是成功概率。`processing_ms` 只统计位姿计算，不含上传、解码、预览编码和网络；`frame_age_ms` 从服务端解码开始计时，不代表远端采集到返回的总延迟。

### 状态、重置与预览

- `POST /api/reset`：清空跟踪及预览，下一帧重新初始化；网页 **Reset tracking** 按钮调用此接口。
- `GET /api/pose`：最新结果；首个结果之前及 reset 后返回 JSON null。
- `GET /api/status`：模型状态及最新结果，`WARMUP` 尚未就绪，`INITIALIZED` 可接收帧。
- `GET /api/frame.jpg`：最新共享预览，后续帧会更新它。
- HTTP 400：输入错误；409：上一帧或 reset 尚未完成；413：请求过大；503：模型加载中、启动失败或停止中。致命推理异常返回 500，清空网页结果并使落盘位姿失效，需要重启服务。

沿用 `poses.jsonl` / `latest.json` 输出。mesh、位姿模型和可选检测器由服务端配置，请求只上传场景帧。`--api` 自带 Web 界面，无需额外加 `--web`；不能与 `--replay`、`--check-camera`、`--web-demo` 或服务端 `--bbox` 同用。

## Python 接入

已有 RGB-D 程序可直接调用 Python helper，传入 `RGBDFrame`：

```python
from wapr_realsense.client import RemoteTracker

tracker = RemoteTracker("http://<服务端IP>:8000")
tracker.wait_ready()
# frame.rgb: RGB uint8；frame.depth_m: float32 米；frame.K: 3x3 内参
# frame.number / timestamp_ms / timestamp_domain 来自采集源。
first_result = tracker.track(first_frame, reset=True)  # ROI 模式加 bbox=[x, y, w, h]
next_result = tracker.track(next_frame)
tracker.reset()
```

</details>

## 连接排查

无法连接时，先在服务端执行 `curl http://127.0.0.1:8000/api/status`，再检查客户端使用的局域网 IP、防火墙及 Docker 端口映射。`0.0.0.0` 是监听地址，客户端应使用可访问的服务端 IP。
