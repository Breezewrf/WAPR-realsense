# 远程连续跟踪 API

[English](api.md) | 中文 | [返回 README](../README.zh-CN.md)

一个推理服务端处理一个远程 RGB-D 数据流。服务端加载配置中的 mesh 和模型，客户端负责采集和上传场景帧。以下命令均在仓库根目录执行。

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

客户端支持 RealSense（默认）和奥比中光 Gemini 335。clone 后在仓库根目录创建独立的精简环境，建议 Python 3.10：

```bash
python3.10 -m venv .venv-client
source .venv-client/bin/activate
```

Gemini 335 客户端安装与启动：

```bash
python -m pip install --no-deps -r requirements-client-orbbec.txt
python -m wapr_realsense.client --url http://<服务端IP>:8000 --camera orbbec
```

RealSense 客户端安装与启动：

```bash
python -m pip install -r requirements-client-realsense.txt
python -m wapr_realsense.client --url http://<服务端IP>:8000 --camera realsense
```

[公共依赖](../requirements-client.txt)只有 NumPy 和无 GUI 的 OpenCV；[Orbbec 配置](../requirements-client-orbbec.txt)额外安装 `pyorbbecsdk2`，[RealSense 配置](../requirements-client-realsense.txt)额外安装 `pyrealsense2`。HTTP 上传使用 Python 标准库。Orbbec SDK 2.1.3 的包元数据还声明了 Open3D、pygame 等示例依赖，所以精简安装命令使用 `--no-deps`；本客户端实际使用的依赖已在 requirements 中显式列出。

在仓库根目录运行即可，无需 `pip install -e .`。客户端不需要运行服务端的 `uv sync` 或 `scripts/setup_runtime.py`，不需要 PyTorch、TensorRT、YOLOE、模型权重或 GPU。[Orbbec SDK 官方安装说明](https://orbbec.github.io/pyorbbecsdk/en/source/2_installation/install_the_package.html)中，发行包名为 `pyorbbecsdk2`，Python 导入名为 `pyorbbecsdk`。

Windows 创建环境后使用 `.venv-client\Scripts\Activate.ps1` 激活，其余 `python` 命令相同。

## 相机配置

用 `--serial SERIAL` 选择设备；`--width` / `--height` 指定彩色图尺寸，`--fps` 指定 RGB 和深度的共同采集帧率，例如 `--width 640 --height 480 --fps 30`。如原生深度分辨率不同，客户端会选择同帧率的邻近深度配置，再用 SDK 软件 D2C 对齐到指定彩色图尺寸；不支持的彩色配置会列出设备可用配置，不会静默更换。RealSense 也可显式指定 `--camera realsense`。

Gemini 335 采集端启用帧同步和完整 RGB-D 帧组输出，将 SDK 的毫米深度尺度换算成米，并保留设备时间戳。软件 D2C 输出无畸变深度，客户端只校正原始彩色图，使用对齐后深度的内参作为上传 `K`，避免重复扭曲深度；几何处理依据 [Orbbec 对齐实现](https://github.com/orbbec/OrbbecSDK_v2/blob/main/src/filter/publicfilters/Align.cpp)。仅保留最新采集帧，沿用同一个服务端 API 和连续跟踪状态。

Linux 无法枚举或打开相机时，先检查 USB 3 连接和其他程序的设备占用，并按官方安装文档配置 udev 规则。Gemini 335 不需要在服务端安装相机 SDK。

## Web 预览与跟踪行为

浏览器打开 `http://<服务端IP>:8000`，查看最新位姿叠加图、状态、耗时和位姿结果。API 模式不打开服务端相机，保留**一个连续跟踪状态**：首帧初始化，后续帧使用上一帧位姿继续 tracking；自动模式丢失后重新搜索。Kalman 预测和短暂失效恢复沿用服务端配置。客户端逐帧请求，收到结果后再发下一帧，不需要 client ID 或 session。示例客户端在每次响应后读取相机最新帧，避免积压；首帧可能包含后端延迟加载，耗时较长。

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

## 连接排查

无法连接时，先在服务端执行 `curl http://127.0.0.1:8000/api/status`，再检查客户端使用的局域网 IP、防火墙及 Docker 端口映射。`0.0.0.0` 是监听地址，客户端应使用可访问的服务端 IP。
