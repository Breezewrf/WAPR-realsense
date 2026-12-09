# Remote continuous tracking API

English | [中文](api.zh-CN.md) | [Back to README](../README.md)

One inference server tracks one remote RGB-D stream. The server loads the configured mesh and models; the client captures and uploads scene frames. Run all commands below from the repository root.

## Start the server

Prepare the inference environment and model assets using the [installation instructions](../README.md#1-prepare-the-environment-and-object-model).

On the inference server:

```bash
source .venv/bin/activate
export WAPR_CACHE_DIR="$PWD/.wapr_runtime"
python -m wapr_realsense --config configs/box.example.yaml --api --web-host 0.0.0.0 --web-port 8000
hostname -I
```

## Install and run the client

The client supports RealSense (default) and Orbbec Gemini 335. After cloning, create a separate minimal environment at the repository root; Python 3.10 is recommended:

```bash
python3.10 -m venv .venv-client
source .venv-client/bin/activate
```

For Gemini 335, install and run:

```bash
python -m pip install --no-deps -r requirements-client-orbbec.txt
python -m wapr_realsense.client --url http://<server-ip>:8000 --camera orbbec
```

For RealSense, install and run:

```bash
python -m pip install -r requirements-client-realsense.txt
python -m wapr_realsense.client --url http://<server-ip>:8000 --camera realsense
```

The [shared requirements](../requirements-client.txt) contain only NumPy and headless OpenCV. The [Orbbec requirements](../requirements-client-orbbec.txt) add `pyorbbecsdk2`; the [RealSense requirements](../requirements-client-realsense.txt) add `pyrealsense2`. HTTP uses the Python standard library. Orbbec SDK 2.1.3 also declares viewer/example dependencies such as Open3D and pygame, so its minimal installation uses `--no-deps`; every package used by this client is explicitly listed in the requirements files.

Run from the repository root; `pip install -e .` is unnecessary. The client does not need the server's `uv sync`, `scripts/setup_runtime.py`, PyTorch, TensorRT, YOLOE, model weights or a GPU. In the [official Orbbec SDK installation guide](https://orbbec.github.io/pyorbbecsdk/en/source/2_installation/install_the_package.html), the distribution is named `pyorbbecsdk2` and the Python import is `pyorbbecsdk`.

On Windows, activate with `.venv-client\Scripts\Activate.ps1` after creating the environment; the remaining `python` commands are the same.

## Camera settings

Use `--serial SERIAL` to select a device. `--width` / `--height` select the color image size; `--fps` selects the common RGB/depth capture rate, for example `--width 640 --height 480 --fps 30`. If native depth has a different resolution, the adapter selects a nearby depth profile at the same FPS and uses SDK software D2C to match the requested color size. Unsupported color settings report available device profiles instead of silently changing them. RealSense can also be selected explicitly with `--camera realsense`.

The Gemini 335 adapter enables frame synchronization and complete RGB-D frame sets, converts the SDK millimeter depth scale to meters, and preserves sensor timestamps. Software D2C produces rectified depth, so only the raw color image is rectified, using the aligned depth intrinsics as the uploaded `K`; depth is not warped a second time. This follows the [Orbbec alignment implementation](https://github.com/orbbec/OrbbecSDK_v2/blob/main/src/filter/publicfilters/Align.cpp). Only the newest captured frame is retained. Both cameras use the same server API and persistent tracking state.

On Linux, if enumeration or streaming fails, check the USB 3 connection and camera ownership, and install the udev rules described in the official SDK installation guide. The inference server does not need the Orbbec camera SDK.

## Web preview and tracking behavior

Open `http://<server-ip>:8000` to see the latest pose overlay, status, timing and pose result. The server never opens a local camera in API mode. It retains **one tracking state**: the first frame initializes, subsequent frames use the preceding pose for tracking, and automatic mode searches again after loss. Kalman prediction and bounded recovery follow the server config. Send one frame at a time and wait for its result before sending the next; there are no client IDs or sessions. The example client reads the newest available camera frame after each response, avoiding a capture backlog. The first inference can take longer while backend components load lazily.

## HTTP API

### Upload a frame

`POST /api/frame` accepts `multipart/form-data` with `rgb` (PNG/JPEG), `depth` (float32/float64/uint16 NPY, or uint16 PNG) and `metadata` (JSON):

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

Here `0.001` means millimeter depth values; use `1.0` for depth already in meters. RGB and depth must be synchronized, rectified, aligned and equally sized, with `K` matching the uploaded image. Invalid depth pixels must be zero. Keep frame numbers and sensor timestamps increasing within a stream. A source restart, clock-domain change, non-increasing frame number/timestamp, image-size change or change to `K` resets tracking. Pass `reset: true` to deliberately start a new stream. Maximum request size is 32 MiB.

For manual initialization, launch the server with `--init roi --no-yoloe` and include `"bbox": [x, y, width, height]` in the first frame's metadata (or use `--bbox X Y W H` on the example client). Omit bbox on subsequent tracking frames. A new bbox always reinitializes on that request's image. After manual-mode loss, provide a new bbox; there is no automatic detection in ROI mode.

### Pose response

The synchronous JSON response contains `status`, `valid`, `frame_number`, `pose_4x4`, `R`, `t_m`, `quaternion_xyzw`, `score_6d`, `processing_ms` and `preview_url`. The pose maps the original scaled mesh into the uploaded RGB optical camera frame: `p_camera = R @ p_mesh + t_m`, with translation in meters and quaternion order `xyzw`. Rejected poses have `valid: false` and null pose fields; `score_6d` is a heuristic score, not a success probability. `processing_ms` measures the pose step; it excludes upload, decode, preview encoding and network time. `frame_age_ms` starts at server-side decoding, not capture on the remote host.

### Status, reset and preview

- `POST /api/reset`: clear the current track and preview; the next frame initializes again. The web **Reset tracking** button calls this endpoint.
- `GET /api/pose`: latest result, or JSON null before the first result / after reset.
- `GET /api/status`: model status and latest result. `WARMUP` means not ready; `INITIALIZED` means ready to accept frames.
- `GET /api/frame.jpg`: latest shared preview; this can advance with the next frame.
- HTTP 400: invalid input; 409: another frame/reset is in progress; 413: oversized request; 503: model loading, startup failure or stopping. A fatal inference error returns 500, clears the Web result, invalidates the saved pose and requires restarting the server.

Existing `poses.jsonl` / `latest.json` output is retained. Only the server process loads the configured mesh, pose models and optional detector; requests supply scene frames. API mode also serves the web UI, so `--web` is optional. It cannot be combined with `--replay`, `--check-camera`, `--web-demo` or a server-side `--bbox`.

## Python integration

For an existing RGB-D application, use the Python helper with an `RGBDFrame`:

```python
from wapr_realsense.client import RemoteTracker

tracker = RemoteTracker("http://<server-ip>:8000")
tracker.wait_ready()
# frame.rgb: RGB uint8; frame.depth_m: float32 meters; frame.K: 3x3 intrinsics
# frame.number / timestamp_ms / timestamp_domain come from the capture source.
first_result = tracker.track(first_frame, reset=True)  # add bbox=[x, y, w, h] for ROI
next_result = tracker.track(next_frame)
tracker.reset()
```

## Connection troubleshooting

If the server is unreachable, first check `curl http://127.0.0.1:8000/api/status` on the server, then the LAN address, firewall and Docker port mapping from the client. `0.0.0.0` is the bind address; clients use the server's reachable IP.
