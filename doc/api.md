# Remote continuous tracking API

English | [中文](api.zh-CN.md) | [Back to README](../README.md)

This API serves camera clients on humanoid Jetsons: the robot captures and uploads RGB-D, and the server performs continuous pose tracking. Run all commands below from the repository root.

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

Create and activate the client environment on the robot's Jetson:

```bash
uv venv .venv-client --python=3.10
source .venv-client/bin/activate
```

Replace `<server-ip>` below with the inference server's actual IP.

### 1. Agibot X2 + Orbbec Gemini355

```bash
uv pip install --upgrade pyorbbecsdk2
unset LD_LIBRARY_PATH
aima em stop-app orbbec_camera
python -m wapr_realsense.client --url "http://<server-ip>:8000" --camera orbbec
```

`unset LD_LIBRARY_PATH` avoids loading another version of the Orbbec SDK shared libraries.

### 2. Unitree G1 + RealSense

```bash
uv pip install pyrealsense2
python -m wapr_realsense.client --url "http://<server-ip>:8000" --camera realsense
```

## Preview and common options

Open `http://<server-ip>:8000` in a browser to view tracking and poses. Each server handles one client at a time; the client continuously uploads the latest RGB-D frames after startup.

Append `--serial SERIAL` to select a camera, or `--width 640 --height 480 --fps 30` to set the capture size and frame rate.

<details>
<summary>HTTP / Python reference for custom clients</summary>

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

</details>

## Connection troubleshooting

If the server is unreachable, first check `curl http://127.0.0.1:8000/api/status` on the server, then the LAN address, firewall and Docker port mapping from the client. `0.0.0.0` is the bind address; clients use the server's reachable IP.
