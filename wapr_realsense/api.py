"""One remote RGB-D stream, one persistent pose session and one GPU worker."""

from dataclasses import dataclass, field
from datetime import datetime
from email import policy
from email.parser import BytesParser
import io
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import queue
import threading
import time
import traceback
from urllib.parse import urlsplit

import cv2
import numpy as np

from wapr.timing import TrackingTiming, timing_listener

from .camera import RGBDFrame
from .geometry import check_bbox, draw_pose, load_mesh
from .output import PoseWriter, pose_record
from .web import Dashboard, Handler, WebServer

MAX_REQUEST_BYTES = 32 * 1024 * 1024


class APIError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def decode_frame(content_type, body):
    """Decode rectified RGB + aligned metric depth; no server-side camera needed."""
    received = time.monotonic()
    if len(body) > MAX_REQUEST_BYTES:
        raise ValueError("Frame request exceeds 32 MiB")
    if content_type.split(";", 1)[0].strip().lower() != "multipart/form-data":
        raise ValueError("Expected multipart/form-data with rgb, depth and metadata")
    message = BytesParser(policy=policy.default).parsebytes(
        ("Content-Type: " + content_type + "\r\nMIME-Version: 1.0\r\n\r\n").encode() + body)
    if not message.is_multipart() or message.defects:
        raise ValueError("Malformed multipart frame request")
    parts = {}
    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if name not in ("rgb", "depth", "metadata") or name in parts or part.defects:
            raise ValueError("Expected exactly one rgb, depth and metadata part")
        parts[name] = part.get_payload(decode=True)
    if set(parts) != {"rgb", "depth", "metadata"} or any(not data for data in parts.values()):
        raise ValueError("rgb, depth and metadata are required")
    meta = json.loads(parts["metadata"])
    if not isinstance(meta, dict):
        raise ValueError("metadata must be a JSON object")
    bgr = cv2.imdecode(np.frombuffer(parts["rgb"], np.uint8), cv2.IMREAD_COLOR)
    depth_bytes = parts["depth"]
    if depth_bytes.startswith(b"\x93NUMPY"):
        depth = np.load(io.BytesIO(depth_bytes), allow_pickle=False)
        if depth.dtype not in (np.dtype("float32"), np.dtype("float64"), np.dtype("uint16")):
            raise ValueError("NPY depth must use float32, float64 or uint16")
    elif depth_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        depth = cv2.imdecode(np.frombuffer(depth_bytes, np.uint8), cv2.IMREAD_UNCHANGED)
        if depth is None or depth.dtype != np.uint16:
            raise ValueError("PNG depth must use uint16")
    else:
        raise ValueError("depth must be an NPY array or a uint16 PNG")
    if bgr is None or depth.ndim != 2 or bgr.shape[:2] != depth.shape:
        raise ValueError("RGB and aligned depth must have matching height and width")
    if depth.size > 4096 * 4096:
        raise ValueError("Frame is too large")
    scale = meta.get("depth_scale_m")
    if type(scale) not in (int, float) or not np.isfinite(scale) or scale <= 0:
        raise ValueError("depth_scale_m must be finite and positive (1.0 for meters)")
    with np.errstate(over="ignore", invalid="ignore"):
        depth = depth.astype(np.float32) * np.float32(scale)
    if not np.isfinite(depth).all() or np.any(depth < 0):
        raise ValueError("Depth must be finite and nonnegative; use zero for invalid pixels")
    K = np.asarray(meta.get("K"), dtype=np.float32)
    if (K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0
            or not np.allclose(K[2], [0, 0, 1]) or not np.allclose([K[0, 1], K[1, 0]], 0)):
        raise ValueError("K must be a finite 3x3 pinhole intrinsic matrix with positive fx/fy")
    number = meta.get("frame_number")
    timestamp = meta.get("timestamp_ms")
    domain = meta.get("timestamp_domain", "remote_sensor")
    reset = meta.get("reset", False)
    if type(number) is not int or number < 0:
        raise ValueError("frame_number must be a nonnegative integer")
    if type(timestamp) not in (int, float) or not np.isfinite(timestamp) or timestamp < 0:
        raise ValueError("timestamp_ms must be a finite nonnegative sensor timestamp")
    if not isinstance(domain, str) or not domain.strip() or type(reset) is not bool:
        raise ValueError("timestamp_domain must be nonempty and reset must be a boolean")
    bbox = meta.get("bbox")
    if bbox is not None:
        if not isinstance(bbox, list) or len(bbox) != 4 or any(type(v) is not int for v in bbox):
            raise ValueError("bbox must be [x, y, width, height] in integer RGB pixels")
        bbox = check_bbox(bbox, depth)
    frame = RGBDFrame(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), depth, K,
                      number, float(timestamp), domain, received)
    return frame, bbox, reset


class APIDashboard(Dashboard):
    def __init__(self):
        super().__init__()
        self.last_result = None

    def snapshot(self):
        state = super().snapshot()
        with self.lock:
            state.update(api=True, manual=False, can_change_mode=False,
                         can_detect=self.status not in ("WARMUP", "ERROR", "STOPPED"),
                         result=self.last_result)
        return state


class PoseProcessor:
    """Created and called exclusively on the inference thread."""

    def __init__(self, args, state):
        import torch
        from wapr import WAPREstimator
        from .initialization import build_initializer
        from .kalman import settings_from_args
        from .recovery import recovery_from_args
        from .tracker import PoseSession
        from .yoloe import build_yoloe

        if not torch.cuda.is_available():
            raise RuntimeError("WAPR requires working CUDA PyTorch")
        os.environ["WAPR_BACKEND"] = args.backend
        self.args, self.state = args, state
        self.mesh, diameter = load_mesh(args.mesh, args.mesh_unit, args.mesh_scale)
        estimator = WAPREstimator(device="cuda:0", object_mode=args.object_mode)
        prepared = estimator.prepare_meshes([self.mesh])[0]
        initializer = build_initializer(args, estimator, self.mesh, prepared, diameter)
        self.session = PoseSession(
            estimator, prepared, diameter, minimum_score=args.min_score,
            initializer=initializer, detect_interval=args.detect_interval,
            tracking_preset=args.tracking_preset, reuse_tracking=args.reuse_tracking,
            kalman_settings=settings_from_args(args), recovery_settings=recovery_from_args(args),
            recovery_detector=build_yoloe(args))
        output = args.output or Path.cwd() / "outputs" / "wapr_api" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.writer = PoseWriter(output)
        self.timing = TrackingTiming(args.timing_interval, profile=args.profile_tracking)
        self.previous = None
        self.last_frame = None
        print("API_OUTPUT", output, flush=True)

    def reset(self):
        self.timing.flush()
        self.session.reset()
        self.previous = None
        if self.last_frame is not None:
            self.writer.write(pose_record(self.last_frame, "reset", None, 0.0, self.args.mesh,
                                          self.args.camera_frame, self.args.object_frame))

    def process(self, frame, bbox, reset):
        from .app import timed_step

        # A restarted source, calibration change or explicit reset starts a new track.
        if self.previous is not None:
            old = self.previous
            reset = (reset or frame.timestamp_domain != old.timestamp_domain
                     or frame.number <= old.number or frame.timestamp_ms <= old.timestamp_ms
                     or frame.depth_m.shape != old.depth_m.shape or not np.array_equal(frame.K, old.K))
        if reset or bbox is not None:
            self.reset()
        self.previous = frame
        self.last_frame = frame
        if self.session.pose is None:
            self.state.set_status("Looking for object")
        status, row, ms = timed_step(self.session, frame, bbox=bbox, tracking_timing=self.timing)
        record = pose_record(frame, status, row, ms, self.args.mesh,
                             self.args.camera_frame, self.args.object_frame)
        record["initialization_mode"] = self.args.init
        record["preview_url"] = "/api/frame.jpg"
        if row is not None:
            self.state.set_status("TRACKING")
        elif status == "recovering":
            self.state.set_status("RECOVERING", notice="目标暂时失效，正在尝试恢复")
        elif self.args.init == "roi":
            self.state.set_status("INITIALIZED", notice="请在下一帧请求中提供新的 bbox")
        else:
            self.state.set_status("Looking for object")
        self.writer.write(record)
        self.state.publish(draw_pose(frame, self.mesh, row, status, ms, show_text=False), frame=frame)
        with self.state.lock:
            self.state.last_result = record
        return record

    def close(self):
        self.timing.flush()
        if self.last_frame is not None:
            self.writer.write(pose_record(self.last_frame, "stopped", None, 0.0, self.args.mesh,
                                          self.args.camera_frame, self.args.object_frame))
        self.writer.close()


@dataclass
class Job:
    payload: object
    done: threading.Event = field(default_factory=threading.Event)
    result: object = None
    error: object = None


class RemoteRuntime:
    def __init__(self, args, processor_factory=PoseProcessor):
        self.args = args
        self.state = APIDashboard()
        self.processor_factory = processor_factory
        self.jobs = queue.Queue(maxsize=1)
        self.admission = threading.Lock()
        self.thread = threading.Thread(target=self.work, name="wapr-remote-inference", daemon=True)

    def submit(self, payload):
        if not self.admission.acquire(blocking=False):
            raise APIError(409, "Inference busy; send the next frame after receiving the current result")
        try:
            status = self.state.snapshot()["status"]
            if self.state.stop.is_set() or status in ("WARMUP", "ERROR", "STOPPED"):
                raise APIError(503, self.state.error or "Inference is not ready")
            job = Job(payload)
            self.jobs.put_nowait(job)
            while not job.done.wait(0.2):
                if self.state.stop.is_set():
                    raise APIError(503, "Server is stopping")
            if job.error is not None:
                raise job.error
            return job.result
        finally:
            self.admission.release()

    def work(self):
        processor = None
        with timing_listener(self.state.record_timing):
            try:
                processor = self.processor_factory(self.args, self.state)
                self.state.set_status("INITIALIZED", notice="等待客户端上传 RGB-D 帧")
                while not self.state.stop.is_set():
                    try:
                        job = self.jobs.get(timeout=0.2)
                    except queue.Empty:
                        continue
                    try:
                        if job.payload is None:
                            processor.reset()
                            with self.state.lock:
                                self.state.last_result = None
                                self.state.image = None
                                self.state.preview_frame = None
                                self.state.image_version += 1
                            self.state.set_status("INITIALIZED", notice="跟踪已重置，等待下一帧")
                            job.result = {"status": "reset", "valid": False}
                        else:
                            job.result = processor.process(*job.payload)
                    except Exception as error:
                        traceback.print_exc()
                        job.error = APIError(500, str(error))
                        self.state.set_status("ERROR", str(error))
                        with self.state.lock:
                            self.state.last_result = None
                        break
                    finally:
                        job.done.set()
            except Exception as error:
                traceback.print_exc()
                self.state.set_status("ERROR", str(error))
            finally:
                if processor is not None:
                    processor.close()
                if self.state.snapshot()["status"] != "ERROR":
                    self.state.set_status("STOPPED")

    def close(self):
        self.state.stop.set()
        if self.thread.ident is not None:
            self.thread.join(timeout=15)


class APIHandler(Handler):
    def setup(self):
        super().setup()
        self.connection.settimeout(15)

    def send_json(self, status, value):
        self.send_content(status, json.dumps(value, allow_nan=False).encode(), "application/json")

    def do_GET(self):
        if urlsplit(self.path).path == "/api/pose":
            return self.send_json(200, self.server.dashboard.snapshot()["result"])
        return super().do_GET()

    def do_POST(self):
        path = urlsplit(self.path).path
        if path not in ("/api/frame", "/api/reset"):
            return self.send_json(404, {"error": "Use /api/frame or /api/reset in API mode"})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 <= length <= MAX_REQUEST_BYTES:
                raise APIError(413, "Request exceeds 32 MiB")
            body = self.rfile.read(length)
            if len(body) != length:
                raise ValueError("Incomplete request body")
            if path == "/api/reset":
                payload = None
            else:
                payload = decode_frame(self.headers.get("Content-Type", ""), body)
            result = self.server.runtime.submit(payload)
        except APIError as error:
            return self.send_json(error.status, {"error": str(error)})
        except (ValueError, TypeError, OverflowError, EOFError, OSError, cv2.error) as error:
            return self.send_json(400, {"error": str(error)})
        self.send_json(200, result)


class APIServer(WebServer):
    def __init__(self, address, runtime):
        self.runtime = runtime
        self.dashboard = runtime.state
        # WebServer fixes its handler to the camera UI; choose the upload handler here.
        ThreadingHTTPServer.__init__(self, address, APIHandler)


def run(args):
    runtime = RemoteRuntime(args)
    server = APIServer((args.web_host, args.web_port), runtime)
    runtime.thread.start()
    print(f"WAPR_API http://{args.web_host}:{server.server_port}", flush=True)
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        runtime.close()
        server.server_close()
