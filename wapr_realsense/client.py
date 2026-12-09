"""Remote RGB-D tracking client; does not import CUDA or pose models."""

import argparse
import io
import json
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import uuid

import cv2
import numpy as np

from .camera import RealSenseCamera


def create_camera(kind, width, height, fps, serial=None):
    if kind == "realsense":
        return RealSenseCamera(width, height, fps, serial)
    if kind == "orbbec":
        from .orbbec_camera import OrbbecCamera
        return OrbbecCamera(width, height, fps, serial)
    raise ValueError("Unknown camera: %s" % kind)


def encode_frame(frame, bbox=None, reset=False):
    """Encode RGB as JPEG and lossless float32 meter depth as NPY."""
    ok, rgb = cv2.imencode(".jpg", cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("Could not encode RGB frame")
    depth = io.BytesIO()
    np.save(depth, np.asarray(frame.depth_m, dtype=np.float32), allow_pickle=False)
    metadata = {"K": frame.K.tolist(), "depth_scale_m": 1.0,
                "frame_number": int(frame.number), "timestamp_ms": float(frame.timestamp_ms),
                "timestamp_domain": frame.timestamp_domain, "reset": reset}
    if bbox is not None:
        metadata["bbox"] = list(bbox)
    boundary = "wapr-" + uuid.uuid4().hex
    body = bytearray()
    for name, filename, mime, data in (
            ("rgb", "rgb.jpg", "image/jpeg", rgb.tobytes()),
            ("depth", "depth.npy", "application/octet-stream", depth.getvalue()),
            ("metadata", None, "application/json", json.dumps(metadata, allow_nan=False).encode())):
        body.extend(("--" + boundary + "\r\nContent-Disposition: form-data; name=\"" + name + "\"").encode())
        if filename:
            body.extend(("; filename=\"" + filename + "\"").encode())
        body.extend(("\r\nContent-Type: " + mime + "\r\n\r\n").encode())
        body.extend(data)
        body.extend(b"\r\n")
    body.extend(("--" + boundary + "--\r\n").encode())
    return "multipart/form-data; boundary=" + boundary, bytes(body)


class RemoteTracker:
    """Call track sequentially; the server retains the pose between calls."""

    def __init__(self, url, timeout=120):
        self.url = url.rstrip("/")
        self.timeout = timeout

    def request(self, path, data=None, content_type="application/json"):
        request = Request(self.url + path, data=data, headers={"Content-Type": content_type})
        try:
            with urlopen(request, timeout=self.timeout) as response:
                return json.load(response)
        except HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            raise RuntimeError("Remote tracker HTTP %s: %s" % (error.code, detail)) from error

    def wait_ready(self, timeout=300):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            state = self.request("/api/status")
            if not state.get("api"):
                raise RuntimeError("Server must be launched with --api")
            if state["status"] in ("ERROR", "STOPPED"):
                raise RuntimeError(state.get("error") or "Remote inference stopped")
            if state["status"] != "WARMUP":
                return state
            time.sleep(0.2)
        raise TimeoutError("Remote tracker did not become ready")

    def track(self, frame, bbox=None, reset=False):
        content_type, body = encode_frame(frame, bbox, reset)
        return self.request("/api/frame", body, content_type)

    def reset(self):
        return self.request("/api/reset", b"{}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="Server URL, e.g. http://192.168.1.10:8000")
    parser.add_argument("--camera", choices=("realsense", "orbbec"), default="realsense",
                        help="RGB-D source: RealSense (default) or Orbbec Gemini 335")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--serial")
    parser.add_argument("--bbox", type=int, nargs=4, metavar=("X", "Y", "W", "H"),
                        help="First-frame ROI when the server uses --init roi")
    parser.add_argument("--timeout", type=float, default=120, help="HTTP timeout, including cold first-frame inference")
    args = parser.parse_args(argv)
    client = RemoteTracker(args.url, args.timeout)
    client.wait_ready()
    try:
        with create_camera(args.camera, args.width, args.height, args.fps, args.serial) as camera:
            number, first = None, True
            while True:
                frame = camera.read(after_number=number)
                number = frame.number
                result = client.track(frame, bbox=args.bbox if first else None, reset=first)
                first = False
                print(json.dumps(result, allow_nan=False), flush=True)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
