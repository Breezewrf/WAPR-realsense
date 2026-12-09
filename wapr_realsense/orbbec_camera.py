"""Orbbec SDK v2 adapter for Gemini 335, producing rectified RGB-D in meters."""

import threading
import time

import cv2
import numpy as np

from .camera import LatestFrameCamera, RGBDFrame


def select_profile(profiles, formats, width, height, fps, *, exact_size):
    """Keep the requested color size/FPS; depth may have a different native size."""
    available = [profiles.get_stream_profile_by_index(i).as_video_stream_profile()
                 for i in range(profiles.get_count())]
    candidates = [p for p in available if p.get_format() in formats and p.get_fps() == fps
                  and (not exact_size or (p.get_width(), p.get_height()) == (width, height))]
    if not candidates:
        choices = ", ".join("%dx%d@%d %s" % (p.get_width(), p.get_height(), p.get_fps(), p.get_format())
                            for p in available)
        raise RuntimeError("No supported %s profile for %dx%d@%d; available: %s" %
                           ("color" if exact_size else "depth", width, height, fps, choices))
    return min(candidates, key=lambda p: (
        abs(p.get_width() - width) + abs(p.get_height() - height), formats.index(p.get_format())))


def color_to_rgb(frame, ob):
    """Decode the color formats exposed by the Gemini 335 SDK profiles."""
    width, height, fmt = frame.get_width(), frame.get_height(), frame.get_format()
    data = np.frombuffer(frame.get_data(), dtype=np.uint8)
    if fmt == ob.OBFormat.MJPG:
        bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Could not decode Orbbec MJPG frame")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    elif fmt == ob.OBFormat.RGB:
        rgb = data.reshape(height, width, 3).copy()
    elif fmt == ob.OBFormat.BGR:
        rgb = cv2.cvtColor(data.reshape(height, width, 3), cv2.COLOR_BGR2RGB)
    elif fmt in (ob.OBFormat.YUYV, ob.OBFormat.UYVY):
        code = cv2.COLOR_YUV2RGB_YUY2 if fmt == ob.OBFormat.YUYV else cv2.COLOR_YUV2RGB_UYVY
        rgb = cv2.cvtColor(data.reshape(height, width, 2), code)
    else:
        raise ValueError("Unsupported Orbbec color format: %s" % fmt)
    if rgb.shape != (height, width, 3):
        raise ValueError("Orbbec color dimensions do not match the stream profile")
    return rgb


def intrinsic_matrix(intrinsic):
    K = np.array([[intrinsic.fx, 0, intrinsic.cx], [0, intrinsic.fy, intrinsic.cy], [0, 0, 1]], np.float32)
    if not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0:
        raise ValueError("Invalid Orbbec camera intrinsics")
    return K


def distortion_coefficients(distortion):
    values = np.array([distortion.k1, distortion.k2, distortion.p1, distortion.p2,
                       distortion.k3, distortion.k4, distortion.k5, distortion.k6], np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Invalid Orbbec distortion coefficients")
    return values


def rectification_maps(color_profile, depth_profile, ob):
    """AlignFilter already rectifies depth; rectify ONLY color onto that pinhole grid.

    Orbbec's default software D2C uses TargetDistortion=false, leaving color raw.
    Applying a common RGB/depth remap here would incorrectly warp depth twice.
    """
    source_K = intrinsic_matrix(color_profile.get_intrinsic())
    K = intrinsic_matrix(depth_profile.get_intrinsic())
    if np.any(distortion_coefficients(depth_profile.get_distortion())):
        raise ValueError("Orbbec aligned depth must be rectified; disable TargetDistortion")
    distortion = color_profile.get_distortion()
    coefficients = distortion_coefficients(distortion)
    size = (depth_profile.get_width(), depth_profile.get_height())
    if not np.any(coefficients) and np.array_equal(source_K, K):
        return K, None
    if np.any(coefficients) and distortion.model not in (
            ob.OBCameraDistortionModel.BROWN_CONRADY, ob.OBCameraDistortionModel.BROWN_CONRADY_K6):
        raise ValueError("Unsupported Orbbec color distortion model: %s" % distortion.model)
    maps = cv2.initUndistortRectifyMap(source_K, coefficients, None, K, size, cv2.CV_32FC1)
    return K, maps


def convert_aligned_frames(color, depth, K, maps, ob, received=None):
    rgb = color_to_rgb(color, ob)
    height, width = depth.get_height(), depth.get_width()
    if rgb.shape[:2] != (height, width):
        raise ValueError("Orbbec aligned depth and color dimensions differ")
    scale_m = float(depth.get_depth_scale()) * 0.001  # SDK scale is millimeters per unit.
    if not np.isfinite(scale_m) or scale_m <= 0:
        raise ValueError("Invalid Orbbec depth scale")
    raw = np.frombuffer(depth.get_data(), dtype=np.uint16).reshape(height, width)
    depth_m = raw.astype(np.float32) * np.float32(scale_m)
    if maps is not None:
        rgb = cv2.remap(rgb, *maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return RGBDFrame(np.ascontiguousarray(rgb), depth_m, K, int(color.get_index()),
                      float(color.get_timestamp_us()) / 1000.0, "orbbec_hardware_clock",
                      time.monotonic() if received is None else received)


class OrbbecCamera(LatestFrameCamera):
    """A synchronized SDK v2 pipeline with only the newest converted frame retained."""

    camera_name = "Orbbec"

    def __enter__(self):
        try:
            import pyorbbecsdk as ob
        except ImportError as error:
            raise RuntimeError("Install Orbbec SDK v2: python -m pip install 'pyorbbecsdk2>=2.1.3,<3'") from error
        self._context = ob.Context()
        devices = self._context.query_devices()
        if devices.get_count() == 0:
            raise RuntimeError("No Orbbec camera found; connect Gemini 335 and check USB 3 / udev permissions")
        device = (devices.get_device_by_serial_number(self.serial) if self.serial
                  else devices.get_device_by_index(0))
        pipeline = ob.Pipeline(device)
        color = select_profile(pipeline.get_stream_profile_list(ob.OBSensorType.COLOR_SENSOR),
                               [ob.OBFormat.RGB, ob.OBFormat.BGR, ob.OBFormat.MJPG,
                                ob.OBFormat.YUYV, ob.OBFormat.UYVY],
                               self.width, self.height, self.fps, exact_size=True)
        depth = select_profile(pipeline.get_stream_profile_list(ob.OBSensorType.DEPTH_SENSOR),
                               [ob.OBFormat.Y16, ob.OBFormat.Z16],
                               self.width, self.height, self.fps, exact_size=False)
        config = ob.Config()
        config.enable_stream(color)
        config.enable_stream(depth)
        config.set_align_mode(ob.OBAlignMode.DISABLE)
        config.set_frame_aggregate_output_mode(ob.OBFrameAggregateOutputMode.FULL_FRAME_REQUIRE)
        pipeline.enable_frame_sync()
        pipeline.start(config)
        self._pipeline = pipeline
        try:
            align = ob.AlignFilter(align_to_stream=ob.OBStreamType.COLOR_STREAM)
            align.set_match_target_resolution(True)
            align.set_config_value("TargetDistortion", 0)
            info = device.get_device_info()
            self.info = {"name": info.get_name(), "serial": info.get_serial_number(),
                         "width": self.width, "height": self.height, "fps": self.fps,
                         "native_depth_width": depth.get_width(), "native_depth_height": depth.get_height(),
                         "alignment": "depth_to_color", "rectified": True,
                         "pose_frame": "color_optical_frame", "depth_unit": "m"}

            def acquire():
                K, maps = None, None
                try:
                    while not self._stop.is_set():
                        frames = pipeline.wait_for_frames(1000)
                        received = time.monotonic()
                        if frames is None:
                            continue
                        aligned = align.process(frames)
                        if aligned is None:
                            continue
                        aligned = aligned.as_frame_set()
                        rgb_frame, depth_frame = aligned.get_color_frame(), aligned.get_depth_frame()
                        if rgb_frame is None or depth_frame is None:
                            continue
                        if K is None:
                            K, maps = rectification_maps(
                                rgb_frame.get_stream_profile().as_video_stream_profile(),
                                depth_frame.get_stream_profile().as_video_stream_profile(), ob)
                            self.info.update(K=K.tolist(), depth_scale_m=float(depth_frame.get_depth_scale()) * .001)
                        frame = convert_aligned_frames(rgb_frame, depth_frame, K, maps, ob, received)
                        with self._condition:
                            self._latest = frame
                            self._condition.notify_all()
                except Exception as error:
                    if not self._stop.is_set():
                        with self._condition:
                            self._error = error
                            self._condition.notify_all()

            self._thread = threading.Thread(target=acquire, name="wapr-orbbec", daemon=True)
            self._thread.start()
            return self
        except BaseException:
            self.close()
            raise
