"""Gemini 335 geometry, acquisition and remote-client contracts without hardware."""

from contextlib import redirect_stdout
import io
import queue
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from wapr_realsense.api import decode_frame
from wapr_realsense.client import create_camera, encode_frame, main
from wapr_realsense.orbbec_camera import (
    OrbbecCamera, color_to_rgb, convert_aligned_frames, rectification_maps, select_profile,
)
from test_realsense_pose import frame


FORMATS = SimpleNamespace(**{name: name for name in ('RGB', 'BGR', 'MJPG', 'YUYV', 'UYVY', 'Y16', 'Z16')})
MODELS = SimpleNamespace(NONE=0, BROWN_CONRADY=3, BROWN_CONRADY_K6=4)


def profile(width=16, height=12, fps=30, fmt='RGB', fx=20, k1=0):
    intrinsic = SimpleNamespace(width=width, height=height, fx=fx, fy=20, cx=8, cy=6)
    distortion = SimpleNamespace(k1=k1, k2=0, k3=0, k4=0, k5=0, k6=0, p1=0, p2=0,
                                 model=MODELS.BROWN_CONRADY_K6 if k1 else MODELS.NONE)
    item = Mock()
    item.get_width.return_value, item.get_height.return_value = width, height
    item.get_fps.return_value, item.get_format.return_value = fps, fmt
    item.get_intrinsic.return_value, item.get_distortion.return_value = intrinsic, distortion
    item.as_video_stream_profile.return_value = item
    return item


def profile_list(*profiles):
    return Mock(get_count=Mock(return_value=len(profiles)),
                get_stream_profile_by_index=Mock(side_effect=lambda index: profiles[index]))


def sdk_frame(data, fmt='RGB', number=7, timestamp_us=123456, scale=.25, stream_profile=None):
    height, width = data.shape[:2]
    stream_profile = stream_profile or profile(width, height, fmt=fmt)
    return Mock(get_width=Mock(return_value=width), get_height=Mock(return_value=height),
                get_format=Mock(return_value=fmt), get_data=Mock(return_value=data),
                get_index=Mock(return_value=number), get_timestamp_us=Mock(return_value=timestamp_us),
                get_depth_scale=Mock(return_value=scale), get_stream_profile=Mock(return_value=stream_profile))


class OrbbecGeometryTests(unittest.TestCase):
    def setUp(self):
        self.sdk = SimpleNamespace(OBFormat=FORMATS, OBCameraDistortionModel=MODELS)

    def test_color_formats_preserve_rgb_channel_order(self):
        rgb = np.full((12, 16, 3), [11, 80, 200], np.uint8)
        np.testing.assert_array_equal(color_to_rgb(sdk_frame(rgb), self.sdk), rgb)
        bgr = rgb[:, :, ::-1].copy()
        np.testing.assert_array_equal(color_to_rgb(sdk_frame(bgr, 'BGR'), self.sdk), rgb)
        encoded = cv2.imencode('.jpg', bgr)[1]
        compressed = sdk_frame(rgb, 'MJPG')
        compressed.get_data.return_value = encoded
        np.testing.assert_allclose(color_to_rgb(compressed, self.sdk), rgb, atol=2)
        for fmt, code, packed in (
                ('YUYV', cv2.COLOR_YUV2RGB_YUY2, [100, 90, 100, 180]),
                ('UYVY', cv2.COLOR_YUV2RGB_UYVY, [90, 100, 180, 100])):
            data = np.tile(np.array(packed, np.uint8), (12, 8)).reshape(12, 16, 2)
            np.testing.assert_array_equal(color_to_rgb(sdk_frame(data, fmt), self.sdk), cv2.cvtColor(data, code))

    def test_only_color_is_rectified_depth_scale_and_sensor_clock_survive_upload(self):
        raw = np.arange(12 * 16, dtype=np.uint16).reshape(12, 16) + 4000
        raw[0, 0] = 0
        rgb = np.zeros((12, 16, 3), np.uint8)
        rgb[:, :, 0] = np.arange(16)
        color_profile, depth_profile = profile(fx=25, k1=.1), profile(fmt='Y16')
        K, maps = rectification_maps(color_profile, depth_profile, self.sdk)
        self.assertIsNotNone(maps)
        converted = convert_aligned_frames(sdk_frame(rgb), sdk_frame(raw, 'Y16'), K, maps, self.sdk)
        expected_depth = raw.astype(np.float32) * .00025
        np.testing.assert_allclose(converted.depth_m, expected_depth)
        np.testing.assert_array_equal(converted.rgb, cv2.remap(rgb, *maps, cv2.INTER_LINEAR))
        self.assertAlmostEqual(converted.timestamp_ms, 123.456)
        self.assertEqual(converted.timestamp_domain, 'orbbec_hardware_clock')
        uploaded, _, _ = decode_frame(*encode_frame(converted))
        np.testing.assert_array_equal(uploaded.depth_m, converted.depth_m)
        np.testing.assert_array_equal(uploaded.K, K)
        self.assertEqual(uploaded.number, 7)
        self.assertEqual(uploaded.timestamp_ms, converted.timestamp_ms)
        raw[:] = 0
        self.assertGreater(converted.depth_m[6, 8], 1)

    def test_rejects_distorted_depth_and_unsupported_color_model(self):
        with self.assertRaisesRegex(ValueError, 'aligned depth'):
            rectification_maps(profile(), profile(k1=.1), self.sdk)
        color = profile(k1=.1)
        color.get_distortion.return_value.model = 99
        with self.assertRaisesRegex(ValueError, 'distortion model'):
            rectification_maps(color, profile(), self.sdk)
        depth = sdk_frame(np.ones((12, 16), np.uint16), 'Y16', scale=0)
        K = np.eye(3, dtype=np.float32)
        with self.assertRaisesRegex(ValueError, 'depth scale'):
            convert_aligned_frames(sdk_frame(np.zeros((12, 16, 3), np.uint8)), depth, K, None, self.sdk)

    def test_color_size_is_exact_depth_can_use_another_native_resolution_at_same_fps(self):
        color = profile(640, 480, fmt='MJPG')
        self.assertIs(select_profile(profile_list(profile(1280, 720), color),
                                     ['RGB', 'MJPG'], 640, 480, 30, exact_size=True), color)
        depth = profile(640, 400, fmt='Y16')
        self.assertIs(select_profile(profile_list(profile(640, 480, fps=15, fmt='Y16'), depth),
                                     ['Y16'], 640, 480, 30, exact_size=False), depth)
        with self.assertRaisesRegex(RuntimeError, 'available:'):
            select_profile(profile_list(color), ['RGB'], 640, 480, 30, exact_size=True)


class OrbbecAcquisitionTests(unittest.TestCase):
    def sdk(self):
        frames = queue.Queue()
        def wait(_):
            try:
                return frames.get(timeout=.01)
            except queue.Empty:
                return None
        pipeline = Mock(wait_for_frames=Mock(side_effect=wait))
        pipeline.get_stream_profile_list.side_effect = [profile_list(profile()), profile_list(profile(fmt='Y16'))]
        devices = Mock(get_count=Mock(return_value=1))
        devices.get_device_by_serial_number.return_value.get_device_info.return_value = Mock(
            get_name=Mock(return_value='Gemini 335'), get_serial_number=Mock(return_value='335-test'))
        align = Mock(process=Mock(side_effect=lambda f: f))
        sdk = SimpleNamespace(OBFormat=FORMATS, OBCameraDistortionModel=MODELS,
                              Context=Mock(return_value=Mock(query_devices=Mock(return_value=devices))),
                              Pipeline=Mock(return_value=pipeline), Config=Mock(), AlignFilter=Mock(return_value=align),
                              OBSensorType=SimpleNamespace(COLOR_SENSOR=1, DEPTH_SENSOR=2),
                              OBAlignMode=SimpleNamespace(DISABLE=0), OBStreamType=SimpleNamespace(COLOR_STREAM=2),
                              OBFrameAggregateOutputMode=SimpleNamespace(FULL_FRAME_REQUIRE=1))
        return sdk, frames, pipeline, devices

    def frameset(self, number):
        color = sdk_frame(np.full((12, 16, 3), [10, 20, 30], np.uint8), number=number)
        depth = sdk_frame(np.full((12, 16), 4000, np.uint16), 'Y16')
        frames = Mock(get_color_frame=Mock(return_value=color), get_depth_frame=Mock(return_value=depth))
        frames.as_frame_set.return_value = frames
        return frames

    def test_serial_sync_latest_frame_and_cleanup(self):
        sdk, frames, pipeline, devices = self.sdk()
        frames.put(self.frameset(1))
        with patch.dict('sys.modules', {'pyorbbecsdk': sdk}):
            with OrbbecCamera(16, 12, 30, '335-test') as camera:
                captured = camera.read()
                self.assertAlmostEqual(captured.depth_m[6, 8], 1)
                self.assertEqual(camera.info['name'], 'Gemini 335')
                self.assertEqual(camera.info['K'], captured.K.tolist())
                frames.put(self.frameset(2))
                second = camera.read(after_number=1)
                self.assertEqual(second.number, 2)
                with self.assertRaises(TimeoutError):
                    camera.read(after_number=2, timeout=.02)
            self.assertFalse(camera._thread.is_alive())
        devices.get_device_by_serial_number.assert_called_once_with('335-test')
        pipeline.enable_frame_sync.assert_called_once()
        pipeline.stop.assert_called_once()
        sdk.AlignFilter.return_value.set_config_value.assert_called_once_with('TargetDistortion', 0)
        sdk.Config.return_value.set_frame_aggregate_output_mode.assert_called_once_with(1)

    def test_setup_failure_stops_started_pipeline_and_missing_sdk_is_clear(self):
        sdk, _, pipeline, _ = self.sdk()
        sdk.AlignFilter.side_effect = RuntimeError('alignment failed')
        with patch.dict('sys.modules', {'pyorbbecsdk': sdk}), self.assertRaisesRegex(RuntimeError, 'alignment failed'):
            with OrbbecCamera(16, 12, 30):
                pass
        pipeline.stop.assert_called_once()
        with patch.dict('sys.modules', {'pyorbbecsdk': None}), self.assertRaisesRegex(RuntimeError, 'pyorbbecsdk2'):
            OrbbecCamera().__enter__()

    def test_acquisition_errors_reach_reader_and_camera_closes(self):
        sdk, _, pipeline, _ = self.sdk()
        pipeline.wait_for_frames.side_effect = RuntimeError('USB disconnected')
        with patch.dict('sys.modules', {'pyorbbecsdk': sdk}):
            with OrbbecCamera(16, 12, 30) as camera:
                with self.assertRaisesRegex(RuntimeError, 'Orbbec acquisition failed: USB disconnected'):
                    camera.read()
        pipeline.stop.assert_called_once()


class ClientCameraTests(unittest.TestCase):
    def test_realsense_stays_available_without_orbbec_sdk(self):
        with patch.dict('sys.modules', {'pyorbbecsdk': None}):
            camera = create_camera('realsense', 640, 480, 30, 'rs-test')
        from wapr_realsense.camera import RealSenseCamera
        self.assertIsInstance(camera, RealSenseCamera)
        self.assertEqual(camera.serial, 'rs-test')
        self.assertIsInstance(create_camera('orbbec', 640, 480, 30), OrbbecCamera)

    def test_cli_selects_orbbec_and_sends_bbox_only_on_first_frame(self):
        first, second = frame(), frame()
        second.number = first.number + 1
        camera = Mock(read=Mock(side_effect=[first, second, KeyboardInterrupt]))
        context = Mock(__enter__=Mock(return_value=camera), __exit__=Mock(return_value=False))
        with patch('wapr_realsense.client.create_camera', return_value=context) as factory, \
                patch('wapr_realsense.client.RemoteTracker') as tracker, redirect_stdout(io.StringIO()):
            tracker.return_value.track.return_value = {'valid': True}
            main(['--url', 'http://server:8000', '--camera', 'orbbec', '--serial', '335-test',
                  '--bbox', '2', '2', '8', '7'])
        factory.assert_called_once_with('orbbec', 640, 480, 30, '335-test')
        calls = tracker.return_value.track.call_args_list
        self.assertIs(calls[0].args[0], first)
        self.assertEqual(calls[0].kwargs, {'bbox': [2, 2, 8, 7], 'reset': True})
        self.assertIs(calls[1].args[0], second)
        self.assertEqual(calls[1].kwargs, {'bbox': None, 'reset': False})
        self.assertEqual(camera.read.call_args_list[1].kwargs, {'after_number': first.number})


try:
    import pyorbbecsdk as real_sdk
except ImportError:
    real_sdk = None


@unittest.skipIf(real_sdk is None, 'Optional Orbbec SDK v2 is not installed')
class RealSDKTests(unittest.TestCase):
    def test_native_alignment_rectification_metric_depth_and_upload_without_device(self):
        ob = real_sdk
        frames = []
        for frame_type, fmt in ((ob.OBFrameType.COLOR_FRAME, ob.OBFormat.RGB),
                                (ob.OBFrameType.DEPTH_FRAME, ob.OBFormat.Y16)):
            native = ob.Frame.create_video_frame(frame_type, fmt, 16, 12)
            stream_profile = native.get_stream_profile().as_video_stream_profile()
            intrinsic = ob.OBCameraIntrinsic()
            intrinsic.width, intrinsic.height = 16, 12
            intrinsic.fx, intrinsic.fy, intrinsic.cx, intrinsic.cy = 20, 20, 8, 6
            stream_profile.set_intrinsic(intrinsic)
            distortion = ob.OBCameraDistortion()
            if frame_type == ob.OBFrameType.COLOR_FRAME:
                distortion.model = ob.OBCameraDistortionModel.BROWN_CONRADY_K6
                distortion.k1 = .08
                data = np.full((12, 16, 3), [10, 20, 30], np.uint8)
            else:
                data = np.full((12, 16), 4000, np.uint16)
                native = native.as_depth_frame()
                native.set_value_scale(.25)
            stream_profile.set_distortion(distortion)
            native.update_data(data.reshape(-1).view(np.uint8))
            ob.Frame.set_frame_device_timestamp_us(native, 123456)
            frames.append(native)
        color, depth = frames
        extrinsic = ob.OBExtrinsic()
        extrinsic.rot, extrinsic.transform = np.eye(3, dtype=np.float32), np.zeros(3, np.float32)
        depth.get_stream_profile().bind_extrinsic_to(color.get_stream_profile(), extrinsic)
        frameset = ob.Frame.create_frame_set()
        frameset.push_frame(color)
        frameset.push_frame(depth)
        align = ob.AlignFilter(align_to_stream=ob.OBStreamType.COLOR_STREAM)
        align.set_match_target_resolution(True)
        align.set_config_value('TargetDistortion', 0)
        aligned = align.process(frameset).as_frame_set()
        color, depth = aligned.get_color_frame(), aligned.get_depth_frame()
        K, maps = rectification_maps(color.get_stream_profile().as_video_stream_profile(),
                                     depth.get_stream_profile().as_video_stream_profile(), ob)
        converted = convert_aligned_frames(color, depth, K, maps, ob)
        self.assertIsNotNone(maps)
        self.assertAlmostEqual(converted.depth_m[6, 8], 1.)
        self.assertEqual(converted.rgb[6, 8].tolist(), [10, 20, 30])
        self.assertEqual(converted.timestamp_ms, 123.456)
        uploaded, _, _ = decode_frame(*encode_frame(converted))
        np.testing.assert_array_equal(uploaded.depth_m, converted.depth_m)
        np.testing.assert_array_equal(uploaded.K, K)


if __name__ == '__main__':
    unittest.main()
