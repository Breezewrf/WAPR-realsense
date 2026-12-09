"""Remote stream lifecycle and real HTTP transport, with pose models substituted."""

from contextlib import redirect_stderr, redirect_stdout
import http.client
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch
from urllib.request import urlopen

import cv2
import numpy as np

from wapr_realsense.api import APIError, APIDashboard, APIServer, PoseProcessor, RemoteRuntime, decode_frame
from wapr_realsense.app import main, parse_args
from wapr_realsense.client import RemoteTracker, encode_frame
from wapr_realsense.kalman import KalmanSettings
from wapr_realsense.recovery import RecoverySettings
from wapr_realsense.tracker import PoseSession
from test_realsense_pose import frame, result


class RemoteFrameTests(unittest.TestCase):
    def test_roundtrip_preserves_metric_depth_calibration_and_sensor_time(self):
        f = frame()
        f.depth_m[0, 0] = 0
        f.depth_m[1, 1] = .123456
        content_type, body = encode_frame(f, bbox=[2, 2, 8, 7], reset=True)
        decoded, bbox, reset = decode_frame(content_type, body)
        np.testing.assert_array_equal(decoded.depth_m, f.depth_m)
        np.testing.assert_array_equal(decoded.K, f.K)
        self.assertEqual((decoded.number, decoded.timestamp_ms, decoded.timestamp_domain),
                         (f.number, f.timestamp_ms, f.timestamp_domain))
        self.assertEqual(bbox, [2, 2, 8, 7])
        self.assertTrue(reset)

    def test_uint16_png_depth_uses_explicit_scale(self):
        content_type, body = encode_frame(frame())
        from email import policy
        from email.parser import BytesParser
        message = BytesParser(policy=policy.default).parsebytes(
            ("Content-Type: " + content_type + "\r\n\r\n").encode() + body)
        parts = {part.get_param("name", header="content-disposition"): part.get_payload(decode=True)
                 for part in message.iter_parts()}
        depth = cv2.imencode(".png", np.full((12, 16), 1234, np.uint16))[1].tobytes()
        body = body.replace(parts["depth"], depth).replace(b'"depth_scale_m": 1.0', b'"depth_scale_m": 0.001')
        decoded, _, _ = decode_frame(content_type, body)
        np.testing.assert_allclose(decoded.depth_m, 1.234)

    def test_bad_input_is_rejected_before_tracking(self):
        content_type, body = encode_frame(frame())
        for invalid in (
                body.replace(b'"depth_scale_m": 1.0', b'"depth_scale_m": -1.0'),
                body.replace(b'"reset": false', b'"reset": 1'),
                body.replace(b'"frame_number": 7', b'"frame_number": -1'),
                body.replace(b'"timestamp_ms": 123.4', b'"timestamp_ms": -1'),
                body.replace(b'"K": [[20.0', b'"K": [[0.0'),
                body.replace(b'name="depth"', b'name="rgb"')):
            with self.subTest(body=invalid[-250:]), self.assertRaises(ValueError):
                decode_frame(content_type, invalid)
        f = frame()
        for bad in (np.nan, -1):
            f.depth_m[0, 0] = bad
            with self.assertRaises(ValueError):
                decode_frame(*encode_frame(f))
        with self.assertRaisesRegex(ValueError, "bbox"):
            decode_frame(*encode_frame(frame(), bbox=[0, 0, 100, 100]))

    def test_api_dispatch_never_enters_camera_or_camera_web_runner(self):
        with patch("wapr_realsense.api.run") as run, patch("wapr_realsense.web.run") as web, \
                patch("wapr_realsense.camera.RealSenseCamera") as camera:
            main(["--api", "--web"])
        run.assert_called_once()
        web.assert_not_called()
        camera.assert_not_called()
        for option in (["--replay", "."], ["--check-camera"], ["--web-demo"], ["--bbox", "0", "0", "5", "5"]):
            with self.subTest(option=option), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(["--api"] + option)


class RemoteLifecycleTests(unittest.TestCase):
    def make_processor(self, folder, *, auto=False, recovery=False):
        args = parse_args(["--api", "--init", "auto" if auto else "roi", "--output", folder])
        state = APIDashboard()
        state.set_status("INITIALIZED")
        estimator = Mock(device=None)
        estimator.estimate_one_category_one_instance.return_value = result()
        good = result()
        good["hypothesis"] = "sapr_center"
        tracking = Mock(return_value=[good])
        initializer = Mock(return_value=good) if auto else None
        session = PoseSession(estimator, object(), .5, track_function=tracking, initializer=initializer,
                              detect_interval=.00001, kalman_settings=KalmanSettings(activate=True),
                              recovery_settings=RecoverySettings(activate=recovery, confirm_frames=1))
        processor = PoseProcessor.__new__(PoseProcessor)
        processor.args, processor.state, processor.session = args, state, session
        processor.mesh = Mock(bounds=np.array([[-.1, -.1, -.1], [.1, .1, .1]]), extents=np.ones(3) * .2)
        from wapr_realsense.output import PoseWriter
        from wapr.timing import TrackingTiming
        processor.writer = PoseWriter(folder)
        processor.timing = TrackingTiming(5)
        processor.previous = processor.last_frame = None
        return processor, estimator, tracking, initializer

    def next_frame(self, number):
        f = frame()
        f.number, f.timestamp_ms = number, number * 100.
        return f

    def test_single_session_roi_then_tracking_loss_and_new_bbox(self):
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            processor, estimator, tracking, _ = self.make_processor(folder)
            self.assertEqual(processor.process(self.next_frame(1), [2, 2, 8, 7], False)["status"], "initialized_roi")
            record = processor.process(self.next_frame(2), None, False)
            self.assertEqual(record["status"], "tracking")
            self.assertEqual(record["pose_convention"], "object_to_camera")
            self.assertEqual(record["translation_unit"], "m")
            self.assertIsNotNone(processor.state.image)
            self.assertEqual(processor.state.snapshot()["result"]["frame_number"], 2)
            tracking.return_value = []
            record = processor.process(self.next_frame(3), None, False)
            self.assertFalse(record["valid"])
            self.assertIsNone(record["pose_4x4"])
            self.assertEqual(processor.process(self.next_frame(4), None, False)["status"], "waiting_roi")
            self.assertEqual(processor.process(self.next_frame(5), [2, 2, 8, 7], False)["status"], "initialized_roi")
            self.assertEqual(estimator.estimate_one_category_one_instance.call_count, 2)
            self.assertEqual(tracking.call_count, 2)
            processor.reset()
            self.assertFalse(json.loads((Path(folder) / "latest.json").read_text())["valid"])
            processor.close()

    def test_auto_recovers_on_following_frame_and_preserves_sensor_clock(self):
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            processor, _, tracking, initializer = self.make_processor(folder, auto=True, recovery=True)
            processor.process(self.next_frame(1), None, False)
            self.assertAlmostEqual(processor.session.motion.timestamp, .1)
            tracking.return_value = []
            self.assertEqual(processor.process(self.next_frame(2), None, False)["status"], "recovering")
            good = result()
            good["hypothesis"] = "sapr_center"
            tracking.return_value = [good]
            self.assertEqual(processor.process(self.next_frame(3), None, False)["status"], "tracking")
            self.assertEqual(initializer.call_count, 1)
            processor.session.recovery = RecoverySettings()
            tracking.return_value = []
            self.assertEqual(processor.process(self.next_frame(4), None, False)["status"], "lost")
            self.assertEqual(processor.process(self.next_frame(5), None, False)["status"], "initialized_auto")
            self.assertEqual(initializer.call_count, 2)
            processor.close()

    def test_explicit_reset_source_restart_and_calibration_change_reinitialize(self):
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            processor, _, tracking, initializer = self.make_processor(folder, auto=True)
            processor.process(self.next_frame(1), None, False)
            processor.process(self.next_frame(2), None, False)
            processor.process(self.next_frame(3), None, True)
            processor.process(self.next_frame(1), None, False)
            calibrated = self.next_frame(2)
            calibrated.K[0, 0] += 1
            processor.process(calibrated, None, False)
            self.assertEqual(initializer.call_count, 4)
            self.assertEqual(tracking.call_count, 1)
            processor.close()


class RemoteHTTPTests(unittest.TestCase):
    def test_http_client_frames_reset_latest_pose_and_web_preview(self):
        created = []
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        case = RemoteLifecycleTests()

        def factory(args, state):
            processor, _, _, initializer = case.make_processor(folder.name, auto=True)
            processor.state = state
            created.append((threading.get_ident(), processor, initializer))
            return processor

        runtime = RemoteRuntime(parse_args(["--api"]), processor_factory=factory)
        server = APIServer(("127.0.0.1", 0), runtime)
        http_thread = threading.Thread(target=server.serve_forever, daemon=True)
        http_thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.addCleanup(runtime.close)
        runtime.thread.start()
        client = RemoteTracker("http://127.0.0.1:%d" % server.server_port, timeout=5)
        with redirect_stdout(io.StringIO()):
            client.wait_ready(timeout=5)
            first = client.track(case.next_frame(1), reset=True)
            second = client.track(case.next_frame(2))
            self.assertEqual((first["status"], second["status"]), ("initialized_auto", "tracking"))
            self.assertEqual(client.request("/api/pose")["frame_number"], 2)
            state = client.request("/api/status")
            self.assertTrue(state["api"])
            self.assertFalse(state["can_change_mode"])
            self.assertEqual(state["result"], second)
            with urlopen(client.url + "/api/frame.jpg") as response:
                self.assertEqual(response.headers["Content-Type"], "image/jpeg")
                self.assertIsNotNone(cv2.imdecode(np.frombuffer(response.read(), np.uint8), cv2.IMREAD_COLOR))
            for path in ("/", "/app.js", "/style.css"):
                with urlopen(client.url + path) as response:
                    self.assertEqual(response.status, 200)
            self.assertEqual(client.reset()["status"], "reset")
            self.assertIsNone(client.request("/api/pose"))
            self.assertFalse(client.request("/api/status")["has_frame"])
            self.assertFalse(json.loads((Path(folder.name) / "latest.json").read_text())["valid"])
            self.assertEqual(client.track(case.next_frame(3))["status"], "initialized_auto")
        self.assertNotEqual(created[0][0], threading.get_ident())
        self.assertEqual(created[0][2].call_count, 2)
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        self.addCleanup(connection.close)
        connection.request("POST", "/api/frame", b"bad", {"Content-Type": "application/json"})
        response = connection.getresponse()
        self.assertEqual(response.status, 400)
        response.read()
        connection.request("POST", "/api/detect", b"{}", {"Content-Type": "application/json"})
        self.assertEqual(connection.getresponse().status, 404)

    def test_busy_and_startup_do_not_queue_frames(self):
        runtime = RemoteRuntime(parse_args(["--api"]))
        with self.assertRaises(APIError) as error:
            runtime.submit(None)
        self.assertEqual(error.exception.status, 503)
        runtime.state.set_status("INITIALIZED")
        runtime.admission.acquire()
        try:
            with self.assertRaises(APIError) as error:
                runtime.submit(None)
            self.assertEqual(error.exception.status, 409)
            self.assertTrue(runtime.jobs.empty())
        finally:
            runtime.admission.release()


if __name__ == "__main__":
    unittest.main()
