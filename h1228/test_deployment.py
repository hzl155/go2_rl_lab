"""In-memory integration checks. Never initialize DDS or a physical camera."""
import time
import csv
import json
import tempfile
from pathlib import Path
import run_logs
import unittest
from unittest.mock import Mock, patch

if __name__ == "__main__":
    from runtime_lock import acquire
    _runtime_lock = acquire()

import numpy as np
from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowState_

from deploy_go2 import DRController, configuration, sdk, stick_command
from depth_camera import DepthCamera, validate, crop_index
from adapter import sample_rectified


class DeploymentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctrl = DRController(configuration(), Mock())
        cls.addClassCleanup(cls.ctrl.policy.close)

    def setUp(self):
        ctrl = self.ctrl
        ctrl.stop_event.clear()
        ctrl.fault = ctrl.state = ctrl.plan = None
        ctrl.tick_clock = sdk.TickClock()
        ctrl.late = ctrl.policy_steps = ctrl.max_input_age_ms = 0
        ctrl.camera.read.side_effect = lambda: (time.monotonic(), np.ones((18,32), np.float32))
        ctrl.phase = "SHADOW"
        ctrl.seed_policy_history()
        self.msg = unitree_go_msg_dds__LowState_()
        self.msg.imu_state.quaternion = [1., 0., 0., 0.]
        for i, idx in enumerate(ctrl.config.joint2motor_idx):
            self.msg.motor_state[idx].q = float(ctrl.config.default_angles[i])
            self.msg.motor_state[idx].mode = 1

    def test_velocity_command_limits(self):
        ctrl = self.ctrl
        ctrl.LowStateHandler(self.msg)
        remote = ctrl.state.remote
        c = ctrl.config
        remote.ly, remote.lx, remote.rx = 1., -1., 1.
        ctrl.command = stick_command(remote, c)
        np.testing.assert_allclose(ctrl.command, [1., 1., -1.])
        np.testing.assert_allclose(ctrl.make_observation(ctrl.state)[6:9], [.5, 1., -1.])
        remote.ly, remote.lx, remote.rx = -1., 1., -1.
        np.testing.assert_allclose(stick_command(remote, c), [-1., -1., 1.])
        remote.ly, remote.lx, remote.rx = .04, 0., 0.
        np.testing.assert_array_equal(stick_command(remote, c), [0., 0., 0.])
        np.testing.assert_allclose(c.command_slew, [1., 1., 1.])

    def test_logs_are_separate_and_capture_errors(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(run_logs, "LOG_ROOT", Path(tmp)):
            with run_logs.session("check") as first:
                print("first session")
            with self.assertRaisesRegex(RuntimeError, "example fault"):
                with run_logs.session("check") as second:
                    raise RuntimeError("example fault")
            self.assertNotEqual(first, second)
            self.assertIn("first session", (first / "run.log").read_text())
            self.assertIn("RuntimeError: example fault", (second / "run.log").read_text())

    def test_policy_csv_and_summary(self):
        ctrl = self.ctrl
        with tempfile.TemporaryDirectory() as tmp, patch.object(ctrl, "policy_log"), \
                patch.object(ctrl, "status_path", Path(tmp) / "status.json"):
            with run_logs.PolicyLog(Path(tmp), ctrl.config.joint_names) as ctrl.policy_log:
                ctrl.LowStateHandler(self.msg)
                with patch.object(ctrl, "infer", return_value=ctrl.config.default_angles):
                    self.assertIsNotNone(ctrl.policy_step())
                with patch("deploy_go2.time") as clock:
                    clock.monotonic.return_value = ctrl.state.received + .025
                    self.assertIsNone(ctrl.policy_step())
                ctrl.shutdown()
            with (Path(tmp) / "policy.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([r["result"] for r in rows], ["ok", "expired_before"])
            self.assertNotIn(None, rows[0])
            self.assertAlmostEqual(float(rows[0]["FL_hip_joint_target_rad"]), .1)
            self.assertEqual(rows[1]["FL_hip_joint_target_rad"], "")
            status = json.loads(ctrl.status_path.read_text())
            self.assertEqual(status["phase"], "STOPPED")
            self.assertEqual(status["published"], 0)

    def test_shadow(self):
        with patch.object(sdk, "ChannelPublisher") as publisher:
            self.ctrl.LowStateHandler(self.msg)
            self.ctrl.run(False, .001)
            publisher.assert_not_called()
        np.testing.assert_array_equal(self.ctrl.state.q, self.ctrl.config.default_angles)
        self.assertTrue(self.ctrl.plan[4])
        self.assertEqual(self.ctrl.published, 0)

    def test_folded_start_and_transition(self):
        ctrl = self.ctrl
        c = ctrl.config
        self.msg.motor_state[c.joint2motor_idx[2]].q = float(c.joint_min[2] - .25)
        self.msg.motor_state[c.joint2motor_idx[4]].q = float(c.joint_max[4] + .25)
        ctrl.LowStateHandler(self.msg)
        ctrl.status("WAIT_START")
        with patch.object(sdk, "ChannelPublisher"), patch.object(sdk.threading, "Thread"), \
                patch.object(ctrl, "publisher"), patch.object(ctrl, "writer"):
            state = ctrl.activate_writer(ctrl.snapshot())
            np.testing.assert_array_equal(ctrl.plan[0], state.q)
            self.assertFalse(ctrl.plan[4])
            with patch.object(sdk, "time") as clock, patch.object(sdk, "DeadlineRate"), \
                    patch.object(ctrl, "snapshot", return_value=state), \
                    patch.object(ctrl, "set_plan", wraps=ctrl.set_plan) as plans:
                # status(), start time, midpoint, endpoint
                clock.monotonic.side_effect = [0., 0., c.stand_duration / 2, c.stand_duration]
                clock.monotonic.return_value = 0.
                sdk.DeadlineRate.return_value.wait.return_value = 0
                ctrl.move_to_default_pos(state.q)
                np.testing.assert_allclose(plans.call_args_list[0][0][0], (state.q+c.default_angles)/2)
                np.testing.assert_array_equal(ctrl.plan[0], c.default_angles)
            with self.assertRaises(sdk.ControllerFault):
                ctrl.set_plan(state.q - 1., c.stand_kps, c.stand_kds, allow_folded=True)
            ctrl.status("POLICY")
            with self.assertRaises(sdk.ControllerFault):
                ctrl.set_plan(state.q, c.kps, c.kds, torque_pd=True)

    def test_start_rejects_invalid_feedback(self):
        ctrl = self.ctrl
        ctrl.status("WAIT_START")
        for invalid in (np.zeros(11), np.full(12, np.nan), np.full(12, np.inf)):
            with self.assertRaises(sdk.ControllerFault):
                ctrl.set_plan(invalid, ctrl.config.stand_kps, ctrl.config.stand_kds, allow_folded=True)
        self.assertIsNone(ctrl.plan)

    def test_camera_index_matches_model_adapter(self):
        intrinsics = (425.852, 425.852, 421.513, 243.558)
        raw = np.arange(480*848, dtype=np.uint16).reshape(480, 848)
        indexes = crop_index(raw.shape, intrinsics)
        actual = raw.ravel()[indexes].astype(np.float32)*.001
        np.testing.assert_array_equal(actual, sample_rectified(raw, *intrinsics, .001))

    def test_policy_affinity_restored_on_fault(self):
        from deploy_go2 import policy_timing
        with patch.object(self.ctrl.config, "policy_cpu", 3, create=True), \
                patch("deploy_go2.os.sched_getaffinity", return_value={0, 1, 2}), \
                patch("deploy_go2.os.sched_setaffinity") as set_cpu:
            with self.assertRaises(sdk.ControllerFault):
                with policy_timing(self.ctrl.config):
                    set_cpu.assert_called_with(0, {3})
                    raise sdk.ControllerFault("stop")
            set_cpu.assert_called_with(0, {0, 1, 2})

    def test_writer_accepts_target_before_80ms_with_fresh_feedback(self):
        ctrl = self.ctrl
        c = ctrl.config
        self.assertEqual(c.command_timeout, .080)
        self.assertEqual(ctrl.policy.command_timeout, c.command_timeout)
        self.assertEqual(c.torque_state_timeout, c.state_timeout)
        self.assertEqual(c.policy_input_timeout, .020)
        self.assertEqual(c.state_timeout, .050)
        ctrl.LowStateHandler(self.msg)
        ctrl.set_plan(c.default_angles, c.kps, c.kds, torque_pd=True)
        now = ctrl.state.received
        for age in (.06076, .079):
            with self.subTest(age=age):
                ctrl.stop_event.clear()
                ctrl.plan = (*ctrl.plan[:3], now - age, True)
                ctrl.phase = "POLICY"
                with patch.object(sdk.time, "monotonic", return_value=now), \
                        patch.object(c, "damping_duration", 0.), \
                        patch.object(ctrl, "_write", side_effect=lambda *args: ctrl.stop_event.set()) as write:
                    ctrl._publish_loop()
                self.assertIsNone(ctrl.fault)
                self.assertEqual(write.call_count, 1)
                self.assertEqual(write.call_args.args[1], "POLICY")

    def _run_writer_with_feedback_age(self, age):
        ctrl = self.ctrl
        c = ctrl.config
        ctrl.LowStateHandler(self.msg)
        ctrl.set_plan(c.default_angles, c.kps, c.kds, torque_pd=True)
        ctrl.phase = "POLICY"
        now = ctrl.state.received + age
        with patch.object(sdk.time, "monotonic", return_value=now), \
                patch.object(c, "damping_duration", 0.), \
                patch.object(ctrl, "_write", side_effect=lambda *args: ctrl.stop_event.set()) as write:
            ctrl._publish_loop()
        return write

    def test_writer_36ms_feedback_uses_shared_deadline(self):
        write = self._run_writer_with_feedback_age(.0364)
        self.assertIsNone(self.ctrl.fault)
        write.assert_called_once()
        self.assertEqual(write.call_args.args[1], "POLICY")

    def test_writer_rejects_feedback_beyond_50ms(self):
        write = self._run_writer_with_feedback_age(.051)
        self.assertIn("state missing or robot tick stalled", self.ctrl.fault)
        write.assert_not_called()

    def test_writer_watchdog_still_rejects_expired_plan(self):
        ctrl = self.ctrl
        c = ctrl.config
        ctrl.LowStateHandler(self.msg)
        ctrl.set_plan(c.default_angles, c.kps, c.kds, torque_pd=True)
        ctrl.plan = (*ctrl.plan[:3], time.monotonic() - .081, True)
        with patch.object(c, "damping_duration", .003), patch.object(ctrl, "_write") as write:
            ctrl._publish_loop()
        self.assertIn("command watchdog expired", ctrl.fault)
        self.assertTrue(write.called)
        self.assertTrue(all(call.args[1] == "DAMPING" for call in write.call_args_list))

    def test_sparse_depth_replay(self):
        # Reproduce valid counts from the last run using synthetic distances.
        camera = DepthCamera(None)
        obs = np.zeros(45, np.float32)
        obs[5] = -1
        with self.assertLogs("go2", level="WARNING") as messages:
            for number, count in enumerate((576, 244, 110, 12, 4, 1)):
                z = np.zeros((18, 32), np.float32)
                z.flat[:count] = 1.
                camera.store_frame(time.monotonic(), z, None, number)
                sample = camera.read()
                validate(sample, time.monotonic())
                self.assertIs(sample[1], z)
                result = self.ctrl.infer(obs, sample[1])
                self.assertTrue(np.isfinite(result).all())
        self.assertIn("42.36%", messages.output[0])

    def test_zero_coverage_and_bad_shape_still_stop(self):
        camera = DepthCamera(None)
        with self.assertLogs("go2", level="WARNING"):
            camera.store_frame(time.monotonic(), np.zeros((18, 32)), None, 1)
        with self.assertRaisesRegex(RuntimeError, "No valid depth"):
            camera.read()
        with self.assertRaisesRegex(RuntimeError, "shape"):
            validate((1., np.ones((32, 18))), 1.)

    def test_only_diagnostic_camera_can_show_invalid_crop(self):
        camera = DepthCamera(None)
        camera.latest = ((time.monotonic(), np.zeros((18, 32), np.float32)), False)
        with self.assertRaisesRegex(RuntimeError, "No valid depth"):
            camera.read()
        camera.diagnostic = True
        self.assertEqual(camera.read()[1].sum(), 0.)
        camera.latest = ((time.monotonic() - .2, camera.latest[0][1]), False)
        with self.assertRaisesRegex(RuntimeError, "expired"):
            camera.read()

    def test_video_copies_frame_and_captures_bad_crop(self):
        from camera_video import CameraVideo
        video = CameraVideo(Path("."))
        raw = np.ones((8, 8), np.uint16)
        video.submit(raw, 1., 1)
        raw.fill(0)
        video.submit(raw, 1.016, 2, valid=False)
        self.assertEqual(video.frames.get_nowait()[0].sum(), 64)
        self.assertEqual(video.frames.get_nowait()[2], 2)

    def test_depth_guard(self):
        for stamp, z in [(0., np.ones((18,32))), (1., np.zeros((18,32))),
                         (1., np.full((18,32), np.nan))]:
            with self.assertRaises(RuntimeError):
                validate((stamp, z), 1.)

    def test_camera_loss(self):
        self.ctrl.LowStateHandler(self.msg)
        self.ctrl.phase = "POLICY"
        self.ctrl.camera.read.side_effect = RuntimeError("disconnect")
        with self.assertRaisesRegex(RuntimeError, "disconnect"):
            self.ctrl.policy_step()
        self.assertIsNone(self.ctrl.plan)

    def test_backlogged_state_replaced_before_inference(self):
        from dataclasses import replace
        ctrl = self.ctrl
        ctrl.LowStateHandler(self.msg)
        fresh = ctrl.state
        old = replace(fresh, tick=10, sample_time=fresh.received - .0126)
        with patch.object(ctrl, "snapshot", side_effect=[old, old, fresh]), \
                patch.object(ctrl._fresh_state, "wait") as wait:
            self.assertIs(ctrl.policy_state(), fresh)
            self.assertLessEqual(wait.call_args.args[0], .004)
        self.assertFalse(ctrl._waiting_for_state)

    def test_expired_result_then_recovery(self):
        ctrl = self.ctrl
        c = ctrl.config
        ctrl.phase = "POLICY"
        ctrl.LowStateHandler(self.msg)
        ctrl.set_plan(c.default_angles, c.kps, c.kds, torque_pd=True)
        previous = ctrl.plan
        start = ctrl.state.received
        ctrl.camera.read.side_effect = lambda: (start, np.ones((18, 32), np.float32))
        def slow_step(*args):
            ctrl.action = np.ones(12, np.float32)
            clock.monotonic.return_value = start + .0279
            return c.default_angles + .25
        with patch("deploy_go2.time") as clock, patch.object(ctrl, "infer", slow_step):
            clock.monotonic.return_value = start
            self.assertIsNone(ctrl.policy_step())
        self.assertIs(ctrl.plan, previous)
        np.testing.assert_array_equal(ctrl.action, np.zeros(12))
        self.assertEqual(ctrl.late, 1)
        self.assertFalse(ctrl.stop_event.is_set())
        self.msg.tick += 1
        ctrl.LowStateHandler(self.msg)
        with patch.object(ctrl, "infer", return_value=c.default_angles):
            self.assertIsNotNone(ctrl.policy_step())
        self.assertIsNot(ctrl.plan, previous)
        self.assertEqual(ctrl.policy_steps, 1)

    def test_expired_before_inference(self):
        ctrl = self.ctrl
        ctrl.phase = "POLICY"
        ctrl.LowStateHandler(self.msg)
        with patch("deploy_go2.time") as clock, patch.object(ctrl, "infer") as infer:
            clock.monotonic.return_value = ctrl.state.received + .022
            self.assertIsNone(ctrl.policy_step())
            infer.assert_not_called()
        self.assertIsNone(ctrl.plan)

    def test_arming_keeps_stand_pd_and_requires_consecutive_results(self):
        ctrl = self.ctrl
        ctrl.LowStateHandler(self.msg)
        good = (8., 12.)
        trials = [good, good, None] + [good]*5
        with patch.object(ctrl, "snapshot", return_value=ctrl.state), \
                patch.object(ctrl, "policy_step", side_effect=trials) as step, \
                patch.object(sdk, "DeadlineRate") as rate:
            rate.return_value.wait.return_value = 0
            self.assertTrue(ctrl.arm_policy())
            self.assertEqual(step.call_count, len(trials))
        self.assertFalse(ctrl.plan[4])
        np.testing.assert_array_equal(ctrl.plan[1], ctrl.config.stand_kps)

    def test_arming_timeout_stays_in_position_pd(self):
        ctrl = self.ctrl
        with patch("deploy_go2.time") as clock, patch.object(ctrl, "policy_step", return_value=None), \
                patch.object(sdk, "DeadlineRate"):
            clock.monotonic.side_effect = [0., 0., 0., 1.01]
            self.assertFalse(ctrl.arm_policy())
        self.assertFalse(ctrl.plan[4])
        self.assertFalse(ctrl.stop_event.is_set())

    def test_trial_does_not_apply_torque(self):
        ctrl = self.ctrl
        ctrl.phase = "ARMING"
        ctrl.LowStateHandler(self.msg)
        with patch.object(ctrl, "infer", return_value=ctrl.config.default_angles):
            self.assertIsNotNone(ctrl.policy_step())
        self.assertIsNone(ctrl.plan)

    def test_cached_depth_still_checks_age_and_coverage(self):
        camera = DepthCamera(None)
        z = np.ones((18, 32), np.float32)
        camera.latest = ((time.monotonic() - .1, z), True)
        with self.assertRaisesRegex(RuntimeError, "expired"):
            camera.read()
        camera.latest = ((time.monotonic(), z), False)
        with self.assertRaisesRegex(RuntimeError, "No valid depth"):
            camera.read()

    def test_stop(self):
        self.msg.wireless_remote[3] = 2
        self.ctrl.LowStateHandler(self.msg)
        with self.assertRaises(sdk.StopRequested):
            self.ctrl.snapshot()

    def test_quaternion(self):
        self.msg.imu_state.quaternion[0] = .8
        self.ctrl.LowStateHandler(self.msg)
        with self.assertRaises(sdk.ControllerFault):
            self.ctrl.snapshot()

    def test_active_mode(self):
        self.ctrl.mode_client = Mock()
        self.ctrl.mode_client.CheckMode.return_value = (0, {"name":"mcf"})
        with patch.object(sdk, "ChannelPublisher") as publisher:
            with self.assertRaises(sdk.ControllerFault):
                self.ctrl.run(True, .001)
            publisher.assert_not_called()

    def test_torque_limit(self):
        self.ctrl.LowStateHandler(self.msg)
        c = self.ctrl.config
        tau = self.ctrl._compute_torque(c.default_angles + 10, c.kps, c.kds, self.ctrl.state)
        np.testing.assert_allclose(tau, c.torque_limits)


if __name__ == "__main__":
    unittest.main()
