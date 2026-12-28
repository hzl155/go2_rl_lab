"""DR V1 Go2. Default robot mode is receive-only, with live shadow inference."""
import argparse
import fcntl
import logging
import gc
import os
from contextlib import contextmanager, ExitStack
from pathlib import Path
import signal
import socket
import sys
import time
from time import perf_counter
import threading

if __name__ == "__main__":
    from runtime_lock import acquire
    _runtime_lock = acquire()

import numpy as np
from policy_worker import PolicyWorker

import adapter
from run_logs import PolicyLog, session
from depth_camera import DepthCamera, validate

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "go2_sim2real_deploy1216/deploy/deploy_real"))
import deploy_real_go2 as sdk


def configuration():
    c = sdk.Config(ROOT / "deployment.yaml")
    if (Path(c.policy_path).resolve() != ROOT / "policy.pt" or c.joint_names != adapter.JOINTS
            or not np.array_equal(c.default_angles, adapter.Q0)
            or c.command_calibration or c.idle_symmetry
            or c.control_dt != adapter.CFG["deployment_model"]["control_dt"]
            or not np.array_equal(c.command_scale, adapter.CFG["command_scale"])
            or any(getattr(c, "obs_scales_" + key) != adapter.CFG[key + "_scale"]
                   for key in ("ang_vel", "dof_pos", "dof_vel"))
            or c.action_scale != adapter.CFG["action_scale"]):
        raise ValueError("Controller settings do not match DR V1")
    if not np.isfinite(c.max_reverse_speed) or c.max_reverse_speed < 0:
        raise ValueError("Invalid reverse speed limit")
    return c


def stick_command(remote, c):
    raw = np.array([remote.ly, -remote.lx, -remote.rx], np.float32)
    mag = np.maximum(0, np.abs(raw) - c.remote_deadzone) / (1 - c.remote_deadzone)
    requested = np.sign(raw) * mag * c.max_command
    if raw[0] < 0:
        requested[0] = -mag[0] * c.max_reverse_speed
    return requested


def configure_timing(c):
    sdk.configure_timing(c)
    sdk.LOG.info("Target watchdog %.0f ms, policy input %.0f ms, torque feedback %.0f ms",
                 c.command_timeout*1000, c.policy_input_timeout*1000, c.torque_state_timeout*1000)
    c.policy_cpu = None
    try:
        allowed = os.sched_getaffinity(0)
        if len(allowed) >= 4:
            cpu = max(allowed)
            # Camera, DDS, writer and CSV threads inherit the I/O set.
            os.sched_setaffinity(0, allowed - {cpu})
            c.policy_cpu = cpu
            sdk.LOG.info("Policy CPU %d, I/O CPUs %s", cpu, sorted(allowed - {cpu}))
    except (AttributeError, OSError) as exc:
        sdk.LOG.warning("Keeping inherited CPU scheduling: %s", exc)


@contextmanager
def policy_timing(c):
    # Enter after starting the writer, so only the inference thread moves.
    previous = None
    if getattr(c, "policy_cpu", None) is not None:
        try:
            previous = os.sched_getaffinity(0)
            os.sched_setaffinity(0, {c.policy_cpu})
        except OSError as exc:
            previous = None
            sdk.LOG.warning("Policy CPU affinity unavailable: %s", exc)
    thresholds = gc.get_threshold()
    try:
        # Defer expensive full-heap scans, retaining short-lived cycle collection.
        gc.set_threshold(thresholds[0], thresholds[1], 1000000)
        yield
    finally:
        gc.set_threshold(*thresholds)
        if previous is not None:
            os.sched_setaffinity(0, previous)


class DRController(sdk.Controller):
    def __init__(self, config, camera):
        self.camera = camera
        self.late = 0
        self.max_plan_gap_ms = 0.
        self.refreshes = 0
        self._fresh_state = threading.Event()
        self._waiting_for_state = False
        self.watchdog_gap_ms = None
        self.policy_log = None
        worker = PolicyWorker(getattr(config, "policy_cpu", None), config.command_timeout)
        try:
            super().__init__(config, policy=worker)
        except BaseException:
            worker.close()
            raise

    def fail(self, reason):
        if str(reason) == "Policy/stand command watchdog expired" and self.plan is not None:
            self.watchdog_gap_ms = (time.monotonic() - self.plan[3]) * 1000
            reason = "{} (plan age {:.2f} ms)".format(reason, self.watchdog_gap_ms)
        super().fail(reason)

    def status(self, phase, **extra):
        if self.policy_log is not None and phase in ("STOPPED", "FAULT"):
            extra.update(expired_inputs=self.late, dropped_csv_rows=self.policy_log.dropped,
                         max_plan_gap_ms=self.max_plan_gap_ms, refreshed_inputs=self.refreshes,
                         watchdog_gap_ms=self.watchdog_gap_ms, command_timeout_ms=self.config.command_timeout*1000)
        super().status(phase, **extra)

    def LowStateHandler(self, msg):
        if not .98 <= np.linalg.norm(msg.imu_state.quaternion) <= 1.02:
            self.fail("Invalid IMU quaternion")
            return
        super().LowStateHandler(msg)
        if self._waiting_for_state:
            self._fresh_state.set()

    def set_plan(self, target, kp, kd, allow_folded=False, plan_info=None, torque_pd=False):
        # The shared controller marks the measured hold and stand-up interpolation
        # with allow_folded. Clipping the first target would introduce a PD step.
        if not allow_folded or torque_pd or self.phase not in ("WAIT_START", "STANDING"):
            return super().set_plan(target, kp, kd, plan_info=plan_info, torque_pd=torque_pd)

        target = np.asarray(target, dtype=np.float32)
        if target.shape != (12,) or not np.isfinite(target).all():
            raise sdk.ControllerFault("Invalid target shape or NaN/Inf")
        if self.phase == "WAIT_START":
            self._stand_initial = target.copy()
        else:
            # Keep the transition on the path from the measured pose to standing.
            lower = np.minimum(self._stand_initial, self.config.default_angles)
            upper = np.maximum(self._stand_initial, self.config.default_angles)
            if np.any(target < lower - 1e-6) or np.any(target > upper + 1e-6):
                raise sdk.ControllerFault("Stand target outside measured-to-default interval")
        with self.plan_lock:
            self.plan_info = plan_info
            self.plan = (target.copy(), np.array(kp, copy=True), np.array(kd, copy=True),
                         time.monotonic(), False)

    def seed_policy_history(self):
        self._reset()
        self.action.fill(0)
        self.command.fill(0)
        self.last_target = self.config.default_angles.copy()
        self.policy_started = self.last_policy_time = time.monotonic()

    def _warm_up(self):
        # Worker initialization already completed model warm-up, before DDS startup.
        self.seed_policy_history()

    def infer(self, obs, z):
        if obs.shape != (45,) or not np.isfinite(obs).all():
            raise sdk.ControllerFault("Invalid observation")
        result = self.policy.step(obs, z)
        if not np.isfinite(result).all():
            raise sdk.ControllerFault("Nonfinite DR V1 action")
        limit = adapter.CFG["action_clip"]
        self.action = result.clip(-limit, limit)
        return self.config.default_angles + self.config.action_scale * self.action

    def snapshot(self):
        state = super().snapshot()
        if self.phase == "POLICY":
            self.camera.read()
        return state

    @staticmethod
    def input_stamp(state):
        stamp = state.sample_time if state.sample_time is not None else state.received
        return min(stamp, state.received, state.tick_changed)

    def policy_state(self):
        # Wait only in the policy thread. Leave the writer and its watchdog running.
        state = self.snapshot()
        now = time.monotonic()
        if now - self.input_stamp(state) <= .005:
            return state
        deadline = perf_counter() + .004
        initial_tick = state.tick
        self._waiting_for_state = True
        try:
            while True:
                self._fresh_state.clear()
                state = self.snapshot()
                now = time.monotonic()
                remaining = deadline - perf_counter()
                if now - self.input_stamp(state) <= .005 or remaining <= 0:
                    if state.tick != initial_tick:
                        self.refreshes += 1
                    return state
                self._fresh_state.wait(remaining)
        finally:
            self._waiting_for_state = False

    def input_expired(self, state, now):
        age = now - self.input_stamp(state)
        self.max_input_age_ms = max(self.max_input_age_ms, age * 1000)
        if age <= self.config.policy_input_timeout:
            return False
        self.late += 1
        return True

    def log_step(self, state, sample, start, end, result, action=None, target=None):
        if self.policy_log is None:
            return
        blank = (None,) * 12
        self.policy_log.record(self.phase, state, result, self.input_stamp(state),
                               sample[0], start, end, self.command,
                               blank if action is None else action, blank if target is None else target,
                               self.policy.last_compute_ms if action is not None else None)

    def policy_step(self):
        c = self.config
        state = self.policy_state()
        sample = self.camera.read()
        now = time.monotonic()
        if self.input_expired(state, now):
            self.log_step(state, sample, now, now, "expired_before")
            return None
        dt = min(now - self.last_policy_time, c.control_dt)
        self.last_policy_time = now
        requested = stick_command(state.remote, c)
        slew = c.command_slew * dt
        previous_command = self.command
        self.command = previous_command + np.clip(requested - previous_command, -slew, slew)
        previous_action = self.action
        desired = self.infer(self.make_observation(state), sample[1])
        blend = min(1., (now - self.policy_started) / c.policy_ramp_duration)
        desired = c.default_angles + blend * (desired - c.default_angles)
        desired = np.clip(desired, c.joint_min, c.joint_max)
        delta = c.max_target_velocity * dt
        target = np.clip(desired, self.last_target - delta, self.last_target + delta)
        self.snapshot()
        validate(sample, time.monotonic())
        ready = time.monotonic()
        # Never renew the writer watchdog or feed a dropped action back as applied.
        if self.input_expired(state, ready):
            self.log_step(state, sample, now, ready, "expired_after", self.action)
            self.action, self.command = previous_action, previous_command
            return None
        if self.phase != "ARMING":
            previous = self.plan
            self.set_plan(target, c.kps, c.kds, torque_pd=c.policy_motor_interface == "torque-pd")
            if previous is not None:
                self.max_plan_gap_ms = max(self.max_plan_gap_ms, (self.plan[3] - previous[3])*1000)
            self.last_target = target
            self.policy_steps += 1
        self.log_step(state, sample, now, ready, "ok", self.action, target)
        return (ready-now)*1000, (ready-sample[0])*1000

    def arm_policy(self):
        """Exercise real inference under stand PD without sending trial targets."""
        c = self.config
        self.status("ARMING")
        self.seed_policy_history()
        deadline = time.monotonic() + 1.
        rate = sdk.DeadlineRate(c.control_dt)
        consecutive = 0
        while time.monotonic() < deadline:
            self.check_stop()
            self.set_plan(c.default_angles, c.stand_kps, c.stand_kds)
            timing = self.policy_step()
            self.set_plan(c.default_angles, c.stand_kps, c.stand_kds)
            consecutive = 0 if timing is None else consecutive + 1
            if rate.wait(self.stop_event):
                consecutive = 0
            if consecutive >= 5 and time.monotonic() < deadline:
                remote = self.snapshot().remote
                return max(abs(remote.lx), abs(remote.ly), abs(remote.rx)) <= c.remote_deadzone
        return False

    def run(self, execute, seconds):
        if execute:
            self.check_motion_mode()
            self.status("WAIT_START")
            print("Center sticks. Start to stand. Select/B to stop.")
            self.wait_button(sdk.KeyMap.start)
            self.check_motion_mode()
            self.camera.read()
            state = self.activate_writer(self.snapshot())
            self.move_to_default_pos(state.q)
            with policy_timing(self.config):
                self.wait_for_policy()
                self.run_policy(True, seconds)
        else:
            print("SHADOW: receive only, no motor publisher")
            with policy_timing(self.config):
                self.run_policy(False, seconds)

    def wait_for_policy(self):
        while True:
            self.status("WAIT_A")
            print("Standing. Center sticks and press A for DR V1.")
            self.wait_button(sdk.KeyMap.A, hold=True)
            if self.arm_policy():
                break
            print("Still standing. Check timing and center sticks. Dropped:", self.late)

    def run_policy(self, execute, seconds):
        self.seed_policy_history()
        self.status("POLICY" if execute else "SHADOW")
        rate = sdk.DeadlineRate(self.config.control_dt)
        timings = []
        while time.monotonic() - self.policy_started < seconds:
            timing = self.policy_step()
            if timing is None:
                # A late iteration may start far past its slot. Use the actual
                # sampling time for the next deadline, never queue catch-up calls.
                now = time.monotonic()
                if now >= rate.next:
                    self.missed_policy_slots += 1
                    rate = sdk.DeadlineRate(self.config.control_dt)
                    continue
            if timing is not None:
                timings.append(timing)
            if len(timings) == 50:
                print(self.phase, self.policy_steps, "cmd", self.command.round(3),
                      "max step/depth age ms", np.max(timings, axis=0).round(2),
                      "missed", self.missed_policy_slots, "dropped", self.late,
                      "max input age ms", round(self.max_input_age_ms, 2),
                      "max plan gap ms", round(self.max_plan_gap_ms, 2))
                timings.clear()
            self.missed_policy_slots += rate.wait(self.stop_event)
        print("Completed", self.policy_steps, "steps, missed", self.missed_policy_slots,
              "max input age ms", round(self.max_input_age_ms, 2), "writes", self.published, "expired", self.late)


def check_model(c):
    ctrl = DRController(c, None)
    try:
        replay(ctrl, c)
    finally:
        ctrl.policy.close()


def replay(ctrl, c):
    ref = np.load(ROOT / "reference.npz")
    order = [list(ref["names"]).index(name) for name in c.joint_names]
    peak = 0.
    for _ in range(2):
        ctrl.seed_policy_history()
        for i, expected in enumerate(ref["targets"]):
            quat = ref["quat"][i]
            gravity = sdk.get_gravity_orientation(quat / np.linalg.norm(quat)).astype(np.float32)
            state = sdk.RobotState(ref["q"][i, order], ref["dq"][i, order], ref["gyro"][i],
                                   gravity, None, i, 0., 0., ())
            ctrl.command[:] = ref["cmd"][i]
            actual = ctrl.infer(ctrl.make_observation(state), ref["depth"][i])
            np.testing.assert_allclose(actual, expected[order], atol=1e-4, rtol=1e-4)
            peak = max(peak, np.max(np.abs(actual - expected[order])))
    print("PASS: DR V1 80 frames x 2, peak error", peak, "rad. No hardware I/O.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check-model", action="store_true")
    modes.add_argument("--camera-only", action="store_true")
    modes.add_argument("--execute", action="store_true")
    parser.add_argument("--interface")
    parser.add_argument("--realsense-serial")
    parser.add_argument("--record-video", action="store_true", help="Save depth MP4 during shadow or execute")
    parser.add_argument("--show-camera", action="store_true", help="Desktop preview with --camera-only")
    parser.add_argument("--rgb", action="store_true", help="Record colour instead of depth with --camera-only")
    parser.add_argument("--duration", type=float, help="Seconds of inference or depth check (execute runs until stopped by default)")
    args = parser.parse_args()
    if (args.show_camera or args.rgb) and not args.camera_only:
        parser.error("--show-camera and --rgb require --camera-only")
    if args.check_model and args.record_video:
        parser.error("--check-model does not access the camera")
    mode = ("check" if args.check_model else "camera" if args.camera_only
            else "execute" if args.execute else "shadow")
    with session(mode) as directory:
        logging.basicConfig(level=logging.INFO)
        return deploy(args, parser, directory)


def deploy(args, parser, directory):
    if args.duration is None:
        args.duration = float("inf") if args.execute else 60.
    elif not np.isfinite(args.duration) or args.duration <= 0:
        parser.error("Expected positive finite duration")
    if args.check_model:
        return check_model(configuration())
    if not args.camera_only and args.interface not in dict(socket.if_nameindex()).values():
        parser.error("Specify a local network device with --interface")
    camera = DepthCamera(args.realsense_serial)
    with ExitStack() as resources:
        if not args.camera_only:
            c = configuration()
            configure_timing(c)
            ctrl = DRController(c, camera)
            resources.callback(ctrl.policy.close)
        if args.camera_only or args.record_video:
            from camera_video import CameraVideo
            video = resources.enter_context(CameraVideo(directory, args.rgb, args.show_camera))
            if args.rgb:
                return video.record_rgb(args.realsense_serial, args.duration)
            camera.video = video
        camera.diagnostic = args.camera_only
        resources.enter_context(camera)
        if args.camera_only:
            end = time.monotonic() + args.duration
            report = 0.
            while time.monotonic() < end and video.viewing():
                stamp, z = camera.read()
                now = time.monotonic()
                if now >= report:
                    print("Age ms %.1f valid %.1f%% median %.3f m" %
                          ((now-stamp)*1000, 100*np.mean(z>0), np.median(z[z>0]) if np.any(z>0) else 0.))
                    report = now + .5
                time.sleep(.01)
            return
        with open("/tmp/go2_sim2real_{}.lock".format(args.interface), "a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for sig in (signal.SIGINT, signal.SIGTERM):
                signal.signal(sig, lambda signum, frame: ctrl.stop("Signal {}".format(signum)))
            with PolicyLog(directory, c.joint_names) as ctrl.policy_log:
                try:
                    sdk.ChannelFactoryInitialize(0, args.interface)
                    ctrl.connect()
                    ctrl.run(args.execute, args.duration)
                except sdk.StopRequested as exc:
                    print(exc)
                except Exception as exc:
                    ctrl.fail(exc)
                    raise
                finally:
                    # Only persist the summary after the control loop finishes.
                    ctrl.status_path = directory / "status.json"
                    ctrl.shutdown()
            if ctrl.fault:
                raise sdk.ControllerFault(ctrl.fault)


if __name__ == "__main__":
    main()
