"""Time DR V1 using local serialization only. Optional live read-only input."""
import argparse
from contextlib import ExitStack
from types import SimpleNamespace
import threading
import time

if __name__ == "__main__":
    from runtime_lock import acquire
    _runtime_lock = acquire()

import numpy as np
from unitree_sdk2py.idl.default import unitree_go_msg_dds__LowState_
from depth_camera import DepthCamera
from deploy_go2 import configuration, DRController, sdk, session, PolicyLog, configure_timing, policy_timing


class LocalSink:
    def Write(self, cmd):
        cmd.serialize(use_version_2=False)

    def Close(self):
        pass


class MockCamera:
    z = np.ones((18, 32), np.float32)

    def read(self):
        return time.monotonic(), self.z


def simulate_state(ctrl):
    msg = unitree_go_msg_dds__LowState_()
    msg.imu_state.quaternion = [1., 0., 0., 0.]
    for idx, q in zip(ctrl.config.joint2motor_idx, ctrl.config.default_angles):
        msg.motor_state[idx].q = float(q)
        msg.motor_state[idx].mode = 1
    payload = msg.serialize(use_version_2=False)
    start = time.monotonic()
    rate = sdk.DeadlineRate(.002)
    while not ctrl.stop_event.is_set():
        state = type(msg).deserialize(payload)
        state.tick = round((time.monotonic() - start)*1000)
        ctrl.LowStateHandler(state)
        rate.wait(ctrl.stop_event)


class TimingController(DRController):
    """Never open a motor channel. The robot may be folded during this test."""
    def activate_writer(self, state):
        raise RuntimeError("No motor channel in timing checks")

    def _compute_torque(self, target, kp, kd, state):
        # Exercise PD on a simulated standing plant while feeding the policy
        # from the selected input stream. Nothing is sent to the robot.
        return super()._compute_torque(target, kp, kd, self.plant)

    def status(self, phase, **extra):
        if phase in ("STOPPED", "FAULT"):
            extra.update(motor_writes=0, local_serializations=self.published)
        super().status(phase, **extra)


def check(directory, seconds, inject, interface):
    c = configuration()
    configure_timing(c)
    camera = DepthCamera(None) if interface else MockCamera()
    ctrl = TimingController(c, camera)
    ctrl.plant = SimpleNamespace(q=c.default_angles, dq=np.zeros_like(c.default_angles))
    if inject:
        infer = ctrl.infer
        def delayed_infer(obs, z):
            result = infer(obs, z)
            if ctrl.phase == "POLICY" and not ctrl.injected and ctrl.policy_steps >= 26:
                ctrl.injected = True
                # Reproduce the observed 20.70 ms step, not a 20.70 ms extra delay.
                time.sleep(max(0., ctrl.last_policy_time + .0207 - time.monotonic()))
            return result
        ctrl.injected = False
        ctrl.infer = delayed_infer
    ctrl.publisher = LocalSink()
    feedback = threading.Thread(target=simulate_state, args=(ctrl,), daemon=True)
    with ExitStack() as stack:
        stack.callback(ctrl.policy.close)
        if interface:
            stack.enter_context(camera)
        ctrl.policy_log = stack.enter_context(PolicyLog(directory, c.joint_names))
        try:
            if interface:
                sdk.ChannelFactoryInitialize(0, interface)
                ctrl.subscriber = sdk.LatestStateReader(c.lowstate_topic, sdk.LowState_,
                                                        ctrl.LowStateHandler, ctrl.fail)
            else:
                feedback.start()
            deadline = time.monotonic() + 2
            while ctrl.state is None:
                ctrl.check_stop()
                if time.monotonic() > deadline:
                    raise RuntimeError("Feedback timeout")
                time.sleep(.002)
            ctrl.set_plan(c.default_angles, c.stand_kps, c.stand_kds)
            ctrl.writer = threading.Thread(target=ctrl._publish_loop)
            ctrl.writer.start()
            with policy_timing(c):
                if not ctrl.arm_policy():
                    raise RuntimeError("Arming timed out")
                ctrl.run_policy(True, seconds)
        except Exception as exc:
            ctrl.fail(exc)
            raise
        finally:
            ctrl.status_path = directory / "status.json"
            ctrl.shutdown()
            if feedback.is_alive():
                feedback.join()
        if ctrl.fault:
            raise sdk.ControllerFault(ctrl.fault)
        if inject and (not ctrl.injected or ctrl.policy_steps <= 26 or ctrl.late == 0):
            raise RuntimeError("Did not exercise and recover from the delayed frame")
        print("Maximum gap between accepted plans (ms):", round(ctrl.max_plan_gap_ms, 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=10.)
    parser.add_argument("--inject-delay", action="store_true")
    parser.add_argument("--interface", help="Read real LowState and D435i. No motor publisher.")
    args = parser.parse_args()
    with session("readonly_timing" if args.interface else "offline_timing") as path:
        print("No motor publisher. All writes are in-memory serialization.")
        check(path, args.duration, args.inject_delay, args.interface)
