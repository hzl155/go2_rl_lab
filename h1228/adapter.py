"""Go2 CPU inference adapter. Run python adapter.py to replay offline reference inputs."""
from pathlib import Path
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent
CFG = yaml.safe_load((ROOT / "interface.yaml").read_text())
JOINTS = CFG["policy_joint_names"]
Q0 = np.array(CFG["default_angles"], np.float32)
COS = np.load(ROOT / "camera_rays.npz")["forward_cos"]


def vector(x, n):
    x = np.asarray(x, dtype=np.float32)
    if x.shape != (n,) or not np.isfinite(x).all():
        raise ValueError(f"Expected {n} finite values")
    return x


def depth_ranges(z_m):
    """Aligned 18x32 optical Z in metres to ray lengths. Invalid pixels are misses."""
    z = np.asarray(z_m, np.float32)
    if z.shape != (18, 32):
        raise ValueError("Expected cropped virtual depth 18x32")
    good = np.isfinite(z) & (z > 0)
    if not good.any():
        raise ValueError("No valid depth")
    return np.where(good.ravel(), z.ravel() / COS, -1).astype(np.float32)


def sample_rectified(depth, fx, fy, cx, cy, metres_per_unit):
    """Sample rectified optical Z at the nominal camera pose, with no RGB alignment."""
    depth = np.asarray(depth)
    if depth.ndim != 2 or min(fx, fy, metres_per_unit) <= 0 or not np.isfinite(
        [fx, fy, cx, cy, metres_per_unit]
    ).all():
        raise ValueError("Invalid depth calibration")
    fov_x, fov_y = np.deg2rad(CFG["deployment_model"]["depth"]["fov_xy_deg"])
    u = np.rint(cx + fx * (np.arange(32)-15.5) * np.tan(fov_x/2)/32).astype(int)
    v = np.rint(cy + fy * (np.arange(18)+0.5) * np.tan(fov_y/2)/18).astype(int)
    if u.min() < 0 or u.max() >= depth.shape[1] or v.min() < 0 or v.max() >= depth.shape[0]:
        raise ValueError("Depth frame does not cover the trained crop")
    return depth[np.ix_(v, u)].astype(np.float32) * metres_per_unit


class Student:
    """Accept robot-side joint order by name. Return unguarded reference positions in that order."""

    def __init__(self, joint_names):
        names = list(joint_names)
        if sorted(names) != sorted(JOINTS):
            raise ValueError("Expected each of the 12 calibrated joint names exactly once")
        self.order = [names.index(n) for n in JOINTS]
        self.inverse = np.argsort(self.order)
        self.policy = torch.jit.load(str(ROOT / "policy.pt"), map_location="cpu").eval()
        self.reset()

    def reset(self):
        self.policy.reset()
        self.last = np.zeros(12, np.float32)

    @torch.inference_mode()
    def step(self, gyro, quat_wxyz, command, q, dq, z_m):
        quat = vector(quat_wxyz, 4)
        norm = np.linalg.norm(quat)
        if not 0.98 <= norm <= 1.02:
            raise ValueError("Expected unit body-to-world quaternion")
        w, x, y, z = quat / norm
        gravity = [2*(w*y-z*x), -2*(z*y+w*x), 1-2*(w*w+z*z)]
        obs = np.concatenate((vector(gyro, 3)*CFG["ang_vel_scale"], gravity,
                              vector(command, 3)*CFG["command_scale"],
                              (vector(q, 12)[self.order]-Q0)*CFG["dof_pos_scale"],
                              vector(dq, 12)[self.order]*CFG["dof_vel_scale"], self.last)).astype(np.float32)
        rays = depth_ranges(z_m)
        a = self.policy(torch.from_numpy(obs[None]), torch.from_numpy(rays[None]))
        limit = CFG["action_clip"]
        self.last = vector(a.numpy()[0], 12).clip(-limit, limit)
        return (Q0 + CFG["action_scale"]*self.last)[self.inverse]


if __name__ == "__main__":
    torch.set_num_threads(1)
    ref = np.load(ROOT / "reference.npz")
    student = Student(ref["names"])
    for _ in range(2):
        student.reset()
        for args, expected in zip(zip(*(ref[k] for k in ("gyro","quat","cmd","q","dq","depth"))), ref["targets"]):
            np.testing.assert_allclose(student.step(*args), expected, atol=1e-4, rtol=1e-4)
    print("PASS: 80 offline frames x 2, joint mapping and reset. No hardware I/O.")
