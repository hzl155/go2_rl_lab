"""Per-foot gait statistics sampled at the control frequency, independently of rewards."""

import torch
from isaaclab.utils.math import quat_apply, quat_apply_inverse, yaw_quat


def foot_contact_velocity(data, ids, contact_offset):
    """World velocity at the bottom of each foot sphere, including rotation."""
    return data.body_link_lin_vel_w.torch[:, ids] + torch.linalg.cross(
        data.body_ang_vel_w.torch[:, ids], contact_offset
    )


class FootMetrics:
    """Track complete swings and stance speed across log windows for each Go2 foot."""

    feet = ("FL", "FR", "RL", "RR")

    def __init__(self, env, groups=None):
        self.robot = env.scene["robot"]
        self.sensor = env.scene.sensors["contact_forces"]
        self.scanner = env.scene.sensors["height_scanner"]
        names = [f"{foot}_foot" for foot in self.feet]
        self.ids = self.robot.find_bodies(names, preserve_order=True)[0]
        self.contacts = self.sensor.find_sensors(names, preserve_order=True)[0]
        self.groups = groups or {"all": slice(None)}
        self.dt = env.step_dt
        self.offset = torch.tensor([-0.002, 0.0, 0.0], device=env.device)
        self.bottom = torch.tensor([0.0, 0.0, -0.022], device=env.device)
        self.steps = torch.full((env.num_envs, 4), -1, device=env.device, dtype=torch.long)
        self.peak = torch.zeros_like(self.steps, dtype=torch.float32)
        self.totals = torch.zeros((env.num_envs, 4, 7), device=env.device)
        self.pattern = self.scanner.cfg.pattern_cfg
        self.grid = tuple(round(size / self.pattern.resolution) + 1 for size in self.pattern.size)

    def _clearance(self, center):
        """Vertical sphere-bottom gap to the nearest ray on the yaw-aligned grid."""
        scan = self.scanner.data
        local = quat_apply_inverse(yaw_quat(scan.quat_w.torch)[:, None], center - scan.pos_w.torch[:, None])
        nx, ny = self.grid
        x = (local[..., 0] / self.pattern.resolution + (nx - 1) / 2).round().long()
        y = (local[..., 1] / self.pattern.resolution + (ny - 1) / 2).round().long()
        inside = (x >= 0) & (x < nx) & (y >= 0) & (y < ny)
        idx = x * ny + y if self.pattern.ordering == "yx" else y * nx + x
        hits = scan.ray_hits_w.torch
        floor = hits[..., 2].gather(1, idx.clamp(0, hits.shape[1] - 1))
        return (center[..., 2] - 0.022 - floor).masked_fill(~inside, torch.nan)

    def update(self, done):
        data = self.robot.data
        offset = quat_apply(data.body_quat_w.torch[:, self.ids], self.offset)
        height = self._clearance(data.body_pos_w.torch[:, self.ids] + offset)
        # Approximate horizontal contact-point velocity at the bottom of the sphere.
        velocity = foot_contact_velocity(data, self.ids, offset + self.bottom)
        speed = velocity[..., :2].norm(dim=-1)
        force = self.sensor.data.net_forces_w.torch[:, self.contacts].norm(dim=-1)
        self.accumulate(height, speed, force, done)

    def accumulate(self, height, speed, force, done):
        """Ignore reset frames, incomplete swings and single-frame contact dropouts."""
        valid = ~done.reshape(-1, 1) & torch.isfinite(height) & torch.isfinite(speed) & torch.isfinite(force)
        stance = valid & (force > 1.0)
        landed = stance & (self.steps >= 2)
        self.totals.add_(torch.stack((
            landed, torch.where(landed, self.peak, 0), torch.where(landed, self.steps * self.dt, 0),
            stance, torch.where(stance, speed, 0), torch.where(stance, height, 0), valid,
        ), dim=-1))
        air = valid & ~stance & (self.steps >= 0)
        self.steps = torch.where(air, self.steps + 1, torch.where(stance, 0, -1))
        self.peak = torch.where(air, torch.maximum(self.peak, height), 0)

    def snapshot(self, reset=True):
        """Report sample-weighted stance means and event-weighted swing means."""
        metrics = {}
        for group, indices in self.groups.items():
            for foot, row in zip(self.feet, self.totals[indices].sum(0).tolist()):
                swings, peak, duration, stance, slip, gap, valid = row
                prefix = f"Feet/{group}/{foot}/"
                metrics[prefix + "swings"] = swings
                if swings:
                    metrics[prefix + "peak_clearance_m"] = peak / swings
                    metrics[prefix + "air_time_s"] = duration / swings
                if stance:
                    metrics[prefix + "slip_mps"] = slip / stance
                    metrics[prefix + "stance_gap_m"] = gap / stance
                if valid:
                    metrics[prefix + "contact_fraction"] = stance / valid
        if reset:
            self.totals.zero_()
        return metrics
