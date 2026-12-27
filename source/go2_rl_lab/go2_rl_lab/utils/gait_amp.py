"""Training-only adversarial motion prior for Go2 foot trajectories."""

import math

import torch
import torch.distributed as dist
from torch import nn


class GaitAMP:
    """Match speed-conditioned foot lift windows to procedural walk and trot clips."""

    frames = 8

    def __init__(self, env, weight: float):
        self.env = env
        self.weight = weight
        self.dt = env.step_dt
        robot = env.scene["robot"]
        self.ids = robot.find_bodies(["FL_foot", "FR_foot", "RL_foot", "RR_foot"], preserve_order=True)[0]
        self.offset = torch.tensor([-0.002, 0.0, 0.0], device=env.device)
        self.history = torch.zeros(env.num_envs, self.frames, 4, device=env.device)
        self.length = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.last_speed = torch.zeros(env.num_envs, device=env.device)
        self.rollout = []
        self.discriminator = nn.Sequential(
            nn.Linear(4 * self.frames + 1, 128), nn.ELU(),
            nn.Linear(128, 64), nn.ELU(), nn.Linear(64, 1),
        ).to(env.device)
        if dist.is_initialized():
            for param in self.discriminator.parameters():
                dist.broadcast(param.detach(), src=0)
        self.optimizer = torch.optim.Adam(self.discriminator.parameters(), lr=3e-4)

    @staticmethod
    def features(z, speed):
        # Remove common vertical motion and the solver's stance offset.
        lift = (z - z.amin(dim=-1, keepdim=True)).clamp(max=0.15)
        return torch.cat((lift.flatten(1) / 0.05, speed[:, None]), dim=1)

    def reference(self, speed):
        """Sample continuous, random-phase cycles with smooth takeoff and touchdown."""
        # FL, FR, RL, RR. Walk order RL -> FL -> RR -> FR, then diagonal pairs.
        walk = speed.new_tensor([0.25, 0.75, 0.0, 0.5])
        trot = speed.new_tensor([0.0, 0.5, 0.5, 0.0])
        is_trot = torch.rand_like(speed) < ((speed - 0.35) / 0.3).clamp(0, 1)
        offset = torch.where(is_trot[:, None], trot, walk)
        frequency = (1.3 + 0.85 * speed + 0.3 * is_trot) * (0.95 + 0.1 * torch.rand_like(speed))
        time = torch.arange(self.frames, device=speed.device) * self.dt
        phase = torch.rand_like(speed)[:, None] + time * frequency[:, None]
        swing = 0.33 + 0.11 * is_trot
        progress = ((phase[:, :, None] - offset[:, None]) % 1 / swing[:, None, None]).clamp(max=1)
        # Same peak distribution on both axles, about 45 mm at 0.5 m/s.
        peak = (0.035 + 0.02 * speed) * (0.9 + 0.2 * torch.rand_like(speed))
        z = peak[:, None, None] * torch.sin(math.pi * progress).square()
        return self.features(z + 0.001 * torch.randn_like(z), speed)

    def reward(self, dones):
        from isaaclab.utils.math import quat_apply
        from go2_rl_lab.tasks.mixed.mdp.rewards import _is_robot_on_flat_terrain

        data = self.env.scene["robot"].data
        center = data.body_pos_w.torch[:, self.ids] + quat_apply(data.body_quat_w.torch[:, self.ids], self.offset)
        command = self.env.command_manager.get_command("base_velocity")
        return self.observe(center[..., 2], command, _is_robot_on_flat_terrain(self.env), dones)

    @torch.no_grad()
    def observe(self, z, command, flat, dones):
        speed, lateral, yaw = command.unbind(-1)
        active = (
            flat & ~dones.bool() & z.isfinite().all(1)
            & (speed >= 0.2) & (speed <= 1.2) & (lateral.abs() <= 0.25) & (yaw.abs() <= 0.5)
        )
        continuing = (speed - self.last_speed).abs() < 0.05
        self.last_speed.copy_(speed)
        self.length = torch.where(active, self.length * continuing + 1, 0)
        self.history = torch.cat((self.history[:, 1:], z.nan_to_num()[:, None]), dim=1)
        valid = self.length >= self.frames
        x = self.features(self.history, torch.where(valid, speed, 0))
        score = self.discriminator(x).squeeze(-1)
        style = (1 - 0.25 * (score - 1).square()).clamp_min(0).masked_fill(~valid, 0)
        self.rollout.append((x, valid, style))
        return self.weight * self.dt * style

    def update(self):
        """Fit an LSGAN with a reference gradient penalty once per policy rollout."""
        windows, valid, style = (torch.cat(items) for items in zip(*self.rollout))
        self.rollout.clear()
        samples = windows[valid]
        metrics = {
            "AMP/active_fraction": valid.float().mean().item(),
            "AMP/style": (style.sum() / valid.sum().clamp_min(1)).item(),
        }
        # Ranks without eligible clips still participate in every gradient reduction.
        count = valid.new_tensor(float(len(samples) > 0), dtype=torch.float32)
        if dist.is_initialized():
            dist.all_reduce(count)
        if not count.item():
            return metrics
        losses = []
        for _ in range(4):
            if len(samples):
                idx = torch.randint(len(samples), (512,), device=samples.device)
                policy = samples[idx]
                expert = self.reference(policy[:, -1]).requires_grad_()
                real = self.discriminator(expert)
                fake = self.discriminator(policy)
                grad = torch.autograd.grad(real.sum(), expert, create_graph=True)[0]
                loss = 0.5 * ((real - 1).square() + (fake + 1).square()).mean()
                loss = loss + 0.1 * grad.square().sum(1).mean()
            else:
                loss = self.discriminator(windows[:1]).sum() * 0
            self.optimizer.zero_grad()
            loss.backward()
            if dist.is_initialized():
                for param in self.discriminator.parameters():
                    dist.all_reduce(param.grad)
                    param.grad.div_(count)
            self.optimizer.step()
            losses.append(loss.detach())
        metrics["AMP/discriminator_loss"] = torch.stack(losses).mean().item()
        return metrics

    def state_dict(self):
        return {"discriminator": self.discriminator.state_dict(), "optimizer": self.optimizer.state_dict()}

    def load_state_dict(self, state, load_optimizer):
        self.discriminator.load_state_dict(state["discriminator"])
        if load_optimizer:
            self.optimizer.load_state_dict(state["optimizer"])
