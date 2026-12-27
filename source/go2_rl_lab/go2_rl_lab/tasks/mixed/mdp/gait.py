"""Contact-based gait rewards shared by the Go2 velocity tasks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.managers import ManagerTermBase, RewardTermCfg

from isaaclab.utils.math import quat_apply
from go2_rl_lab.utils.foot_metrics import foot_contact_velocity
from go2_rl_lab.utils.terrains import get_terrain_position_lookup

from .rewards import clearance_scale

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class FeetSlip(ManagerTermBase):
    """Limit sliding at loaded feet, excluding contacts against vertical risers."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.robot = env.scene["robot"]
        self.sensor = env.scene.sensors["contact_forces"]
        names = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
        self.feet = self.robot.find_bodies(names, preserve_order=True)[0]
        self.contacts = self.sensor.find_sensors(names, preserve_order=True)[0]
        self.offset = torch.tensor([-0.002, 0.0, 0.0], device=env.device)
        self.bottom = torch.tensor([0.0, 0.0, -0.022], device=env.device)

    def __call__(self, env: ManagerBasedRLEnv, speed_cap: float) -> torch.Tensor:
        data = self.robot.data
        offset = quat_apply(data.body_quat_w.torch[:, self.feet], self.offset)
        velocity = foot_contact_velocity(data, self.feet, offset + self.bottom)
        speed_sq = velocity[..., :2].square().sum(dim=-1).clamp_max(speed_cap ** 2)
        loaded = self.sensor.data.net_forces_w.torch[:, self.contacts, 2] > 1.0
        return speed_sq.masked_fill(~loaded, 0.0).sum(dim=1)


class _GaitState:
    """Update the contact history only once per control step across all gait terms."""

    def __init__(self, env: ManagerBasedRLEnv):
        self.sensor = env.scene.sensors["contact_forces"]
        names = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
        ids, _ = self.sensor.find_sensors(names, preserve_order=True)
        self.ids = torch.as_tensor(ids, dtype=torch.long, device=env.device)
        self.lookup = get_terrain_position_lookup(env)
        self.step = None
        self.stance_bias = torch.zeros((env.num_envs, 2), device=env.device)
        self.previous = torch.ones((env.num_envs, 4), device=env.device, dtype=torch.bool)
        self.contact = self.previous.clone()
        self.air_steps = torch.full_like(self.contact, -1, dtype=torch.int32)
        self.last_pair = torch.zeros(env.num_envs, device=env.device, dtype=torch.int32)
        self.age = torch.zeros_like(self.last_pair)
        self.support_pair = torch.zeros_like(self.last_pair)
        self.support_age = torch.zeros_like(self.last_pair)
        self.alternating = torch.zeros_like(self.last_pair, dtype=torch.bool)

    def reset(self, env_ids):
        self.stance_bias[env_ids] = 0.0
        self.previous[env_ids] = True
        self.contact[env_ids] = True
        self.air_steps[env_ids] = -1
        self.last_pair[env_ids] = 0
        self.age[env_ids] = 0
        self.support_pair[env_ids] = 0
        self.support_age[env_ids] = 0
        self.alternating[env_ids] = False
        self.step = None

    def update(self, env: ManagerBasedRLEnv):
        if self.step == env.common_step_counter:
            return
        dt = env.step_dt
        vx, vy, yaw = env.command_manager.get_command("base_velocity").unbind(dim=1)
        forces = self.sensor.data.net_forces_w.torch.index_select(1, self.ids).norm(dim=-1)
        active = (vx > 0.15) & torch.isfinite(forces).all(dim=1)
        self.gate = ((vx - 0.15) / 0.15).clamp(0, 1).masked_fill(~active, 0)
        if self.lookup is not None:
            self.terrain = self.lookup.query(env.scene["robot"].data.root_pos_w.torch)

        # Require two consecutive samples for both liftoff and touchdown.
        raw = forces > 1.0
        contact = torch.where(raw == self.previous, raw, self.contact)
        self.previous = raw
        self.contact = contact
        fl, fr, rl, rr = contact.unbind(1)
        # Compare left/right stance occupancy on each axle over ~0.6 s.
        # Normal alternating support and turn-induced differences are allowed.
        straight = active & (vy.abs() < 0.1) & (yaw.abs() < 0.15)
        asymmetry = contact[:, ::2].float() - contact[:, 1::2].float()
        self.stance_bias.lerp_(asymmetry, dt / (0.6 + dt))
        self.stance_bias.masked_fill_(~straight[:, None], 0.0)
        symmetry = (self.stance_bias.abs() - 0.10).clamp_min(0.0).square().mean(dim=1)
        bound = (fl == fr) & (rl == rr) & (fl != rl)
        airborne = ~contact.any(dim=1)

        # Ignore swings already in progress at reset or when starting to move.
        landed = contact & (self.air_steps > 0)
        duration = self.air_steps * dt
        in_band = (duration >= 0.15) & (duration <= 0.25)
        air_reward = (landed & in_band).sum(dim=1).clamp_max(2) * 0.5
        swinging = ~contact & (self.air_steps >= 0)
        self.air_steps = torch.where(contact & raw, 0, self.air_steps + swinging.int())
        self.air_steps.masked_fill_(~active[:, None], -1)

        # A short overlap between diagonal supports is allowed. A static pair
        # cannot renew the bonus without a switch to the opposite diagonal.
        diagonal = (fl == rr) & (fr == rl) & (fl != fr)
        # Give partial credit during transfer, before a complete alternation.
        # Returning to the same support via a four-foot stance cannot renew it.
        support = (fl & rr).int() - (fr & rl).int()
        supported = support != 0
        changed = supported & (support != self.support_pair)
        self.support_age += 1
        self.support_age.masked_fill_(changed | ~active, 0)
        self.support_pair = torch.where(supported, support, self.support_pair).masked_fill(~active, 0)
        sync = (0.25 * supported + 0.75 * diagonal) * (self.support_age * dt < 0.30)

        pair = fl.int() * 2 - 1
        switch = diagonal & (pair != self.last_pair)
        self.age += 1
        valid_interval = (self.age * dt >= 0.10) & (self.age * dt <= 0.50)
        self.alternating = torch.where(switch, (self.last_pair == -pair) & valid_interval, self.alternating)
        self.alternating &= active
        self.last_pair = torch.where(diagonal, pair, self.last_pair).masked_fill(~active, 0)
        self.age.masked_fill_(switch | ~active, 0)
        trot = diagonal & self.alternating & (self.age * dt < 0.30)
        self.scores = {
            "symmetry": symmetry,
            "trot": trot,
            "diagonal_sync": sync,
            "bound": bound,
            "air_time": air_reward,
            "all_air": airborne,
        }
        self.step = env.common_step_counter


class GaitReward(ManagerTermBase):
    """Scale one gait score by the terrain currently under the robot's base."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.owns_state = not hasattr(env, "_go2_gait_state")
        if self.owns_state:
            env._go2_gait_state = _GaitState(env)
        self.state = env._go2_gait_state
        weights = cfg.params["weights"]
        lookup = self.state.lookup
        if lookup is not None:
            # Index -1 denotes the flat border outside the generated grid.
            self.weights = torch.tensor(
                [weights[name] for name in lookup.names] + [weights["flat"]], device=env.device
            )

    def reset(self, env_ids=None):
        if self.owns_state:
            self.state.reset(slice(None) if env_ids is None else env_ids)

    def __call__(self, env: ManagerBasedRLEnv, score: str, weights: dict[str, float]) -> torch.Tensor:
        self.state.update(env)
        weight = weights["flat"] if self.state.lookup is None else self.weights[self.state.terrain]
        value = self.state.scores[score] * self.state.gate * weight
        if score in ("trot", "diagonal_sync", "air_time"):
            value = value * clearance_scale(env)
        return value
