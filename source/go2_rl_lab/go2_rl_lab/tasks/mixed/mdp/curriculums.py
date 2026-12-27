"""Curriculum terms for the Go2 mixed-terrain task."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import CurriculumTermCfg, ManagerTermBase

from go2_rl_lab.utils.terrains import get_assigned_terrain_masks, get_terrain_position_lookup

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from go2_rl_lab.cmd_utils.rl_gym_cmd import RLGymVelCommand


class TerrainLevelsVelGym(ManagerTermBase):
    """Update terrain levels and report overall and per-terrain level statistics."""

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        terrain_generator = env.scene.terrain.cfg.terrain_generator
        self._terrain_names = list(terrain_generator.sub_terrains) if terrain_generator is not None else []
        self._terrain_masks = get_assigned_terrain_masks(env)
        self._lookup = get_terrain_position_lookup(env)
        # Use existing columns. Environments near the ends of the ID range
        # stay on their stairs as the central flat cohort shrinks.
        column_types = self._lookup.column_types.cpu()
        ids = torch.arange(env.num_envs)
        columns = {}
        for index, name in enumerate(self._terrain_names):
            available = (column_types == index).nonzero().flatten()
            if not len(available):
                raise ValueError(f"No training columns for {name}.")
            # Spread consecutive blocks of four (one student, three teachers)
            # over columns without pinning students to every fourth column.
            columns[name] = available[(ids // 4 + ids % 4) % len(available)]
        self._targets = {}
        for start, flat_fraction in cfg.params["stages"]:
            if not 0 <= flat_fraction <= 1:
                raise ValueError("Flat terrain fraction must be between 0 and 1.")
            stairs = round(env.num_envs * (1 - flat_fraction) / 2)
            target = columns["flat"].clone()
            target[:stairs] = columns["stairs_up"][:stairs]
            target[env.num_envs - stairs:] = columns["stairs_down"][env.num_envs - stairs:]
            self._targets[start] = target.to(env.device)
        self._history = torch.zeros((env.num_envs, 5), dtype=torch.bool, device=env.device)
        # The runner randomizes the duration of the first episode.
        self._count = torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device)
        self._max_levels_reached = torch.full(
            (len(self._terrain_names),),
            -1.0,
            dtype=torch.float,
            device=env.device,
        )

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: Sequence[int],
        stages: list[tuple[int, float]],
    ) -> dict[str, torch.Tensor]:
        """Promote or demote levels and return current and historical statistics."""
        terrain = env.scene.terrain
        command: RLGymVelCommand = env.command_manager.get_term("base_velocity")

        generator = terrain.cfg.terrain_generator
        edge = generator.size[0] / 2 - generator.sub_terrain_border_width
        # Curriculum runs before command reset. Include the terminal physics step.
        data = command.robot.data
        offset = data.root_pos_w.torch[env_ids, :2] - env.scene.env_origins[env_ids, :2]
        distance = torch.maximum(command.max_axis_distance[env_ids], offset.abs().amax(dim=1))
        error = (data.root_lin_vel_b.torch[env_ids, 0] - command.command[env_ids, 0]).abs()
        mean_error = (command.forward_error_sum[env_ids] + error) / (command.tracking_steps[env_ids] + 1)
        failed = env.termination_manager.terminated[env_ids]
        timed_out = env.termination_manager.time_outs[env_ids]
        success = timed_out & ~failed & (distance >= edge) & (mean_error < 0.3)
        on_stairs = ~self._terrain_masks["flat"][env_ids]
        completed = (failed | timed_out) & on_stairs & (env.episode_length_buf[env_ids] > 0)
        move_up, move_down = self._record_results(env_ids, completed, success)
        iteration = env.common_step_counter // command.cfg.num_steps_per_iter
        stage = max(start for start, _ in stages if start <= iteration)
        target = self._targets[stage][env_ids]
        changed = terrain.terrain_types[env_ids] != target
        terrain.terrain_types[env_ids] = target
        # Flat environments keep their initial 0–1 level. Start a fresh
        # success window on stairs and never transfer an old promotion.
        self._history[env_ids] &= ~changed[:, None]
        self._count[env_ids] = torch.where(changed & (iteration > 0), 0, self._count[env_ids])
        terrain.update_env_origins(env_ids, move_up & ~changed, move_down & ~changed)

        levels = terrain.terrain_levels.float()
        statistics = {"mean_level": torch.mean(levels)}
        assigned = self._lookup.column_types[target]
        for terrain_index, terrain_name in enumerate(self._terrain_names):
            terrain_mask = self._terrain_masks[terrain_name]
            terrain_mask[env_ids] = assigned == terrain_index
            count = terrain_mask.sum()
            statistics[f"{terrain_name}/fraction"] = count / env.num_envs
            mean_level = torch.where(count > 0, (levels * terrain_mask).sum() / count.clamp_min(1), -1.0)
            current_max_level = levels.masked_fill(~terrain_mask, -1.0).amax()
            self._max_levels_reached[terrain_index] = torch.maximum(
                self._max_levels_reached[terrain_index], current_max_level
            )
            statistics[f"{terrain_name}/mean_level"] = mean_level
            statistics[f"{terrain_name}/max_level_reached"] = self._max_levels_reached[terrain_index]
        return statistics

    def _record_results(self, env_ids, completed, success):
        """Use a rolling window at each level, ignoring the first shortened episode."""
        count = self._count[env_ids]
        history = self._history[env_ids]
        valid = completed & (count >= 0)
        updated = torch.cat((history[:, 1:], success[:, None]), dim=1)
        history = torch.where(valid[:, None], updated, history)
        count = (count + completed.long()).clamp_max(history.shape[1])
        ready = valid & (count == history.shape[1])
        wins = history.sum(dim=1)
        move_up = ready & success & (wins >= 4)
        move_down = ready & ~success & (wins <= 1)
        changed = move_up | move_down
        self._history[env_ids] = history & ~changed[:, None]
        self._count[env_ids] = count.masked_fill(changed, 0)
        return move_up, move_down


def gradual_reward_weight_modification(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    term_name: str,
    initial_weight: float,
    final_weight: float,
    start_it: int,
    end_it: int,
    num_steps_per_iter: int = 24,
) -> float:
    """Linearly change a reward weight over a range of training iterations."""
    del env_ids
    if end_it <= start_it:
        raise ValueError(f"end_it must be greater than start_it, got {start_it=} and {end_it=}.")

    current_iteration = env.common_step_counter // num_steps_per_iter
    progress = (current_iteration - start_it) / (end_it - start_it)
    progress = max(0.0, min(float(progress), 1.0))
    weight = initial_weight + progress * (final_weight - initial_weight)

    term_cfg = env.reward_manager.get_term_cfg(term_name)
    term_cfg.weight = weight
    env.reward_manager.set_term_cfg(term_name, term_cfg)
    return weight
