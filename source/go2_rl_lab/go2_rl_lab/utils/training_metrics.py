"""Go2 tracking and completed-episode statistics for one logging window."""

from __future__ import annotations

import torch

from go2_rl_lab.utils.foot_metrics import FootMetrics
from go2_rl_lab.utils.terrains import get_assigned_terrain_masks


class TrainingMetrics:
    """Aggregate on device and count each completed episode once by starting terrain."""

    def __init__(self, env, groups=None):
        self._feet = FootMetrics(env, groups)
        self._groups = get_assigned_terrain_masks(env) or {
            "flat": torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        }
        # The first rollout starts at randomized episode ages. Exclude the first
        # partial episode per robot from survival statistics, even across windows.
        self._started = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self._starting_masks = torch.stack(list(self._groups.values()))
        self._counts = torch.zeros((len(self._groups), 3), dtype=torch.long, device=env.device)
        self._height = torch.zeros((len(self._groups), 2), device=env.device, dtype=torch.float64)
        self._errors = {}

    def update(self, dones: torch.Tensor, extras: dict) -> None:
        """Accumulate errors before resampling and outcomes after invalid-state handling."""
        for name, error in extras.get("tracking_errors", {}).items():
            valid = torch.isfinite(error)
            if name not in self._errors:
                self._errors[name] = torch.zeros(2, device=error.device, dtype=torch.float64)
            self._errors[name][0] += torch.where(valid, error, 0.0).sum()
            self._errors[name][1] += valid.sum()

        done = dones.bool()
        self._feet.update(done)
        complete = done & self._started
        self._started.logical_or_(done)
        # Go2's only physical terminations are base contact and excessive tilt.
        # A fall on the timeout step takes precedence over survival.
        invalid = extras["invalid_mask"]
        fall = extras["terminated"] & ~invalid
        if "base_clearance_m" in extras:
            height = extras["base_clearance_m"]
            valid = self._starting_masks & torch.isfinite(height) & ~invalid
            self._height[:, 0] += torch.where(valid, height, 0.0).sum(dim=1)
            self._height[:, 1] += valid.sum(dim=1)
        # The curriculum has already assigned the next terrain by this point.
        outcomes = torch.stack((complete, complete & fall, complete & invalid), dim=1)
        self._counts += (self._starting_masks[:, :, None] & outcomes[None, :, :]).sum(dim=1)
        torch.stack(list(self._groups.values()), out=self._starting_masks)

    @torch.inference_mode()
    def snapshot(self, reset: bool = True) -> dict[str, float]:
        """Report ratios of window totals, omitting rates when no episodes finished."""
        metrics = self._feet.snapshot(reset)
        for name, stats in self._errors.items():
            total, count = stats.tolist()
            if count:
                metrics[f"Tracking/{name}"] = total / count
            if reset:
                stats.zero_()

        for name, (total, count) in zip(self._groups, self._height.tolist()):
            if count:
                metrics[f"Terrain/{name}/base_clearance_m"] = total / count
        for name, (episodes, falls, invalid) in zip(self._groups, self._counts.tolist()):
            prefix = f"Terrain/{name}"
            metrics[f"{prefix}/episodes"] = episodes
            if episodes:
                metrics[f"{prefix}/survival_rate"] = (episodes - falls - invalid) / episodes
                metrics[f"{prefix}/fall_rate"] = falls / episodes
                metrics[f"{prefix}/invalid_rate"] = invalid / episodes
        if reset:
            self._counts.zero_()
            self._height.zero_()
        return metrics
