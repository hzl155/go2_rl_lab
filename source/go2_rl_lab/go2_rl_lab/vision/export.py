"""Export the visual student for standalone Go2 inference."""

import torch

from rsl_rl.moe_cts import MoeCtsRunner
from rsl_rl.moe_cts.exporter import OnnxMoeCtsExporter, TorchMoeCtsHistoryExporter

from .depth import FULL_SHAPE, MOUNT, SHAPE, DepthHistory, camera_rays, nominal_rotation


class TorchVisionExporter(TorchMoeCtsHistoryExporter):
    """Consume a proprioceptive frame and metric lengths along the bundled rays."""

    def __init__(self, policy, normalizer):
        super().__init__(policy, normalizer, policy.single_obs_normalizer)
        self.register_buffer("camera_origin", torch.tensor(MOUNT))
        self.register_buffer("camera_directions", camera_rays(policy.spatial) @ nominal_rotation().T)
        self.depth_history = DepthHistory(1, spatial=policy.spatial)
        self.tick = 0

    def forward(self, single_obs: torch.Tensor, ranges: torch.Tensor) -> torch.Tensor:
        if ranges.dim() != 2 or ranges.size(0) != 1 or ranges.size(1) != self.camera_directions.size(0):
            raise ValueError("Expected one range per exported camera direction.")
        single = self._update_history(single_obs)
        depth = self.depth_history(ranges, self.tick).float() / 255.0
        self.tick += 1
        history = self.actor_obs_normalizer(self.obs_history)
        latent, _, _ = self.student_moe_encoder(history, depth)
        output = self.actor(torch.cat((latent, single), dim=-1))
        return output[..., 0, :] if self.state_dependent_std else output

    @torch.jit.export
    def reset(self) -> None:
        self.obs_history.zero_()
        self.depth_history.first.fill_(-1)
        self.tick = 0


class OnnxVisionExporter(OnnxMoeCtsExporter):
    """Stateless inference from term-wise proprioception and normalized depth."""

    def __init__(self, policy, actor_obs_normalizer, single_obs_normalizer, verbose=False):
        super().__init__(policy, actor_obs_normalizer, single_obs_normalizer, verbose)
        self.depth_shape = FULL_SHAPE if policy.spatial else SHAPE

    def example_inputs(self):
        return {"obs": torch.zeros(1, self.num_actor_obs), "depth": torch.zeros(1, *self.depth_shape)}

    def forward(self, history, depth):
        single = self.single_obs_normalizer(self._extract_single_obs(history))
        latent, _, _ = self.student_moe_encoder(self.actor_obs_normalizer(history), depth)
        output = self.actor(torch.cat((latent, single), dim=-1))
        return output[..., 0, :] if self.state_dependent_std else output


class VisionRunner(MoeCtsRunner):
    """Keep standard training and checkpoint dispatch with two-input exports."""

    def _construct_algorithm(self, obs):
        if self.cfg["robogauge"]["enabled"]:
            raise ValueError("The proprioceptive RoboGauge evaluator cannot supply camera rays.")
        manager = self.env.unwrapped.observation_manager
        pattern = self.env.cfg.scene.height_scanner.pattern_cfg
        if (
            manager.active_terms["critic"][-1] != "height_scan"
            or manager.group_obs_term_dim["critic"][-1] != (187,)
            or pattern.ordering != "yx"
            or tuple(pattern.size) != (1.6, 1.0)
        ):
            raise ValueError("Visual supervision requires a final x-major 17 x 11 critic height scan.")
        return super()._construct_algorithm(obs)

    def export_policy_as_jit(self, path, normalizer=None, filename="policy.pt", **kwargs):
        policy = self.alg.policy
        TorchVisionExporter(policy, normalizer or policy.actor_obs_normalizer).export(path, filename)

    def export_policy_as_onnx(self, path, normalizer=None, filename="policy.onnx", verbose=False):
        policy = self.alg.policy
        OnnxVisionExporter(
            policy, normalizer or policy.actor_obs_normalizer, policy.single_obs_normalizer, verbose
        ).export(path, filename)
