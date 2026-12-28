# Adapted from Parkour MJLab PIE, Copyright 2026 yhx1203.
# SPDX-License-Identifier: Apache-2.0
"""Fuse a PIE depth history with the Go2 MoE-CTS student, without recurrent rollout state."""

import torch
from torch import nn
from torch.nn import functional as F

from rsl_rl.moe_cts import ActorCriticMoECTS, MoECTS, StudentMoEEncoder

from .depth import AGES, FOV, MAX_DEPTH, MOUNT, PITCH, SHAPE


class DepthFusion(nn.Module):
    """Attend over 40 spatial depth tokens and one proprioceptive history token."""

    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.history_encoder = nn.Sequential(
            nn.Linear(input_dim, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 64)
        )
        self.depth_encoder = nn.Sequential(
            nn.Conv2d(SHAPE[0], 32, 5, 2, 2), nn.ELU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.ELU(),
            nn.Conv2d(64, 64, 3, 1, 1), nn.ELU(),
        )
        self.depth_token_norm = nn.LayerNorm(64)
        self.transformer = nn.Sequential(
            nn.TransformerEncoderLayer(64, 1, 256, dropout=0.0, activation="gelu", batch_first=True),
            nn.TransformerEncoderLayer(64, 1, 256, dropout=0.0, activation="gelu", batch_first=True),
        )
        self.residual = nn.Linear(128, output_dim)
        # A proprioceptive warm start must preserve the initial action on every terrain.
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)
        self.height_head = nn.Sequential(nn.Linear(128, 128), nn.ELU(), nn.Linear(128, 9 * 11))

    def forward(self, history: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
        proprio = self.history_encoder(history)
        pixels = self.depth_encoder(depth - 0.5)
        spatial = self.depth_token_norm(pixels.flatten(2).transpose(1, 2))
        fused = self.transformer(torch.cat((proprio[:, None], spatial), dim=1))
        return torch.cat((fused[:, 0], fused[:, 1:].mean(dim=1)), dim=1)


class VisionStudent(StudentMoEEncoder):
    """Add a learned visual correction to the unit-length proprioceptive latent."""

    def __init__(self, *, input_dim, output_dim, **kwargs):
        super().__init__(input_dim=input_dim, output_dim=output_dim, **kwargs)
        self.fusion = DepthFusion(input_dim, output_dim)

    def forward(self, history: torch.Tensor, depth: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        latent, weights = self.moe(history)
        features = self.fusion(history, depth)
        corrected = self.norm_layer(latent) + self.fusion.residual(features)
        return self.norm_layer(corrected), weights, features


class VisionActorCritic(ActorCriticMoECTS):
    """The actor only sees student inputs at deployment. Heights supervise training."""

    student_encoder_class = VisionStudent
    depth_metadata = {
        "mount_xyz_m": list(MOUNT),
        "downward_pitch_rad": PITCH,
        "fov_xy_deg": list(FOV),
        "raw_hw": [36, 64],
        "crop_top_bottom_left_right": [18, 0, 16, 16],
        "max_optical_z_m": MAX_DEPTH,
        "frame_ages": list(AGES),
        "torchscript": "ranges [1,576] float32 metres along camera_directions, negative for misses",
        "onnx": "depth [1,8,18,32] float32 optical Z, blurred, quantized and divided by 255",
    }

    def __init__(self, obs, obs_groups, num_actions, **kwargs):
        super().__init__(obs, obs_groups, num_actions, **kwargs)
        if obs["depth"].shape[1:] != SHAPE or obs["depth"].dtype != torch.uint8:
            raise ValueError(f"Expected uint8 depth history of shape {SHAPE}.")
        if self.num_actor_obs != 450 or self.num_single_obs != 45 or kwargs.get("norm_type", "l2norm") != "l2norm":
            raise ValueError("Expected the Go2 10x45 history and L2-normalized student.")

    def encode_student(self, obs, *, training_targets=False):
        history = self.actor_obs_normalizer(self.get_actor_obs(obs))
        latent, weights, features = self.student_moe_encoder(history, obs["depth"].float() / 255.0)
        losses = {}
        if training_targets:
            # Last critic term is a 17 x 11 (x-major) scaled scan. Reconstruct x >= 0.
            target = self.get_critic_obs(obs)[:, -9 * 11:]
            prediction = self.student_moe_encoder.fusion.height_head(features)
            losses["vision_height_loss"] = 0.01 * F.mse_loss(prediction, target)
        return latent, weights, losses

    def initialize_proprio(self, checkpoint: str):
        """Require a complete, matching pure MoE-CTS checkpoint, excluding only the new branch."""
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)["model_state_dict"]
        fresh = self.state_dict()
        fusion_keys = {key for key in fresh if key.startswith("student_moe_encoder.fusion.")}
        if set(weights) != set(fresh) - fusion_keys:
            raise ValueError("Expected an unmodified proprioceptive MoE-CTS training checkpoint.")
        self.load_state_dict({**fresh, **weights}, strict=True)

    def initialize_pie(self, checkpoint: str):
        """Import only compatible PIE features. Keep Go2 history scaling and the zero residual."""
        actor = torch.load(checkpoint, map_location="cpu", weights_only=True)["actor_state_dict"]
        fusion = self.student_moe_encoder.fusion
        for prefix, module in (
            ("depth_encoder.", fusion.depth_encoder),
            ("depth_token_norm.", fusion.depth_token_norm),
            ("cross_modal_transformer.layers.", fusion.transformer),
        ):
            weights = {k.removeprefix(prefix): v for k, v in actor.items() if k.startswith(prefix)}
            if not all(torch.isfinite(v).all() for v in weights.values()):
                raise ValueError(f"Non-finite PIE parameters in {prefix}")
            module.load_state_dict(weights, strict=True)


class VisionDistillation(MoECTS):
    """Use the same segmented rollouts and checkpoints while freezing the entire V6 controller."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.policy.requires_grad_(False)
        self.policy.student_moe_encoder.fusion.requires_grad_(True)
        self.learning_rate = self.optimizer_stu_enc.param_groups[0]["lr"]

    def update(self) -> dict[str, float]:
        teacher_samples = self.teacher_num_envs * self.storage.num_transitions_per_env // self.num_mini_batches
        generator = self._mini_batch_generator(teacher_samples, self.storage.generate_mini_batch_indices())
        num_aug = self.symmetry.num_aug if self.symmetry is not None else 1
        totals, updates = self._update_student_batches(generator, teacher_samples * num_aug)
        self.storage.clear()
        return {key: value / updates for key, value in totals.items()}
