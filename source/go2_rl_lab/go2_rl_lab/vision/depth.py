# Adapted from Parkour MJLab, Copyright 2026 yhx1203.
# SPDX-License-Identifier: Apache-2.0
"""Go2 PIE optical depth, shared by Isaac Lab and the TorchScript deployment."""

import math

import torch
from torch import nn
from torch.nn import functional as F


MOUNT = (0.345, 0.0, 0.07)
PITCH = math.radians(20.0)
FOV = (89.51, 58.29)
MAX_DEPTH = 2.5
AGES = (35, 30, 25, 20, 15, 10, 5, 0)
SHAPE = (len(AGES), 18, 32)
FULL_SHAPE = (len(AGES), 36, 64)
FULL_MAX_DEPTH = 4.0


def camera_rays(spatial: bool = False) -> torch.Tensor:
    """Use the full pinhole image or its original lower-center crop."""
    cols = torch.arange(64) if spatial else torch.arange(16, 48)
    rows = torch.arange(36) if spatial else torch.arange(18, 36)
    y = (31.5 - cols) * (math.tan(math.radians(FOV[0] / 2)) / 32)
    z = (17.5 - rows) * (math.tan(math.radians(FOV[1] / 2)) / 18)
    up, left = torch.meshgrid(z, y, indexing="ij")
    return F.normalize(torch.stack((torch.ones_like(up), left, up), -1).view(-1, 3), dim=1)


def nominal_rotation() -> torch.Tensor:
    """Map forward-left-up camera coordinates into the base frame."""
    c, s = math.cos(PITCH), math.sin(PITCH)
    return torch.tensor([[c, 0, s], [0, 1, 0], [-s, 0, c]])


class DepthHistory(nn.Module):
    """Project ray lengths into optical Z and gather eight frames per environment."""

    def __init__(self, count: int, max_delay: int = 1, *, spatial: bool = False):
        super().__init__()
        self.spatial = spatial
        self.height, self.width = (FULL_SHAPE if spatial else SHAPE)[1:]
        self.limit = FULL_MAX_DEPTH if spatial else MAX_DEPTH
        self.length = AGES[0] + max_delay + 1
        weights = torch.exp(-0.5 * torch.arange(-1, 2).float().square())
        weights /= weights.sum()
        self.register_buffer("kernel", torch.outer(weights, weights)[None, None])
        self.register_buffer("forward_cos", camera_rays(spatial)[:, 0].contiguous())
        self.register_buffer("ages", torch.tensor(AGES))
        self.register_buffer("ids", torch.arange(count))
        self.register_buffer("delay", torch.zeros(count, dtype=torch.long))
        self.register_buffer("first", torch.full((count,), -1, dtype=torch.long))
        self.register_buffer("frames", torch.zeros(count, self.length, self.height, self.width, dtype=torch.uint8))

    def _encode(self, z: torch.Tensor) -> torch.Tensor:
        if self.spatial:
            # Exclude misses from the blur. Byte zero is reserved for unknown pixels.
            valid = (z > 0) & (z <= self.limit)
            values = torch.where(valid, z, 0.0)
            pair = torch.cat((values, valid.to(z.dtype)), dim=0).reshape(-1, 1, self.height, self.width)
            blurred = F.conv2d(F.pad(pair, (1, 1, 1, 1), mode="reflect"), self.kernel)
            total, weight = blurred[:, 0].chunk(2, dim=0)
            mean = total / weight.clamp_min(1.0e-6)
            encoded = (mean / self.limit * 255).round().clamp(1, 255)
            return encoded.masked_fill(~valid.reshape_as(encoded), 0).byte()
        z = torch.where((z >= 0) & torch.isfinite(z), z.clamp_max(self.limit), self.limit)
        image = z.view(-1, 1, self.height, self.width)
        blurred = F.conv2d(F.pad(image, (1, 1, 1, 1), mode="reflect"), self.kernel)
        return (blurred[:, 0].clamp(0, self.limit) / self.limit * 255).round().byte()

    def _gather(self, step: int) -> torch.Tensor:
        self.first.masked_fill_(self.first < 0, step)
        ticks = torch.maximum(self.first[:, None], step - self.delay[:, None] - self.ages)
        return self.frames[self.ids[:, None], ticks % self.length]

    def forward(self, ranges: torch.Tensor, step: int) -> torch.Tensor:
        """Repeated reads within the same control tick never advance history."""
        self.frames[:, step % self.length] = self._encode(ranges * self.forward_cos)
        return self._gather(step)
