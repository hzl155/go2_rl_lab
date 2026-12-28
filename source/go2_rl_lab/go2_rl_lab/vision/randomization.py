"""Optional training-time camera perturbations for the Go2 depth student."""

import math

import torch
from torch.nn import functional as F

from .depth import FOV, DepthHistory


class RandomizedDepthHistory(DepthHistory):
    """Sample camera parameters per episode and measurement errors per captured frame."""

    def __init__(self, count: int):
        super().__init__(count, max_delay=4)
        self.forward_cos = self.forward_cos.repeat(count, 1)
        self.register_buffer("noise_std", torch.zeros(count, 1))
        self.register_buffer("depth_scale", torch.ones(count, 1))
        self.register_buffer("pixel_drop", torch.zeros(count, 1))
        self.register_buffer("frame_drop", torch.zeros(count, 1))
        self.register_buffer("rows", torch.arange(self.height).view(1, -1, 1))
        self.register_buffer("cols", torch.arange(self.width).view(1, 1, -1))
        self.last_step = -1

    def randomize(self, ids, rays: torch.Tensor) -> torch.Tensor:
        """Return local unit rays for the selected environments, before mount rotation."""
        count = self.delay[ids].numel()
        self.delay[ids] = torch.randint_like(self.delay[ids], 5)
        self.noise_std[ids] = rays.new_empty(count, 1).uniform_(0, 0.02)
        self.depth_scale[ids] = rays.new_empty(count, 1).uniform_(0.98, 1.02)
        self.pixel_drop[ids] = rays.new_empty(count, 1).uniform_(0, 0.05)
        self.frame_drop[ids] = rays.new_empty(count, 1).uniform_(0, 0.05)

        # The horizontal focal length affects both ray casting and the optical Z projection.
        fov = rays.new_empty(count, 1).uniform_(FOV[0] - 3, FOV[0] + 3)
        local = rays.expand(count, -1, -1).clone()
        local[:, :, 1] *= torch.tan(fov.deg2rad() / 2) / math.tan(math.radians(FOV[0]) / 2)
        local = F.normalize(local, dim=-1)
        self.forward_cos[ids] = local[:, :, 0]
        return local

    def _capture(self, ranges: torch.Tensor) -> torch.Tensor:
        z = ranges * self.forward_cos
        valid = (z > 0) & (z < self.limit) & (torch.rand_like(z) >= self.pixel_drop)
        noisy = z * self.depth_scale + torch.randn_like(z) * self.noise_std
        image = torch.where(valid, noisy.clamp_min(0), self.limit).view(-1, self.height, self.width)

        # Simulate a local stereo matching failure on 20% of frames.
        hole, row, col, height, width = torch.rand(5, len(image), 1, 1, device=image.device).unbind()
        y = self.rows - (row * self.height).floor()
        x = self.cols - (col * self.width).floor()
        missing = (hole < 0.2) & (y >= 0) & (y < 2 + (height * 3).floor())
        missing = missing & (x >= 0) & (x < 2 + (width * 3).floor())
        return self._encode(image.masked_fill_(missing, self.limit))

    def forward(self, ranges: torch.Tensor, step: int) -> torch.Tensor:
        slot = step % self.length
        frame = self._capture(ranges)
        if step == self.last_step:
            # A second observation after a partial reset only refreshes the reset cameras.
            frame = torch.where((self.first < 0)[:, None, None], frame, self.frames[:, slot])
        else:
            dropped = (torch.rand_like(self.frame_drop) < self.frame_drop) & (self.first[:, None] >= 0)
            frame = torch.where(dropped[:, :, None], self.frames[:, (step - 1) % self.length], frame)
        self.frames[:, slot] = frame
        self.last_step = step
        return self._gather(step)
