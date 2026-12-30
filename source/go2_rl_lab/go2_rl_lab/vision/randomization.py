"""Optional training-time camera perturbations for the Go2 depth student."""

import math

import torch
from torch.nn import functional as F

from .depth import FOV, DepthHistory


class RandomizedDepthHistory(DepthHistory):
    """Sample camera parameters per episode and measurement errors per captured frame."""

    def __init__(self, count: int, *, spatial: bool = False):
        super().__init__(count, max_delay=4, spatial=spatial)
        self.forward_cos = self.forward_cos.repeat(count, 1)
        self.register_buffer("noise_std", torch.zeros(count, 1))
        self.register_buffer("depth_scale", torch.ones(count, 1))
        self.register_buffer("pixel_drop", torch.zeros(count, 1))
        self.register_buffer("frame_drop", torch.zeros(count, 1))
        self.register_buffer("rows", torch.arange(self.height).view(1, -1, 1))
        self.register_buffer("cols", torch.arange(self.width).view(1, 1, -1))
        self.register_buffer("burst_left", torch.zeros(count, 1, dtype=torch.long))
        self.register_buffer("edge_prob", torch.zeros(count, 1, 1))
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
        if self.spatial:
            self.burst_left[ids] = 0
            self.edge_prob[ids] = rays.new_empty(count, 1, 1).uniform_(0, 0.15)
        local = rays.expand(count, -1, -1).clone()
        local[:, :, 1] *= torch.tan(fov.deg2rad() / 2) / math.tan(math.radians(FOV[0]) / 2)
        if self.spatial:
            vertical = rays.new_empty(count, 1).uniform_(FOV[1] - 2, FOV[1] + 2)
            local[:, :, 2] *= torch.tan(vertical.deg2rad() / 2) / math.tan(math.radians(FOV[1]) / 2)
            # Principal point error of up to one virtual pixel in either axis.
            shift = rays.new_empty(count, 1, 2).uniform_(-1, 1)
            shift[:, :, 0] *= math.tan(math.radians(FOV[0]) / 2) / 32
            shift[:, :, 1] *= math.tan(math.radians(FOV[1]) / 2) / 18
            local[:, :, 1:] += shift * local[:, :, :1]
        local = F.normalize(local, dim=-1)
        self.forward_cos[ids] = local[:, :, 0]
        return local

    def _capture(self, ranges: torch.Tensor) -> torch.Tensor:
        z = ranges * self.forward_cos
        valid = (z > 0) & (z < self.limit) & (torch.rand_like(z) >= self.pixel_drop)
        if self.spatial:
            # Stereo depth uncertainty grows with distance. Exclude ray misses before adding noise.
            valid = valid & (z >= 0.15)
            z = torch.where(valid, z, 0.0)
            std = self.noise_std * (1.0 + 0.2 * z.square())
            noisy = z * self.depth_scale + torch.randn_like(z) * std
            image = torch.where(valid, noisy.clamp(0.01, self.limit), 0.0).view(-1, self.height, self.width)
            # Mixed foreground/background returns near genuine depth discontinuities.
            near = -F.max_pool2d(-image.masked_fill(image == 0, self.limit), 3, 1, 1)
            far = F.max_pool2d(image, 3, 1, 1)
            edge = (image > 0) & (far - near > 0.10) & (torch.rand_like(image) < self.edge_prob)
            image = torch.where(edge, near + torch.rand_like(image) * (far - near), image)
        else:
            noisy = z * self.depth_scale + torch.randn_like(z) * self.noise_std
            image = torch.where(valid, noisy.clamp_min(0), self.limit).view(-1, self.height, self.width)

        # Simulate a local stereo matching failure on 20% of frames.
        hole, row, col, height, width = torch.rand(5, len(image), 1, 1, device=image.device).unbind()
        y = self.rows - (row * self.height).floor()
        x = self.cols - (col * self.width).floor()
        missing = (hole < 0.2) & (y >= 0) & (y < 2 + (height * 3).floor())
        missing = missing & (x >= 0) & (x < 2 + (width * 3).floor())
        return self._encode(image.masked_fill_(missing, 0.0 if self.spatial else self.limit))

    def forward(self, ranges: torch.Tensor, step: int) -> torch.Tensor:
        slot = step % self.length
        frame = self._capture(ranges)
        if step == self.last_step:
            # A second observation after a partial reset only refreshes the reset cameras.
            frame = torch.where((self.first < 0)[:, None, None], frame, self.frames[:, slot])
        else:
            dropped = (torch.rand_like(self.frame_drop) < self.frame_drop) & (self.first[:, None] >= 0)
            if self.spatial:
                # A burst holds the last delivered image for 2-4 ticks, never across resets.
                active = self.first[:, None] >= 0
                start = active & (self.burst_left == 0) & (torch.rand_like(self.frame_drop) < 0.01)
                self.burst_left.copy_(torch.where(start, torch.randint_like(self.burst_left, 2, 5), self.burst_left))
                dropped = dropped | (active & (self.burst_left > 0))
                self.burst_left.sub_(1).clamp_min_(0)
            frame = torch.where(dropped[:, :, None], self.frames[:, (step - 1) % self.length], frame)
        self.frames[:, slot] = frame
        self.last_step = step
        return self._gather(step)
