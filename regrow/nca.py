"""Neural Cellular Automaton, following "Growing Neural Cellular Automata" (Mordvintsev et al., Distill, 2020).

Every cell holds CHANNELS numbers: RGBA (what you see) plus hidden channels (the cell's private memory).
One update step:
  1. perceive: each cell reads its 3x3 neighbourhood through identity, Sobel-x and Sobel-y filters
  2. decide:   the same small network (two 1x1 convolutions) maps that perception to a change
  3. fire:     only a random half of the cells apply their change (no global clock)
  4. survive:  a cell stays alive only if a living cell (alpha > 0.1) is in its 3x3 neighbourhood
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

CHANNELS = 16
HIDDEN = 128
ALIVE_THRESHOLD = 0.1


def _filters() -> torch.Tensor:
    ident = torch.tensor([[0, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=torch.float32)
    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32) / 8.0
    sobel_y = sobel_x.T
    return torch.stack([ident, sobel_x, sobel_y])  # (3, 3, 3)


def alive_mask(x: torch.Tensor) -> torch.Tensor:
    return F.max_pool2d(x[:, 3:4], kernel_size=3, stride=1, padding=1) > ALIVE_THRESHOLD


class NCA(nn.Module):
    def __init__(self, channels: int = CHANNELS, hidden: int = HIDDEN, fire_rate: float = 0.5):
        super().__init__()
        self.channels = channels
        self.fire_rate = fire_rate
        k = _filters().repeat(channels, 1, 1).unsqueeze(1)  # (3*C, 1, 3, 3), depthwise
        self.register_buffer("kernel", k)
        self.fc1 = nn.Conv2d(3 * channels, hidden, 1)
        self.fc2 = nn.Conv2d(hidden, channels, 1, bias=False)
        nn.init.zeros_(self.fc2.weight)  # start by doing nothing: keeps early training stable

    def perceive(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, self.kernel, padding=1, groups=self.channels)

    def forward(self, x: torch.Tensor, fire_rate: float | None = None) -> torch.Tensor:
        pre = alive_mask(x)
        dx = self.fc2(F.relu(self.fc1(self.perceive(x))))
        p = self.fire_rate if fire_rate is None else fire_rate
        fire = (torch.rand_like(x[:, :1]) <= p).float()
        x = x + dx * fire
        post = alive_mask(x)
        return x * (pre & post).float()


def seed(n: int, grid: int, channels: int = CHANNELS) -> torch.Tensor:
    """n empty grids with a single living cell in the centre (alpha and hidden channels set to 1)."""
    x = torch.zeros(n, channels, grid, grid)
    x[:, 3:, grid // 2, grid // 2] = 1.0
    return x


def to_rgb(x: torch.Tensor) -> torch.Tensor:
    """Premultiplied RGBA to RGB on a white background, clipped to [0, 1]."""
    rgb, a = x[:, :3], x[:, 3:4].clamp(0, 1)
    return (1.0 - a + rgb).clamp(0, 1)
