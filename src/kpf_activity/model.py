"""Tiny CNN. Predicts daily sunspot number from a downsampled L0 frame."""

from __future__ import annotations

import torch
import torch.nn as nn


class ActivityCNN(nn.Module):
    """Conv-3 + global-avg-pool + linear head. ~50k params."""

    def __init__(self, in_channels: int = 4) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 16, 5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )
        self.head = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.conv(x)).squeeze(-1)
