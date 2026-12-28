"""The Eye (frozen encoder) and the Hand (plastic schema / renderer).

In v0 the Hand and the Renderer coincide: the schema *is* the plastic set of
renderer weights. The Eye is trained once in the Academy and then never
touched again. Everything downstream is allowed to drift.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import LATENT_DIM


class Eye(nn.Module):
    """Frozen encoder: the visual vocabulary won in the Academy."""

    def __init__(self, latent_dim: int = LATENT_DIM):
        super().__init__()
        self.latent_dim = latent_dim
        self.conv1 = nn.Conv2d(1, 32, 4, 2, 1)   # 28 -> 14
        self.conv2 = nn.Conv2d(32, 64, 4, 2, 1)  # 14 -> 7
        self.conv3 = nn.Conv2d(64, 64, 3, 1, 1)  # 7 -> 7
        self.fc = nn.Linear(64 * 7 * 7, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.conv1(x))
        h = F.gelu(self.conv2(h))
        h = F.gelu(self.conv3(h))
        return self.fc(h.flatten(1))


class Renderer(nn.Module):
    """The plastic Hand/Schema: renders a latent into a visible plate."""

    def __init__(self, latent_dim: int = LATENT_DIM):
        super().__init__()
        self.latent_dim = latent_dim
        self.fc = nn.Linear(latent_dim, 64 * 7 * 7)
        self.up1 = nn.ConvTranspose2d(64, 32, 4, 2, 1)  # 7 -> 14
        self.up2 = nn.ConvTranspose2d(32, 16, 4, 2, 1)  # 14 -> 28
        self.out = nn.Conv2d(16, 1, 3, 1, 1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc(z).view(-1, 64, 7, 7)
        h = F.gelu(self.up1(h))
        h = F.gelu(self.up2(h))
        return torch.sigmoid(self.out(h))


class Academy(nn.Module):
    """Eye + base Renderer, trained jointly once on the Academy plates."""

    def __init__(self, latent_dim: int = LATENT_DIM):
        super().__init__()
        self.eye = Eye(latent_dim)
        self.hand = Renderer(latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.hand(self.eye(x))


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())
