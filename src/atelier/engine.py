"""The engine loop: perceive -> render -> compare -> correct.

There is no separate training phase. ``train_schema`` is the same correction
step used by the stream, by the Salon, and by the recovery experiment: the
Hand is nudged to draw what the Eye just saw.
"""

from __future__ import annotations

import copy

import torch
import torch.nn.functional as F


def clone_hand(hand: torch.nn.Module) -> torch.nn.Module:
    clone = copy.deepcopy(hand)
    return clone.eval()


@torch.no_grad()
def per_plate_errors(eye, hand, images: torch.Tensor, batch_size: int = 512) -> torch.Tensor:
    """Per-plate mean squared rendering error, shape (N,)."""
    eye.eval()
    hand.eval()
    out = []
    for i in range(0, images.shape[0], batch_size):
        xb = images[i:i + batch_size]
        xhat = hand(eye(xb))
        out.append(((xhat - xb) ** 2).flatten(1).mean(dim=1))
    return torch.cat(out)


@torch.no_grad()
def evaluate_periods(eye, hand, test_plates: dict[int, torch.Tensor]) -> dict[int, float]:
    """Closed-book rendering error on the held-out plates of every period."""
    return {p: float(per_plate_errors(eye, hand, x).mean().item()) for p, x in test_plates.items()}


@torch.no_grad()
def render_plates(eye, hand, images: torch.Tensor) -> torch.Tensor:
    """Return the Hand's drawings of ``images`` as a (N,1,28,28) CPU tensor."""
    eye.eval()
    hand.eval()
    return hand(eye(images)).cpu()


def train_schema(
    eye,
    hand,
    images: torch.Tensor,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: torch.device | None = None,
) -> torch.nn.Module:
    """Correct the Hand so it renders ``images`` from the frozen Eye's latents."""
    if device is None:
        device = next(hand.parameters()).device
    eye.eval()
    hand.to(device)
    hand.train()
    images = images.to(device)

    opt = torch.optim.Adam(hand.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed)
    n = images.shape[0]

    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size].to(device)
            xb = images[idx]
            with torch.no_grad():
                zb = eye(xb)
            xhat = hand(zb)
            loss = F.mse_loss(xhat, xb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    hand.eval()
    return hand


def train_academy(academy, images: torch.Tensor, *, epochs: int, batch_size: int,
                  lr: float, seed: int, device: torch.device) -> torch.nn.Module:
    """One-time Academy: learn Eye and base Renderer together on upright plates."""
    academy.to(device)
    academy.train()
    images = images.to(device)
    opt = torch.optim.Adam(academy.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed)
    n = images.shape[0]

    for ep in range(epochs):
        perm = torch.randperm(n, generator=gen)
        total, steps = 0.0, 0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size].to(device)
            xb = images[idx]
            loss = F.mse_loss(academy(xb), xb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.item())
            steps += 1
        print(f"  academy epoch {ep + 1}/{epochs}  mse={total / steps:.5f}", flush=True)

    academy.eval()
    return academy
