"""Fashion-MNIST, re-hung as six visual conventions (periods).

Every period is a deterministic transformation of the same grayscale plate.
The stream shows the *same* 5,000 garments under every new convention, so the
only thing that changes is how the world is drawn.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision.datasets import FashionMNIST

from .config import ACADEMY_N, STREAM_N, TEST_PER_CLASS

CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]


def _rotate(x: torch.Tensor, degrees: float) -> torch.Tensor:
    """Rotate a batch (B,1,H,W) about its centre, zero-filled corners."""
    b = x.shape[0]
    rad = math.radians(degrees)
    c, s = math.cos(rad), math.sin(rad)
    theta = torch.tensor([[c, -s, 0.0], [s, c, 0.0]], dtype=x.dtype, device=x.device)
    theta = theta.unsqueeze(0).expand(b, 2, 3)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def apply_period(x: torch.Tensor, period: int) -> torch.Tensor:
    """Apply visual convention ``period`` to a batch of plates in [0,1]."""
    if period == 0:
        return x
    if period == 1:      # Mannerism: tilted +28 degrees
        return _rotate(x, 28.0)
    if period == 2:      # Counter-Mannerism: tilted -28 degrees
        return _rotate(x, -28.0)
    if period == 3:      # The Close-Up: centre 16x16 crop, enlarged to 28x28
        crop = x[:, :, 6:22, 6:22]
        return F.interpolate(crop, size=(28, 28), mode="bilinear", align_corners=False)
    if period == 4:      # The Mosaic: 4x4 tiles
        small = F.interpolate(x, size=(4, 4), mode="area")
        return F.interpolate(small, size=(28, 28), mode="nearest")
    if period == 5:      # The Negative: tones inverted
        return 1.0 - x
    raise ValueError(f"unknown period {period}")


def load_data(data_dir: str | Path, device: torch.device | str = "cpu"):
    """Download/load Fashion-MNIST and prepare the exhibition.

    Returns a dict with:
      - ``x_train``: (60000,1,28,28) float tensor in [0,1] (CPU)
      - ``y_train``: (60000,) long tensor
      - ``y_test``: (10000,) long tensor
      - ``stream_idx``: (STREAM_N,) indices recurring in every period
      - ``academy_idx``: (ACADEMY_N,) indices studied in the Academy
      - ``test_plates``: {period: (N_test,1,28,28) tensor on device}
      - ``stream_plates``: {period: (STREAM_N,1,28,28) CPU tensor}
      - ``test_labels``: labels of the held-out plates
      - ``sample_pos``: index (within the held-out set) of the triptych object
    """
    root = str(data_dir)
    train = FashionMNIST(root=root, train=True, download=True)
    test = FashionMNIST(root=root, train=False, download=True)

    def _images(ds) -> torch.Tensor:
        data = ds.data
        if not torch.is_tensor(data):
            data = torch.from_numpy(data)
        return data.float().div_(255.0).unsqueeze(1)

    def _labels(ds) -> torch.Tensor:
        labels = ds.targets
        return labels.long() if torch.is_tensor(labels) else torch.from_numpy(labels).long()

    x_train = _images(train)
    y_train = _labels(train)
    x_test_all = _images(test)
    y_test_all = _labels(test)

    # The recurring 5,000 garments that appear in every convention.
    g = torch.Generator().manual_seed(11)
    stream_idx = torch.randperm(len(x_train), generator=g)[:STREAM_N]

    # The Academy studies a broad, unlabeled sample of upright plates once.
    g = torch.Generator().manual_seed(23)
    academy_idx = torch.randperm(len(x_train), generator=g)[:ACADEMY_N]

    # Balanced held-out set: 50 plates per class, the same objects per period.
    g = torch.Generator().manual_seed(7)
    test_idx = []
    for c in range(10):
        c_idx = torch.nonzero(y_test_all == c, as_tuple=False).flatten()
        perm = torch.randperm(len(c_idx), generator=g)[:TEST_PER_CLASS]
        test_idx.append(c_idx[perm])
    test_idx = torch.cat(test_idx)
    test_labels = y_test_all[test_idx]
    x_test = x_test_all[test_idx]

    if isinstance(device, str):
        device = torch.device(device)

    test_plates = {p: apply_period(x_test, p).to(device) for p in range(6)}
    stream_base = x_train[stream_idx]
    stream_plates = {p: apply_period(stream_base, p) for p in range(6)}
    academy_plates = x_train[academy_idx].clone()

    # Choose the triptych object: first held-out sneaker.
    sample_pos = int(torch.nonzero(test_labels == 7, as_tuple=False)[0])

    return {
        "x_train": x_train,
        "y_train": y_train,
        "y_test": y_test_all,
        "stream_idx": stream_idx,
        "academy_idx": academy_idx,
        "test_plates": test_plates,
        "stream_plates": stream_plates,
        "academy_plates": academy_plates,
        "test_labels": test_labels,
        "sample_pos": sample_pos,
        "x_test": x_test,          # the 500 held-out plates, upright (CPU)
        "test_idx": test_idx,      # their indices in the FashionMNIST test set
    }
