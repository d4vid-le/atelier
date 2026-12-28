"""PACS - real visual cultures for the Real Studio (v1.2).

PACS: 9,991 images, 7 classes, four real visual domains:
  photo, art_painting, cartoon, sketch

The Academy sees photographs; the stream then moves through art painting,
cartoon and sketch - three genuinely different visual cultures, 64x64 RGB.
"""

from __future__ import annotations

import io
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

PACS_URL = ("https://huggingface.co/datasets/flwrlabs/pacs/resolve/main/"
            "data/train-00000-of-00001.parquet")
DOMAINS = ["photo", "art_painting", "cartoon", "sketch"]
ACADEMY_DOMAIN = "photo"
ROOM_DOMAINS = ["art_painting", "cartoon", "sketch"]
CLASS_NAMES = ["dog", "elephant", "giraffe", "guitar", "horse", "house", "person"]

IMG_SIZE = 64
LATENT_DIM = 192
CUE_NAMES = ["hole16", "hole32", "half"]      # at 64x64: 16x16 hole, 32x32 hole, lower half
# visible-side mask sizes: hole16 -> rows 24:40; hole32 -> rows 16:48; half -> rows 32:
CUE_BOXES = {"hole16": (24, 40, 24, 40), "hole32": (16, 48, 16, 48), "half": (32, 64, 0, 64)}


# --------------------------------------------------------------------------- #
# dataset
# --------------------------------------------------------------------------- #
def download_pacs(data_dir: str | Path) -> Path:
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / "train.parquet"
    if not path.exists():
        print(f"[pacs] downloading {PACS_URL} -> {path}", flush=True)
        urllib.request.urlretrieve(PACS_URL, path)
    return path


def load_pacs(data_dir: str | Path, *, size: int = IMG_SIZE, test_frac: float = 0.2,
              split_seed: int = 0, verbose: bool = True) -> dict:
    """Load PACS, resize to size x size RGB, stratified 80/20 split per (domain, label)."""
    import pyarrow.parquet as pq

    path = download_pacs(data_dir)
    table = pq.read_table(path, columns=["image", "domain", "label"]).to_pydict()
    images = table["image"]
    domains = table["domain"]
    labels = table["label"]

    buckets: dict[tuple[str, int], list[int]] = {}
    for i, (d, y) in enumerate(zip(domains, labels)):
        buckets.setdefault((d, int(y)), []).append(i)

    rng = np.random.default_rng(split_seed)
    train_idx: list[int] = []
    test_idx: list[int] = []
    for key in sorted(buckets):
        idx = np.array(buckets[key])
        idx = idx[rng.permutation(len(idx))]
        n_test = max(1, int(round(len(idx) * test_frac)))
        test_idx.extend(idx[:n_test].tolist())
        train_idx.extend(idx[n_test:].tolist())

    def to_tensor(indices: list[int]) -> torch.Tensor:
        out = torch.empty(len(indices), 3, size, size, dtype=torch.float32)
        for k, i in enumerate(indices):
            im = Image.open(io.BytesIO(images[i]["bytes"])).convert("RGB")
            im = im.resize((size, size), Image.BILINEAR)
            arr = np.asarray(im, dtype=np.float32) / 255.0
            out[k] = torch.from_numpy(arr).permute(2, 0, 1)
        return out

    # decode each domain's train/test plates once
    train_plates = {d: to_tensor([i for i in train_idx if domains[i] == d]) for d in DOMAINS}
    test_plates = {d: to_tensor([i for i in test_idx if domains[i] == d]) for d in DOMAINS}
    train_labels = {d: torch.tensor([labels[i] for i in train_idx if domains[i] == d], dtype=torch.long)
                    for d in DOMAINS}
    test_labels = {d: torch.tensor([labels[i] for i in test_idx if domains[i] == d], dtype=torch.long)
                   for d in DOMAINS}

    if verbose:
        print("[pacs] " + "  ".join(
            f"{d}: {train_plates[d].shape[0]} train / {test_plates[d].shape[0]} test" for d in DOMAINS),
            flush=True)
        print(f"[pacs] plates resized to {size}x{size} RGB", flush=True)
    return {"train": train_plates, "test": test_plates,
            "train_labels": train_labels, "test_labels": test_labels, "size": size}


# --------------------------------------------------------------------------- #
# 64x64 studio architecture (latent 192)
# --------------------------------------------------------------------------- #
class Eye64(nn.Module):
    def __init__(self, latent_dim: int = LATENT_DIM):
        super().__init__()
        self.latent_dim = latent_dim
        self.conv1 = nn.Conv2d(3, 32, 4, 2, 1)     # 64 -> 32
        self.conv2 = nn.Conv2d(32, 64, 4, 2, 1)    # 32 -> 16
        self.conv3 = nn.Conv2d(64, 128, 4, 2, 1)   # 16 -> 8
        self.conv4 = nn.Conv2d(128, 128, 3, 1, 1)  # 8 -> 8
        self.fc = nn.Linear(128 * 8 * 8, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.conv1(x))
        h = F.gelu(self.conv2(h))
        h = F.gelu(self.conv3(h))
        h = F.gelu(self.conv4(h))
        return self.fc(h.flatten(1))


class Renderer64(nn.Module):
    def __init__(self, latent_dim: int = LATENT_DIM):
        super().__init__()
        self.latent_dim = latent_dim
        self.fc = nn.Linear(latent_dim, 128 * 8 * 8)
        self.up1 = nn.ConvTranspose2d(128, 64, 4, 2, 1)   # 8 -> 16
        self.up2 = nn.ConvTranspose2d(64, 32, 4, 2, 1)    # 16 -> 32
        self.up3 = nn.ConvTranspose2d(32, 16, 4, 2, 1)    # 32 -> 64
        self.out = nn.Conv2d(16, 3, 3, 1, 1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc(z).view(-1, 128, 8, 8)
        h = F.gelu(self.up1(h))
        h = F.gelu(self.up2(h))
        h = F.gelu(self.up3(h))
        return torch.sigmoid(self.out(h))


class Studio64(nn.Module):
    def __init__(self, latent_dim: int = LATENT_DIM):
        super().__init__()
        self.eye = Eye64(latent_dim)
        self.hand = Renderer64(latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.hand(self.eye(x))


# --------------------------------------------------------------------------- #
# cues at 64x64
# --------------------------------------------------------------------------- #
def cue_mask(x: torch.Tensor, cue: str) -> torch.Tensor:
    """1 = visible, 0 = missing, for a 64x64 batch (any RGB image tensor)."""
    r0, r1, c0, c1 = CUE_BOXES[cue]
    m = torch.ones_like(x)
    m[:, :, r0:r1, c0:c1] = 0.0
    return m


def make_cue(x: torch.Tensor, cue: str) -> torch.Tensor:
    return x * cue_mask(x, cue)


def corrupt_plates_64(plates: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Random occlusions at 64x64: holes, halves, one block, two blocks, small hole."""
    out = plates.clone()
    b = out.shape[0]
    ts = torch.randint(0, 5, (b,), generator=gen)
    for i in range(b):
        t = int(ts[i])
        if t == 0:      # centre square hole, side 12..36
            s = int(torch.randint(12, 37, (1,), generator=gen))
            a = (64 - s) // 2
            out[i, :, a:a + s, a:a + s] = 0.0
        elif t == 1:    # one half missing (4 sides)
            side = int(torch.randint(0, 4, (1,), generator=gen))
            if side == 0:
                out[i, :, 32:, :] = 0.0
            elif side == 1:
                out[i, :, :32, :] = 0.0
            elif side == 2:
                out[i, :, :, 32:] = 0.0
            else:
                out[i, :, :, :32] = 0.0
        elif t == 2:    # one random block, side 16..36
            s = int(torch.randint(16, 37, (1,), generator=gen))
            x = int(torch.randint(0, 64 - s + 1, (1,), generator=gen))
            y = int(torch.randint(0, 64 - s + 1, (1,), generator=gen))
            out[i, :, y:y + s, x:x + s] = 0.0
        elif t == 3:    # two random blocks, side 12..24
            for _ in range(2):
                s = int(torch.randint(12, 25, (1,), generator=gen))
                x = int(torch.randint(0, 64 - s + 1, (1,), generator=gen))
                y = int(torch.randint(0, 64 - s + 1, (1,), generator=gen))
                out[i, :, y:y + s, x:x + s] = 0.0
        else:           # small centre hole, side 8..16
            s = int(torch.randint(8, 17, (1,), generator=gen))
            a = (64 - s) // 2
            out[i, :, a:a + s, a:a + s] = 0.0
    return out


class CompletionHand64(nn.Module):
    """Residual MLP completing a corrupted cue latent toward the full latent (normalized)."""

    def __init__(self, d: int = LATENT_DIM, hidden: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, d),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)
