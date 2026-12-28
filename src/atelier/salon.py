"""The Period Eye and the Salon.

The Period Eye is the selector: given the current schema and the archive, it
looks at every archived plate, measures how badly the Hand would draw it now,
and pulls the worst-drawn plates (per period) for re-study. The Salon is the
re-study session itself: one pass of corrections over those plates.
"""

from __future__ import annotations

import numpy as np
import torch

from .archive import PLATE_BYTES


@torch.no_grad()
def archive_errors(eye, hand, plates_u8: np.ndarray, device, batch_size: int = 512) -> np.ndarray:
    """Current rendering error for every archived plate, shape (N,)."""
    eye.eval()
    hand.eval()
    n = plates_u8.shape[0]
    out = np.empty(n, dtype=np.float32)
    for s in range(0, n, batch_size):
        chunk = plates_u8[s:s + batch_size].astype(np.float32) / 255.0
        xb = torch.from_numpy(chunk).view(-1, 1, 28, 28).to(device)
        xhat = hand(eye(xb))
        err = ((xhat - xb) ** 2).flatten(1).mean(dim=1).cpu().numpy()
        out[s:s + len(err)] = err
    return out


def top_per_period(score: np.ndarray, periods: np.ndarray, per_period: int) -> np.ndarray:
    """Highest-scoring plates, at most ``per_period`` taken from each period."""
    chosen: list[int] = []
    for p in sorted(np.unique(periods).tolist()):
        idx = np.flatnonzero(periods == p)
        k = min(per_period, idx.size)
        top = idx[np.argsort(-score[idx], kind="stable")[:k]]
        chosen.extend(top.tolist())
    return np.array(sorted(chosen), dtype=np.int64)


def select_period_eye(eye, hand, archive, *, per_period: int, device,
                      baseline_errors: np.ndarray | None = None,
                      batch_size: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Surprise-driven selection: the plates that have fallen furthest.

    ``baseline_errors`` is each plate's rendering error at the moment it was
    learned. A plate's *surprise* is how much worse it is drawn now than it was
    on the day it was learned: current error minus baseline error. Without a
    baseline, raw current error is used. At most ``per_period`` plates are
    taken from each period, so older rooms are never crowded out by the newest.

    Returns (indices, per-plate errors).
    """
    plates = archive.plates()
    periods = archive.periods()
    errs = archive_errors(eye, hand, plates, device, batch_size)
    score = errs if baseline_errors is None else errs - baseline_errors
    chosen = top_per_period(score, periods, per_period)
    return chosen, errs


def select_random(archive, n: int, seed: int) -> np.ndarray:
    """The dull alternative: pull ``n`` archived plates uniformly at random."""
    rng = np.random.default_rng(seed)
    total = len(archive.entries)
    n = min(n, total)
    return np.sort(rng.choice(total, size=n, replace=False)).astype(np.int64)


def plates_to_tensor(plates_u8: np.ndarray, indices: np.ndarray, device) -> torch.Tensor:
    sel = plates_u8[indices].astype(np.float32) / 255.0
    return torch.from_numpy(sel).view(-1, 1, 28, 28).to(device)
