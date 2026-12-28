"""Step 3 - the Associative Hand (v1).

Step 2b found v0's clearest failure: partial cues. The frozen Eye's latent of
a half-missing plate is far from every full-plate latent, and the Hand cannot
inpaint. v1 gives the Hand a memory - a fast-weight association from corrupted
cue latents to full-plate latents, written from the archive without labels:

  raw        v0 baseline: use the cue latent as-is (no memory)
  linear_w   one-shot linear associative memory (ridge on archive pairs), 97x96
  kernel_w   one-shot random-feature (tanh) associative memory (ridge), 609x96
  mlp        learned completion Hand: residual MLP trained on archive corruptions

The Renderer is the Step-2a winner: a Hand trained with archive-interleaved
replay. Evaluation uses the Step-2b probes (600 archived plates) and the same
three cues: centre holes 8x8 and 16x16, and lower half missing.

Usage:
    python -m atelier.assoc                 # 5 seeds, ~3 min on MPS
    python -m atelier.assoc --seeds 0
Outputs: results/assoc/{report.json, summary.csv, fig_assoc.png}
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config as C
from .data import load_data
from .engine import clone_hand, evaluate_periods, train_academy
from .figures import fig_assoc
from .models import Academy
from .protocol import encode_plates, make_cue, nearest_idx, probe_indices
from .validate import (
    ALLP,
    OLD,
    _mean_on,
    _s_academy,
    _s_stream,
    _seed_all,
    _summ,
    _train_reservoir_mixed,
    build_archive_u8,
)

DEFAULT_SEEDS = [0, 1, 2, 3, 4]
CUE_NAMES = ["hole8", "hole16", "half"]
METHODS = ["raw", "linear_w", "kernel_w", "mlp"]
METHOD_LABELS = {
    "raw": "v0 · cue latent as-is",
    "linear_w": "Linear fast weights (97×96)",
    "kernel_w": "Kernel fast weights (609×96)",
    "mlp": "Learned completion Hand (MLP)",
}

MLP_STEPS = 3000
MLP_BATCH = 512
MLP_HIDDEN = 384
KERNEL_FEATURES = 512
N_RIDGE_CUES = 3          # corruptions per archived plate for one-shot memories
FIT_LAMBDA = 1.0
KERNEL_SEED = 777


# --------------------------------------------------------------------------- #
# corruption distribution (shared by the one-shot memories and the MLP)
# --------------------------------------------------------------------------- #
def corrupt_batch(plates: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Random occlusions: centre holes, halves, random blocks, two blocks, small holes."""
    out = plates.clone()
    b = out.shape[0]
    ts = torch.randint(0, 5, (b,), generator=gen)
    for i in range(b):
        t = int(ts[i])
        if t == 0:      # centre square hole, side 6..18
            s = int(torch.randint(6, 19, (1,), generator=gen))
            a = (28 - s) // 2
            out[i, :, a:a + s, a:a + s] = 0.0
        elif t == 1:    # one half missing (4 sides)
            side = int(torch.randint(0, 4, (1,), generator=gen))
            if side == 0:
                out[i, :, 14:, :] = 0.0
            elif side == 1:
                out[i, :, :14, :] = 0.0
            elif side == 2:
                out[i, :, :, 14:] = 0.0
            else:
                out[i, :, :, :14] = 0.0
        elif t == 2:    # one random block 8..18
            s = int(torch.randint(8, 19, (1,), generator=gen))
            x = int(torch.randint(0, 28 - s + 1, (1,), generator=gen))
            y = int(torch.randint(0, 28 - s + 1, (1,), generator=gen))
            out[i, :, y:y + s, x:x + s] = 0.0
        elif t == 3:    # two random blocks 6..12
            for _ in range(2):
                s = int(torch.randint(6, 13, (1,), generator=gen))
                x = int(torch.randint(0, 28 - s + 1, (1,), generator=gen))
                y = int(torch.randint(0, 28 - s + 1, (1,), generator=gen))
                out[i, :, y:y + s, x:x + s] = 0.0
        else:           # small centre hole 4..8
            s = int(torch.randint(4, 9, (1,), generator=gen))
            a = (28 - s) // 2
            out[i, :, a:a + s, a:a + s] = 0.0
    return out


# --------------------------------------------------------------------------- #
# the memories
# --------------------------------------------------------------------------- #
def fit_ridge(X: np.ndarray, Y: np.ndarray, lam: float = FIT_LAMBDA) -> np.ndarray:
    """Closed-form associative write: W = (X^T X + lam I)^-1 X^T Y, shape (d, 96)."""
    d = X.shape[1]
    A = X.T @ X + lam * np.eye(d, dtype=np.float32)
    return np.linalg.solve(A, X.T @ Y).astype(np.float32)


def linear_features(z: np.ndarray) -> np.ndarray:
    return np.hstack([z, np.ones((z.shape[0], 1), np.float32)]).astype(np.float32)


def kernel_features(z: np.ndarray, R: np.ndarray, bias: np.ndarray) -> np.ndarray:
    return np.hstack([z, np.tanh(z @ R + bias), np.ones((z.shape[0], 1), np.float32)]).astype(np.float32)


class CompletionHand(nn.Module):
    """Residual MLP completing a corrupted cue latent toward the full latent (normalized space)."""

    def __init__(self, d: int = 96, hidden: int = MLP_HIDDEN):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, d),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


def train_completion(eye, arch: torch.Tensor, Z: np.ndarray, mu: np.ndarray, sd: np.ndarray,
                     *, seed: int, steps: int, batch: int, device) -> CompletionHand:
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    model = CompletionHand().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    arch_dev = arch.to(device)
    mu_t = torch.from_numpy(mu).to(device)
    sd_t = torch.from_numpy(sd).to(device)
    Zn_dev = torch.from_numpy((Z - mu) / sd).to(device)
    n = arch.shape[0]
    for _ in range(steps):
        idx = torch.randint(0, n, (batch,), generator=gen)
        xb = arch_dev[idx.to(device)]
        cb = corrupt_batch(xb.cpu(), gen).to(device)
        with torch.no_grad():
            zc = (eye(cb) - mu_t) / sd_t
        pred = model(zc)
        loss = F.mse_loss(pred, Zn_dev[idx.to(device)])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    model.eval()
    return model


# --------------------------------------------------------------------------- #
# one seed
# --------------------------------------------------------------------------- #
def run_seed(seed: int, data: dict, device, log=print) -> dict:
    t_seed = time.time()
    _seed_all(seed)
    test_plates = data["test_plates"]
    stream_plates = data["stream_plates"]

    # ---- Academy + v1 Renderer (archive-interleaved replay, Step 2a winner) --
    t0 = time.time()
    academy = Academy().to(device)
    train_academy(
        academy, data["academy_plates"], epochs=C.ACADEMY_EPOCHS,
        batch_size=C.ACADEMY_BATCH, lr=C.ACADEMY_LR,
        seed=_s_academy(seed), device=device,
    )
    eye = academy.eye.eval()
    eye.requires_grad_(False)
    hand = clone_hand(academy.hand).to(device)
    seen = stream_plates[0].clone()
    for p in C.STREAM_PERIODS:
        seen = torch.cat([seen, stream_plates[p]], dim=0)
        _train_reservoir_mixed(
            eye, hand, stream_plates[p], seen, epochs=C.STREAM_EPOCHS,
            batch_size=C.STREAM_BATCH, lr=C.STREAM_LR,
            seed=_s_stream(seed, p), device=device,
        )
    v1_eval = evaluate_periods(eye, hand, test_plates)
    t_renderer = time.time() - t0
    log(f"  [seed {seed}] academy+v1 renderer {t_renderer:.1f}s  "
        f"old={_mean_on(v1_eval, OLD):.4f}")

    # ---- archive latents + probes -----------------------------------------
    arch_u8 = build_archive_u8(stream_plates)
    arch = torch.from_numpy(arch_u8.astype(np.float32) / 255.0).view(-1, 1, 28, 28)
    Z = encode_plates(eye, arch, device).numpy().astype(np.float32)     # (30000, 96)
    mu = Z.mean(0, keepdims=True).astype(np.float32)
    sd = (Z.std(0, keepdims=True) + 1e-6).astype(np.float32)
    pidx = probe_indices()
    probes = arch[pidx]
    z_cues = {
        cue: encode_plates(eye, make_cue(probes, cue), device).numpy().astype(np.float32)
        for cue in CUE_NAMES
    }

    @torch.no_grad()
    def intact_mse() -> float:
        xh = hand(eye(probes.to(device)))
        return float(((xh.cpu() - probes) ** 2).flatten(1).mean(1).mean().item())

    intact = intact_mse()

    # ---- one-shot memories: corruptions of archived plates -> full latents --
    t0 = time.time()
    gen_np = np.random.default_rng(3000 + seed)
    gen_t = torch.Generator().manual_seed(4000 + seed)
    cue_chunks = []
    for _ in range(N_RIDGE_CUES):
        cups = corrupt_batch(arch, gen_t)
        cue_chunks.append(encode_plates(eye, cups, device).numpy().astype(np.float32))
    Z_cues = np.concatenate(cue_chunks, axis=0)                         # (90000, 96)
    Y = np.tile(Z, (N_RIDGE_CUES, 1))                                   # (90000, 96)
    W_lin = fit_ridge(linear_features(Z_cues), Y)
    R = gen_np.normal(0.0, 1.0 / math.sqrt(96), size=(96, KERNEL_FEATURES)).astype(np.float32)
    bias = gen_np.normal(0.0, 0.5, size=(KERNEL_FEATURES,)).astype(np.float32)
    W_ker = fit_ridge(kernel_features(Z_cues, R, bias), Y)
    t_oneshot = time.time() - t0
    log(f"  [seed {seed}] one-shot memories written {t_oneshot:.1f}s")

    # ---- learned completion Hand ------------------------------------------
    t0 = time.time()
    mlp = train_completion(eye, arch, Z, mu, sd, seed=5000 + seed,
                           steps=MLP_STEPS, batch=MLP_BATCH, device=device)
    t_mlp = time.time() - t0
    log(f"  [seed {seed}] completion MLP trained {t_mlp:.1f}s")

    # ---- evaluate every method on every cue --------------------------------
    @torch.no_grad()
    def score(z_hat: np.ndarray) -> dict:
        idx = nearest_idx(torch.from_numpy(z_hat), torch.from_numpy(Z)).numpy()
        top1 = float((idx == pidx).mean())
        direct = hand(torch.from_numpy(z_hat).to(device)).cpu()
        retrieved = hand(torch.from_numpy(Z[idx]).to(device)).cpu()
        return {
            "top1": top1,
            "mse_direct": float(((direct - probes) ** 2).flatten(1).mean(1).mean().item()),
            "mse_retrieved": float(((retrieved - probes) ** 2).flatten(1).mean(1).mean().item()),
        }

    def predict(method: str, cue: str) -> np.ndarray:
        zq = z_cues[cue]
        if method == "raw":
            return zq
        if method == "linear_w":
            return linear_features(zq) @ W_lin
        if method == "kernel_w":
            return kernel_features(zq, R, bias) @ W_ker
        if method == "mlp":
            zt = (torch.from_numpy(zq) - torch.from_numpy(mu)) / torch.from_numpy(sd)
            with torch.no_grad():
                pred = mlp(zt.to(device)).cpu().numpy()
            return pred * sd + mu
        raise ValueError(method)

    results: dict[str, dict[str, dict]] = {}
    for method in METHODS:
        results[method] = {cue: score(predict(method, cue)) for cue in CUE_NAMES}

    rec = {
        "seed": seed,
        "v1_renderer": {"old": _mean_on(v1_eval, OLD), "all": _mean_on(v1_eval, ALLP),
                        "per_period": {str(p): float(v1_eval[p]) for p in ALLP}},
        "intact_mse": intact,
        "results": results,
        "seconds": {"renderer": t_renderer, "oneshot": t_oneshot, "mlp": t_mlp,
                    "seed_total": time.time() - t_seed},
    }
    log(f"  [seed {seed}] intact={intact:.4f} | " + " | ".join(
        f"{m}: " + "/".join(f"{results[m][c]['top1']*100:.0f}%" for c in CUE_NAMES)
        for m in METHODS))
    return rec


# --------------------------------------------------------------------------- #
# aggregation / output
# --------------------------------------------------------------------------- #
def aggregate(records: list[dict]) -> dict:
    methods = {}
    for m in METHODS:
        methods[m] = {}
        for cue in CUE_NAMES:
            top1 = [r["results"][m][cue]["top1"] for r in records]
            md = [r["results"][m][cue]["mse_direct"] for r in records]
            mr = [r["results"][m][cue]["mse_retrieved"] for r in records]
            methods[m][cue] = {"top1": _summ(top1), "mse_direct": _summ(md),
                               "mse_retrieved": _summ(mr)}
    v1_old = [r["v1_renderer"]["old"] for r in records]
    intact = [r["intact_mse"] for r in records]
    return {
        "config": {"seeds": [r["seed"] for r in records], "cues": CUE_NAMES,
                   "mlp_steps": MLP_STEPS, "kernel_features": KERNEL_FEATURES,
                   "ridge_cues": N_RIDGE_CUES},
        "methods": methods,
        "v1_renderer_old": _summ(v1_old),
        "intact_mse": _summ(intact),
    }


def write_summary_csv(path: Path, agg: dict) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "cue", "top1_mean", "top1_std", "mse_direct_mean",
                    "mse_direct_std", "mse_retrieved_mean", "mse_retrieved_std"])
        for m in METHODS:
            for cue in CUE_NAMES:
                a = agg["methods"][m][cue]
                w.writerow([m, cue, f"{a['top1']['mean']:.6f}", f"{a['top1']['std']:.6f}",
                            f"{a['mse_direct']['mean']:.6f}", f"{a['mse_direct']['std']:.6f}",
                            f"{a['mse_retrieved']['mean']:.6f}",
                            f"{a['mse_retrieved']['std']:.6f}"])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="ATELIER step 3 - the Associative Hand (v1)")
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results/assoc")
    ap.add_argument("--no-fig", action="store_true")
    args = ap.parse_args(argv)

    root = Path(__file__).resolve().parents[2]
    out_dir = root / args.results
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.device == "cpu":
        device = torch.device("cpu")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"[assoc] device={device} seeds={args.seeds}", flush=True)

    data = load_data(root / args.data, device)
    t0 = time.time()
    records = []
    for i, seed in enumerate(args.seeds, 1):
        print(f"[assoc] seed {seed} ({i}/{len(args.seeds)})", flush=True)
        records.append(run_seed(seed, data, device))
    total = time.time() - t0

    agg = aggregate(records)
    report = {
        "project": "ATELIER", "stage": "step 3 - the Associative Hand (v1)",
        "device": str(device), "total_seconds": total,
        **agg, "per_seed": records,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=float) + "\n")
    write_summary_csv(out_dir / "summary.csv", agg)
    if not args.no_fig:
        try:
            fig_assoc(out_dir, report)
            docs_assets = root / "docs" / "assets"
            if docs_assets.is_dir():
                shutil.copy2(out_dir / "fig_assoc.png", docs_assets / "fig_assoc.png")
        except Exception as exc:  # pragma: no cover
            print(f"[assoc] figure failed: {exc!r}", flush=True)

    print(f"\n================ ATELIER Step 3 — the Associative Hand "
          f"(mean ± std over {len(records)} seeds) ================")
    print(f"v1 Renderer closed-book old rooms: {agg['v1_renderer_old']['mean']:.4f} ± "
          f"{agg['v1_renderer_old']['std']:.4f}   intact probe MSE: "
          f"{agg['intact_mse']['mean']:.4f} ± {agg['intact_mse']['std']:.4f}\n")
    for cue in CUE_NAMES:
        print(f"cue = {cue}")
        print(f"  {'method':<34}{'top-1':>14}{'direct MSE':>20}{'retrieved MSE':>20}")
        for m in METHODS:
            a = agg["methods"][m][cue]
            print(f"  {m:<34}{a['top1']['mean']*100:>12.1f}%  "
                  f"{a['mse_direct']['mean']:>10.4f} ± {a['mse_direct']['std']:<5.4f}"
                  f"{a['mse_retrieved']['mean']:>10.4f} ± {a['mse_retrieved']['std']:<5.4f}")
    print(f"\ntotal {total:.1f}s   results: {out_dir}")


if __name__ == "__main__":
    main()
