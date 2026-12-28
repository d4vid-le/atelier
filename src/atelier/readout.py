"""Step 4 - retrieval-aware readout and held-out completion (v1.1).

Step 3 left one wall: exact recall from a missing half was 23%. Step 4 asks
whether that is a memory limit or a readout limit - and whether the completion
Hand generalises to plates that are NOT in the archive.

A. Archived probes (600 plates, in the archive): exact recall from cues
   - v1: MLP completion -> nearest latent (Step 3)
   - MLP top-32 -> reranked by the Renderer's visible-pixel error
   - MLP top-32 -> reranked by masked archived pixels
   - masked pixel NN over the archive (no learned memory at all)
   - Hopfield softmax cleanup (3 steps, fixed temperature)
B. Held-out plates (not in the archive): the real generalisation test
   - v0: render the cue latent directly
   - v1: render the MLP-completed latent
   - intact plate (no cue)
   - open-book nearest archived plate (look-up cannot return unseen plates)

Usage:
    python -m atelier.readout                # 5 seeds, ~2-3 min on MPS
Outputs: results/readout/{report.json, summary.csv, fig_readout.png}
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

from . import config as C
from .assoc import MLP_BATCH, MLP_STEPS, train_completion
from .data import load_data
from .engine import clone_hand, evaluate_periods, train_academy
from .figures import fig_readout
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
RECALL_METHODS = ["mlp_nn", "rerank_render_32", "rerank_pixel_32", "masked_pixel_nn"]
RERANK_K = 32
HOPFIELD_STEPS = 3


# --------------------------------------------------------------------------- #
# occlusion geometry
# --------------------------------------------------------------------------- #
def occlusion_mask(x: torch.Tensor, cue_name: str) -> torch.Tensor:
    """1 = visible, 0 = missing. x is used only for shape/device."""
    m = torch.ones_like(x)
    if cue_name == "hole8":
        m[:, :, 10:18, 10:18] = 0.0
    elif cue_name == "hole16":
        m[:, :, 6:22, 6:22] = 0.0
    elif cue_name == "half":
        m[:, :, 14:, :] = 0.0
    else:  # pragma: no cover
        raise ValueError(cue_name)
    return m


def topk_latent(z_query: np.ndarray, Z: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k nearest full latents for each query (squared L2)."""
    q = torch.from_numpy(z_query).float()
    z = torch.from_numpy(Z).float()
    d = (q * q).sum(1, keepdim=True) + (z * z).sum(1).unsqueeze(0) - 2.0 * (q @ z.T)
    return torch.topk(-d, k, dim=1).indices.numpy()


def masked_pixel_nn(cues: torch.Tensor, arch: torch.Tensor, mask: torch.Tensor,
                    device) -> np.ndarray:
    """Nearest archived plate by MSE on the visible pixels only."""
    vis = (mask[0, 0].reshape(-1) > 0).cpu()
    q = cues[:, 0].reshape(cues.shape[0], -1)[:, vis].to(device).float()
    a = arch[:, 0].reshape(arch.shape[0], -1)[:, vis].to(device).float()
    qn = (q * q).sum(1, keepdim=True)
    an = (a * a).sum(1).unsqueeze(0)
    idx = []
    for i in range(0, q.shape[0], 256):
        qb = q[i:i + 256]
        d = qn[i:i + 256] + an - 2.0 * (qb @ a.T)
        idx.append(d.argmin(1).cpu())
    return torch.cat(idx).numpy()


def rerank(cands: np.ndarray, bank_flat: np.ndarray, cues_np: np.ndarray,
           mask_flat: np.ndarray) -> np.ndarray:
    """Pick, for each probe, the candidate with lowest visible-pixel squared error."""
    n, k = cands.shape
    out = np.empty(n, dtype=np.int64)
    m = mask_flat[None, :]                             # (1, 784)
    for i in range(n):
        cb = bank_flat[cands[i]]                       # (k, 784)
        err = (((cb - cues_np[i][None, :]) ** 2) * m).sum(1)
        out[i] = cands[i, int(np.argmin(err))]
    return out


def hopfield_cleanup(z_hat: np.ndarray, Z: np.ndarray, *, steps: int = HOPFIELD_STEPS) -> np.ndarray:
    """Distance-based softmax (Hopfield-style) cleanup, beta = 1 / median NN distance.

    Negative result: with a fixed temperature rule it reproduces the hard nearest
    neighbour (no gain), so exact recall stays a readout problem, not an
    iteration problem.
    """
    q = torch.from_numpy(z_hat).float()
    z = torch.from_numpy(Z).float()
    zn = (z * z).sum(1)
    d = (q * q).sum(1, keepdim=True) + zn.unsqueeze(0) - 2.0 * (q @ z.T)
    nn_d = torch.topk(-d, 2, dim=1).values[:, 0].clamp_min(1e-6)
    beta = 1.0 / float(nn_d.median().item())
    state = q.clone()
    for _ in range(steps):
        dcur = (state * state).sum(1, keepdim=True) + zn.unsqueeze(0) - 2.0 * (state @ z.T)
        w = torch.softmax(-beta * dcur, dim=1)
        state = w @ z
    d2 = (state * state).sum(1, keepdim=True) + zn.unsqueeze(0) - 2.0 * (state @ z.T)
    return d2.argmin(1).numpy()


# --------------------------------------------------------------------------- #
# one seed
# --------------------------------------------------------------------------- #
def run_seed(seed: int, data: dict, device, log=print) -> dict:
    t_seed = time.time()
    _seed_all(seed)
    test_plates = data["test_plates"]
    stream_plates = data["stream_plates"]

    # ---- Academy + v1 Renderer --------------------------------------------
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

    # ---- archive, latents, probes -----------------------------------------
    arch_u8 = build_archive_u8(stream_plates)
    arch = torch.from_numpy(arch_u8.astype(np.float32) / 255.0).view(-1, 1, 28, 28)
    Z = encode_plates(eye, arch, device).numpy().astype(np.float32)
    mu = Z.mean(0, keepdims=True).astype(np.float32)
    sd = (Z.std(0, keepdims=True) + 1e-6).astype(np.float32)
    pidx = probe_indices()
    probes = arch[pidx]

    # completion Hand (same recipe as Step 3)
    t0 = time.time()
    mlp = train_completion(eye, arch, Z, mu, sd, seed=5000 + seed,
                           steps=MLP_STEPS, batch=MLP_BATCH, device=device)
    t_mlp = time.time() - t0

    # renderings of every archived plate (for Renderer-based verification)
    with torch.no_grad():
        Z_t = torch.from_numpy(Z)
        R_plates = torch.cat([hand(Z_t[i:i + 2048].to(device)).cpu()
                              for i in range(0, Z_t.shape[0], 2048)])
    with torch.no_grad():
        intact_probe = float(((hand(eye(probes.to(device))).cpu() - probes) ** 2)
                             .flatten(1).mean(1).mean().item())

    arch_bank = arch[:, 0].reshape(arch.shape[0], 784).numpy()
    render_bank = R_plates[:, 0].reshape(R_plates.shape[0], 784).numpy()
    probes_np = probes[:, 0].reshape(probes.shape[0], 784).numpy()

    archived: dict[str, dict] = {}
    recall_at: dict[str, dict] = {}
    hopfield: dict[str, float] = {}
    for cue in CUE_NAMES:
        cue_img = make_cue(probes, cue)
        mask = occlusion_mask(cue_img, cue)
        mask_flat = mask[0, 0].reshape(784).numpy()
        zq = encode_plates(eye, cue_img, device).numpy().astype(np.float32)
        zt = (torch.from_numpy(zq) - torch.from_numpy(mu)) / torch.from_numpy(sd)
        with torch.no_grad():
            zh = mlp(zt.to(device)).cpu().numpy() * sd + mu
        zq_flat = cue_img[:, 0].reshape(probes.shape[0], 784).numpy()

        cands128 = topk_latent(zh, Z, k=128)
        recall_at[cue] = {
            str(k): float((cands128[:, :k] == pidx[:, None]).any(1).mean())
            for k in (1, 8, 32, 128)
        }
        cands = cands128[:, :RERANK_K]
        pick_render = rerank(cands, render_bank, zq_flat, mask_flat)
        pick_pixel = rerank(cands, arch_bank, zq_flat, mask_flat)
        pick_masked = masked_pixel_nn(cue_img, arch, mask, device)
        pick_hop = hopfield_cleanup(zh, Z)
        mlp_nn = cands128[:, 0]
        archived[cue] = {
            "mlp_nn": float((mlp_nn == pidx).mean()),
            "rerank_render_32": float((pick_render == pidx).mean()),
            "rerank_pixel_32": float((pick_pixel == pidx).mean()),
            "masked_pixel_nn": float((pick_masked == pidx).mean()),
        }
        hopfield[cue] = float((pick_hop == pidx).mean())

    # ---- held-out plates (never in the archive) ---------------------------
    held: dict[str, dict] = {}
    for cue in CUE_NAMES:
        acc = {k: [] for k in ("raw_old", "mlp_old", "intact_old", "open_near_old",
                               "raw_all", "mlp_all", "intact_all", "open_near_all")}
        for p in ALLP:
            x = test_plates[p]
            mask = occlusion_mask(x, cue)
            cue_img = x * mask
            with torch.no_grad():
                zq = eye(cue_img)
                zt = (zq - torch.from_numpy(mu).to(device)) / torch.from_numpy(sd).to(device)
                zh = mlp(zt) * torch.from_numpy(sd).to(device) + torch.from_numpy(mu).to(device)
                raw = hand(zq)
                comp = hand(zh)
                intact = hand(eye(x))
            near = masked_pixel_nn(cue_img, arch, mask, device)
            near_plates = arch[torch.from_numpy(near)]      # full archived plate
            e_raw = float(((raw - x) ** 2).flatten(1).mean(1).mean().item())
            e_comp = float(((comp - x) ** 2).flatten(1).mean(1).mean().item())
            e_int = float(((intact - x) ** 2).flatten(1).mean(1).mean().item())
            e_near = float(((near_plates.cpu() - x.cpu()) ** 2).flatten(1).mean(1).mean().item())
            for key, val in (("raw", e_raw), ("mlp", e_comp), ("intact", e_int), ("open_near", e_near)):
                acc[f"{key}_all"].append(val)
                if p in OLD:
                    acc[f"{key}_old"].append(val)
        held[cue] = {k: float(np.mean(v)) for k, v in acc.items()}

    rec = {
        "seed": seed,
        "v1_renderer": {"old": _mean_on(v1_eval, OLD), "all": _mean_on(v1_eval, ALLP)},
        "intact_probe_mse": intact_probe,
        "archived": archived,
        "recall_at": recall_at,
        "hopfield": hopfield,
        "held_out": held,
        "seconds": {"renderer": t_renderer, "mlp": t_mlp, "seed_total": time.time() - t_seed},
    }
    log(f"  [seed {seed}] " + " | ".join(
        f"{cue}: mlp {archived[cue]['mlp_nn']*100:.0f}% "
        f"rrR {archived[cue]['rerank_render_32']*100:.0f}% "
        f"rrP {archived[cue]['rerank_pixel_32']*100:.0f}% "
        f"pxNN {archived[cue]['masked_pixel_nn']*100:.0f}% "
        f"hop {hopfield[cue]*100:.0f}%"
        for cue in CUE_NAMES))
    log(f"  [seed {seed}] held-out MSE (old rooms): " + " | ".join(
        f"{cue}: raw {held[cue]['raw_old']:.4f} mlp {held[cue]['mlp_old']:.4f} "
        f"intact {held[cue]['intact_old']:.4f} near {held[cue]['open_near_old']:.4f}"
        for cue in CUE_NAMES))
    return rec


# --------------------------------------------------------------------------- #
# aggregation / output
# --------------------------------------------------------------------------- #
def aggregate(records: list[dict]) -> dict:
    arch = {}
    for cue in CUE_NAMES:
        arch[cue] = {m: _summ([r["archived"][cue][m] for r in records]) for m in RECALL_METHODS}
    rec_at = {cue: {k: _summ([r["recall_at"][cue][k] for r in records])
                    for k in ("1", "8", "32", "128")} for cue in CUE_NAMES}
    hop = {cue: _summ([r["hopfield"][cue] for r in records]) for cue in CUE_NAMES}
    held = {}
    for cue in CUE_NAMES:
        held[cue] = {k: _summ([r["held_out"][cue][k] for r in records])
                     for k in records[0]["held_out"][cue]}
    return {
        "config": {"seeds": [r["seed"] for r in records], "cues": CUE_NAMES,
                   "rerank_k": RERANK_K, "hopfield_steps": HOPFIELD_STEPS},
        "archived": arch, "recall_at": rec_at, "hopfield": hop, "held_out": held,
        "v1_renderer_old": _summ([r["v1_renderer"]["old"] for r in records]),
        "intact_probe_mse": _summ([r["intact_probe_mse"] for r in records]),
    }


def write_summary_csv(path: Path, agg: dict) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["section", "cue", "method", "mean", "std"])
        for cue in CUE_NAMES:
            for m in RECALL_METHODS:
                s = agg["archived"][cue][m]
                w.writerow(["archived_recall", cue, m, f"{s['mean']:.6f}", f"{s['std']:.6f}"])
            s = agg["hopfield"][cue]
            w.writerow(["archived_recall", cue, "hopfield_cleanup", f"{s['mean']:.6f}", f"{s['std']:.6f}"])
            for k, s in agg["recall_at"][cue].items():
                w.writerow(["mlp_recall_at", cue, k, f"{s['mean']:.6f}", f"{s['std']:.6f}"])
            for metric, s in agg["held_out"][cue].items():
                w.writerow(["held_out_mse", cue, metric, f"{s['mean']:.6f}", f"{s['std']:.6f}"])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="ATELIER step 4 - readout & held-out completion")
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results/readout")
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
    print(f"[readout] device={device} seeds={args.seeds}", flush=True)

    data = load_data(root / args.data, device)
    t0 = time.time()
    records = []
    for i, seed in enumerate(args.seeds, 1):
        print(f"[readout] seed {seed} ({i}/{len(args.seeds)})", flush=True)
        records.append(run_seed(seed, data, device))
    total = time.time() - t0

    agg = aggregate(records)
    report = {
        "project": "ATELIER", "stage": "step 4 - retrieval-aware readout & held-out completion",
        "device": str(device), "total_seconds": total, **agg, "per_seed": records,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=float) + "\n")
    write_summary_csv(out_dir / "summary.csv", agg)
    if not args.no_fig:
        try:
            fig_readout(out_dir, report)
            docs_assets = root / "docs" / "assets"
            if docs_assets.is_dir():
                shutil.copy2(out_dir / "fig_readout.png", docs_assets / "fig_readout.png")
        except Exception as exc:  # pragma: no cover
            print(f"[readout] figure failed: {exc!r}", flush=True)

    print(f"\n================ ATELIER Step 4 — readout & held-out completion "
          f"(mean ± std over {len(records)} seeds) ================")
    print(f"v1 Renderer old rooms: {agg['v1_renderer_old']['mean']:.4f} ± "
          f"{agg['v1_renderer_old']['std']:.4f}  | intact probe MSE: "
          f"{agg['intact_probe_mse']['mean']:.4f}\n")
    print("A. Archived probes — exact recall from the cue (top-1)")
    for cue in CUE_NAMES:
        line = "  ".join(f"{m}: {agg['archived'][cue][m]['mean']*100:5.1f}%"
                         for m in RECALL_METHODS)
        print(f"  {cue:<7} {line}  hopfield: {agg['hopfield'][cue]['mean']*100:.1f}%")
        print(f"          MLP recall@k: " + "  ".join(
            f"@{k}={agg['recall_at'][cue][k]['mean']*100:.1f}%" for k in ("1", "8", "32", "128")))
    print("\nB. Held-out plates (never in the archive) — completion MSE, old rooms 0–4")
    print(f"  {'cue':<7}{'raw (v0)':>18}{'MLP (v1)':>18}{'intact':>18}{'open nearest':>18}")
    for cue in CUE_NAMES:
        h = agg["held_out"][cue]
        print(f"  {cue:<7}{h['raw_old']['mean']:>10.4f} ± {h['raw_old']['std']:<5.4f}"
              f"{h['mlp_old']['mean']:>10.4f} ± {h['mlp_old']['std']:<5.4f}"
              f"{h['intact_old']['mean']:>10.4f} ± {h['intact_old']['std']:<5.4f}"
              f"{h['open_near_old']['mean']:>10.4f} ± {h['open_near_old']['std']:<5.4f}")
    print(f"\ntotal {total:.1f}s   results: {out_dir}")


if __name__ == "__main__":
    main()
