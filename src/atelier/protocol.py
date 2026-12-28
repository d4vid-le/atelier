"""Step 2b - protocol check: open-book vs closed-book, full plate vs partial cue.

Closed-book = the Hand alone (no archive lookup).
Open-book   = consult the Archive through the frozen Eye's latent space:
              retrieve the nearest archived plate (content-address by latent).

The recall probes are 600 archived plates (100 per room) - plates the learner
has actually seen. Two views:

  1. Full plate  -> open-book should be exact; closed-book is whatever the Hand
                    draws after the stream (naive) and after 6 Salon passes.
  2. Partial cue -> the plate with a centre hole (8x8, 16x16) or the lower half
                    missing. Open-book tries to retrieve the full archived plate
                    from the cue; closed-book tries to complete it with the Hand.

Seeds: 5 (0-4).
Outputs: results/protocol/{report.json, summary.csv, fig_protocol.png}
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from . import config as C
from .data import load_data
from .engine import clone_hand, evaluate_periods, train_academy, train_schema
from .figures import fig_protocol
from .models import Academy
from .salon import plates_to_tensor
from .validate import (
    ALLP,
    OLD,
    _s_academy,
    _s_random_sel,
    _s_recovery,
    _s_stream,
    _seed_all,
    _summ,
    build_archive_u8,
)

DEFAULT_SEEDS = [0, 1, 2, 3, 4]
PROBES_PER_PERIOD = 100
CUE_NAMES = ["hole8", "hole16", "half"]
MSE_CONDITIONS = [
    "closed_naive", "closed_recovered",
    "closed_cue_half_naive", "closed_cue_half_recovered",
]
RECALL_CONDITIONS = ["open_exact", "cue_hole8", "cue_hole16", "cue_half"]
MSE_META = {
    "closed_naive": ("Closed-book · naive", "Hand renders an archived probe after the five rooms"),
    "closed_recovered": ("Closed-book · after Salon", "same Hand after 6 random Salon passes"),
    "closed_cue_half_naive": ("Closed-book cue · naive", "Hand completes a half-missing archived probe (naive final)"),
    "closed_cue_half_recovered": ("Closed-book cue · after Salon", "Hand completes a half-missing probe after recovery"),
    "open_exact": ("Open-book · exact plate", "retrieve the archived probe from its own latent (top-1)"),
    "cue_hole8": ("Open-book cue · hole 8×8", "retrieve the full plate from a centre 8×8 hole"),
    "cue_hole16": ("Open-book cue · hole 16×16", "retrieve the full plate from a centre 16×16 hole"),
    "cue_half": ("Open-book cue · lower half missing", "retrieve the full plate from its top half only"),
}


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def encode_plates(eye, plates: torch.Tensor, device, batch_size: int = 2048) -> torch.Tensor:
    eye.eval()
    out = []
    with torch.no_grad():
        for i in range(0, plates.shape[0], batch_size):
            out.append(eye(plates[i:i + batch_size].to(device)).cpu())
    return torch.cat(out)


def nearest_idx(z_query: torch.Tensor, z_ref: torch.Tensor, block: int = 500) -> torch.Tensor:
    """Nearest reference latent for every query (squared L2)."""
    a = z_ref.float()
    a_norm = (a * a).sum(1)
    out = []
    for i in range(0, z_query.shape[0], block):
        q = z_query[i:i + block].float()
        d = (q * q).sum(1, keepdim=True) + a_norm.unsqueeze(0) - 2.0 * (q @ a.T)
        out.append(d.argmin(dim=1))
    return torch.cat(out)


def make_cue(probes: torch.Tensor, name: str) -> torch.Tensor:
    c = probes.clone()
    if name == "hole8":
        c[:, :, 10:18, 10:18] = 0.0
    elif name == "hole16":
        c[:, :, 6:22, 6:22] = 0.0
    elif name == "half":
        c[:, :, 14:, :] = 0.0
    else:  # pragma: no cover
        raise ValueError(name)
    return c


def probe_indices() -> np.ndarray:
    """600 archived plates, 100 per room - the same probes for every seed."""
    out = []
    for p in ALLP:
        rng = np.random.default_rng(1234 + p)
        block = np.arange(p * C.STREAM_N, (p + 1) * C.STREAM_N)
        out.append(np.sort(rng.choice(block, size=PROBES_PER_PERIOD, replace=False)))
    return np.concatenate(out)


# --------------------------------------------------------------------------- #
# one seed
# --------------------------------------------------------------------------- #
def run_seed(seed: int, data: dict, device, log=print) -> dict:
    t_seed = time.time()
    _seed_all(seed)
    test_plates = data["test_plates"]
    stream_plates = data["stream_plates"]

    academy = Academy().to(device)
    train_academy(
        academy, data["academy_plates"], epochs=C.ACADEMY_EPOCHS,
        batch_size=C.ACADEMY_BATCH, lr=C.ACADEMY_LR,
        seed=_s_academy(seed), device=device,
    )
    eye = academy.eye.eval()
    eye.requires_grad_(False)
    base_hand = academy.hand.eval()

    # ---- naive stream + recovery state ------------------------------------
    hand_naive = clone_hand(base_hand).to(device)
    for p in C.STREAM_PERIODS:
        train_schema(
            eye, hand_naive, stream_plates[p], epochs=C.STREAM_EPOCHS,
            batch_size=C.STREAM_BATCH, lr=C.STREAM_LR,
            seed=_s_stream(seed, p), device=device,
        )
    naive_state = {k: v.detach().clone() for k, v in hand_naive.state_dict().items()}

    arch_u8 = build_archive_u8(stream_plates)
    arch = torch.from_numpy(arch_u8.astype(np.float32) / 255.0).view(-1, 1, 28, 28)

    hand_rec = clone_hand(base_hand).to(device)
    hand_rec.load_state_dict({k: v.to(device) for k, v in naive_state.items()})
    hand_rec.eval()
    for k in range(C.RECOVERY_PASSES):
        rng = np.random.default_rng(_s_random_sel(seed, 50 + k))
        kk = C.RECOVERY_PER_PERIOD * C.NUM_PERIODS
        idx = np.sort(rng.choice(arch_u8.shape[0], size=kk, replace=False))
        imgs = plates_to_tensor(arch_u8, idx, device)
        train_schema(
            eye, hand_rec, imgs, epochs=1, batch_size=C.SALON_BATCH, lr=C.SALON_LR,
            seed=_s_recovery(seed, k), device=device,
        )

    # ---- probes (archived plates) -----------------------------------------
    pidx = probe_indices()
    probe_period = pidx // C.STREAM_N
    probes = arch[pidx]                                   # (600,1,28,28) CPU
    z_arch = encode_plates(eye, arch, device)             # (30000,96)
    z_probe = encode_plates(eye, probes, device)          # (600,96)

    @torch.no_grad()
    def mse_errors(xhat: torch.Tensor) -> dict:
        per = {}
        err = (xhat.cpu() - probes).flatten(1).pow(2).mean(1).numpy()
        for p in ALLP:
            per[p] = float(err[probe_period == p].mean())
        return {"old_mean": float(np.mean([per[p] for p in OLD])),
                "all_mean": float(np.mean([per[p] for p in ALLP])),
                "per_period": {str(p): per[p] for p in ALLP}}

    mse_rec: dict[str, dict] = {}
    for name, h in (("closed_naive", hand_naive), ("closed_recovered", hand_rec)):
        xhat = h(eye(probes.to(device)))
        mse_rec[name] = mse_errors(xhat)

    # closed-book completion from the half-plate cue
    half_cue = make_cue(probes, "half")
    for name, h in (("closed_cue_half_naive", hand_naive),
                    ("closed_cue_half_recovered", hand_rec)):
        with torch.no_grad():
            xhat = h(eye(half_cue.to(device)))
        mse_rec[name] = mse_errors(xhat)

    # ---- open-book retrieval ----------------------------------------------
    recall: dict[str, dict] = {}

    def record_recall(name: str, zq: torch.Tensor):
        idx = nearest_idx(zq, z_arch)
        hit = (idx.numpy() == pidx)
        retr = arch[idx]
        mse = float((retr - probes).flatten(1).pow(2).mean(1).mean().item())
        recall[name] = {
            "top1": float(hit.mean()),
            "mse": mse,
            "per_period_acc": {str(p): float(hit[probe_period == p].mean()) for p in ALLP},
        }

    record_recall("open_exact", z_probe)
    for cue in CUE_NAMES:
        cue_img = make_cue(probes, cue)
        z_cue = encode_plates(eye, cue_img, device)
        record_recall(f"cue_{cue}", z_cue)

    rec = {
        "seed": seed,
        "mse": mse_rec,
        "recall": recall,
        "seconds": time.time() - t_seed,
    }
    log(f"  [seed {seed}] closed probe old={mse_rec['closed_naive']['old_mean']:.4f} -> "
        f"{mse_rec['closed_recovered']['old_mean']:.4f} | "
        f"open exact acc={recall['open_exact']['top1']*100:.0f}% mse={recall['open_exact']['mse']:.4f} | "
        f"cue acc hole8={recall['cue_hole8']['top1']*100:.0f}% "
        f"hole16={recall['cue_hole16']['top1']*100:.0f}% half={recall['cue_half']['top1']*100:.0f}% "
        f"({rec['seconds']:.1f}s)")
    return rec


def aggregate(records: list[dict]) -> dict:
    mse_agg = {}
    for name in MSE_CONDITIONS:
        olds = [r["mse"][name]["old_mean"] for r in records]
        alls = [r["mse"][name]["all_mean"] for r in records]
        per = {str(p): _summ([r["mse"][name]["per_period"][str(p)] for r in records]) for p in ALLP}
        mse_agg[name] = {"old": _summ(olds), "all": _summ(alls), "per_period": per}
    recall_agg = {}
    for name in RECALL_CONDITIONS:
        top1 = [r["recall"][name]["top1"] for r in records]
        mse = [r["recall"][name]["mse"] for r in records]
        per = {str(p): _summ([r["recall"][name]["per_period_acc"][str(p)] for r in records])
               for p in ALLP}
        recall_agg[name] = {"top1": _summ(top1), "mse": _summ(mse), "per_period_acc": per}
    return {"mse": mse_agg, "recall": recall_agg,
            "config": {"seeds": [r["seed"] for r in records],
                       "probes_per_period": PROBES_PER_PERIOD, "old_rooms": OLD}}


def write_summary_csv(path: Path, agg: dict) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "label", "metric", "mean", "std", "note"])
        for name in MSE_CONDITIONS:
            label, note = MSE_META[name]
            a = agg["mse"][name]
            w.writerow([name, label, "rendering_mse_probes_old_rooms", f"{a['old']['mean']:.6f}",
                        f"{a['old']['std']:.6f}", note])
        for name in RECALL_CONDITIONS:
            label, note = MSE_META[name]
            a = agg["recall"][name]
            w.writerow([name, label, "top1_recall_accuracy", f"{a['top1']['mean']:.6f}",
                        f"{a['top1']['std']:.6f}", note])
            w.writerow([name, label, "retrieved_plate_mse", f"{a['mse']['mean']:.6f}",
                        f"{a['mse']['std']:.6f}", note])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="ATELIER step-2a protocol check")
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results/protocol")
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
    print(f"[protocol] device={device} seeds={args.seeds}", flush=True)

    data = load_data(root / args.data, device)
    t0 = time.time()
    records = []
    for i, seed in enumerate(args.seeds, 1):
        print(f"[protocol] seed {seed} ({i}/{len(args.seeds)})", flush=True)
        records.append(run_seed(seed, data, device))
    total = time.time() - t0

    agg_result = aggregate(records)
    report = {
        "project": "ATELIER",
        "stage": "step 2b - protocol check (open-book vs closed-book, archived probes + cues)",
        "device": str(device), "total_seconds": total,
        "config": agg_result["config"],
        "mse": agg_result["mse"], "recall": agg_result["recall"],
        "per_seed": records,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=float) + "\n")
    write_summary_csv(out_dir / "summary.csv", agg_result)
    if not args.no_fig:
        try:
            fig_protocol(out_dir, agg_result)
            docs_assets = root / "docs" / "assets"
            if docs_assets.is_dir():
                shutil.copy2(out_dir / "fig_protocol.png", docs_assets / "fig_protocol.png")
        except Exception as exc:  # pragma: no cover
            print(f"[protocol] figure failed: {exc!r}", flush=True)

    print(f"\n================ ATELIER protocol — archived probes, 600 (100/room), "
          f"mean ± std over {len(records)} seeds ================")
    print(f"{'condition':<34}{'old rooms 0-4 MSE':>22}{'all rooms 0-5 MSE':>22}")
    for name in MSE_CONDITIONS:
        a = agg_result["mse"][name]
        print(f"{name:<34}{a['old']['mean']:>10.4f} ± {a['old']['std']:<7.4f}"
              f"{a['all']['mean']:>10.4f} ± {a['all']['std']:<7.4f}")
    print(f"\n{'open-book recall':<34}{'top-1 accuracy':>18}{'retrieved MSE':>18}")
    for name in RECALL_CONDITIONS:
        a = agg_result["recall"][name]
        print(f"{name:<34}{a['top1']['mean']*100:>16.1f}% {a['mse']['mean']:>18.4f}")
    print(f"\ntotal {total:.1f}s   results: {out_dir}")


if __name__ == "__main__":
    main()
