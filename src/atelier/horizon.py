"""Step 2c - horizon scaling: the Long Exhibition.

Instead of six conventions, the same 5,000 garments return in FIFTEEN visual
conventions (Academy + 14 rooms): tilts of ±18° and ±36°, four zoom levels,
two mosaics, a negative, a gamma wash, a faded low-contrast print, and a shift.
The stream runs through all 14 rooms without reset. Three questions:

  1. Does closed-book retention hold as the horizon grows?   naive vs reservoir
  2. Does the joint-training oracle set a stable ceiling?    oracle (dashed)
  3. Does one night of Salon still recover a forgotten Hand
     after 4, 8 or 14 rooms, with a fixed budget per room?   recovery curves

Usage:
    python -m atelier.horizon                 # 3 seeds (0,1,2), all arms (~3 min)
    python -m atelier.horizon --seeds 0
Outputs: results/horizon/{report.json, summary.csv, fig_horizon.png}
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
import torch.nn.functional as F

from . import config as C
from .data import _rotate, load_data
from .engine import clone_hand, evaluate_periods, train_academy, train_schema
from .figures import fig_horizon
from .models import Academy
from .validate import (
    RESERVOIR_CAPACITY,
    _mean_on,
    _s_academy,
    _s_random_sel,
    _s_recovery,
    _s_stream,
    _seed_all,
    _summ,
    _train_reservoir_mixed,
)

SEEDS = [0, 1, 2]
ORACLE_EPOCHS = 8
RECOVERY_HORIZONS = [4, 8, 14]
LONG_PERIODS = [
    {"id": 0, "name": "The Academy", "note": "upright, clean"},
    {"id": 1, "name": "Tilt +18", "note": "rotated +18°"},
    {"id": 2, "name": "Tilt −18", "note": "rotated −18°"},
    {"id": 3, "name": "Tilt +36", "note": "rotated +36°"},
    {"id": 4, "name": "Tilt −36", "note": "rotated −36°"},
    {"id": 5, "name": "Zoom 1.25×", "note": "centre enlarged 1.25×"},
    {"id": 6, "name": "Zoom 1.5×", "note": "centre enlarged 1.5×"},
    {"id": 7, "name": "Zoom 1.75×", "note": "centre enlarged 1.75×"},
    {"id": 8, "name": "Zoom out", "note": "shrunk to 0.72×"},
    {"id": 9, "name": "Mosaic 7×7", "note": "coarsened to 7×7 tiles"},
    {"id": 10, "name": "Mosaic 4×4", "note": "coarsened to 4×4 tiles"},
    {"id": 11, "name": "The Negative", "note": "tones inverted"},
    {"id": 12, "name": "The Wash", "note": "gamma 0.5, lifted midtones"},
    {"id": 13, "name": "The Faded Print", "note": "0.6× contrast + 0.2"},
    {"id": 14, "name": "The Shift", "note": "shifted 3 px right, 2 px down"},
]
N_LONG = len(LONG_PERIODS)
LONG_STREAM = list(range(1, N_LONG))
ALL_LONG = list(range(N_LONG))
ARMS = ["naive", f"reservoir_{RESERVOIR_CAPACITY}", "joint_oracle"]


# --------------------------------------------------------------------------- #
# the fifteen conventions
# --------------------------------------------------------------------------- #
def _zoom(x: torch.Tensor, k: float) -> torch.Tensor:
    b = x.shape[0]
    theta = torch.tensor([[k, 0.0, 0.0], [0.0, k, 0.0]], dtype=x.dtype, device=x.device)
    theta = theta.unsqueeze(0).expand(b, 2, 3)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def _shift(x: torch.Tensor, dx: float, dy: float) -> torch.Tensor:
    b = x.shape[0]
    theta = torch.tensor([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=x.dtype, device=x.device)
    theta = theta.unsqueeze(0).expand(b, 2, 3)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def apply_long_period(x: torch.Tensor, p: int) -> torch.Tensor:
    if p == 0:
        return x
    if p == 1:
        return _rotate(x, 18.0)
    if p == 2:
        return _rotate(x, -18.0)
    if p == 3:
        return _rotate(x, 36.0)
    if p == 4:
        return _rotate(x, -36.0)
    if p == 5:
        return _zoom(x, 0.80)
    if p == 6:
        return _zoom(x, 2.0 / 3.0)
    if p == 7:
        return _zoom(x, 4.0 / 7.0)
    if p == 8:
        return _zoom(x, 1.0 / 0.72)
    if p == 9:
        small = F.interpolate(x, size=(7, 7), mode="area")
        return F.interpolate(small, size=(28, 28), mode="nearest")
    if p == 10:
        small = F.interpolate(x, size=(4, 4), mode="area")
        return F.interpolate(small, size=(28, 28), mode="nearest")
    if p == 11:
        return 1.0 - x
    if p == 12:
        return x.clamp(0.0, 1.0).pow(0.5)
    if p == 13:
        return (0.6 * x + 0.2).clamp(0.0, 1.0)
    if p == 14:
        return _shift(x, 0.214, 0.143)
    raise ValueError(f"unknown long period {p}")


def build_long_data(data: dict, device) -> dict:
    """The same recurring garments and held-out plates in all fifteen conventions."""
    base_train = data["x_train"][data["stream_idx"]]
    base_test = data["x_test"]
    stream = {p: apply_long_period(base_train, p) for p in ALL_LONG}
    tests = {p: apply_long_period(base_test, p).to(device) for p in ALL_LONG}
    return {"stream": stream, "tests": tests}


def _eval_prefix(eye, hand, tests, upto: int) -> dict[int, float]:
    return evaluate_periods(eye, hand, {q: tests[q] for q in range(upto + 1)})


# --------------------------------------------------------------------------- #
# one seed
# --------------------------------------------------------------------------- #
def run_seed(seed: int, long_data: dict, device, log=print) -> dict:
    t_seed = time.time()
    _seed_all(seed)
    stream = long_data["stream"]
    tests = long_data["tests"]
    rec: dict = {"seed": seed, "histories": {}, "oracle": None, "recovery": {},
                 "seconds": {}}

    # ---- Academy (period 0) is the standard Academy training --------------
    t0 = time.time()
    academy = Academy().to(device)
    train_academy(
        academy, long_data["academy_plates"], epochs=C.ACADEMY_EPOCHS,
        batch_size=C.ACADEMY_BATCH, lr=C.ACADEMY_LR,
        seed=_s_academy(seed), device=device,
    )
    eye = academy.eye.eval()
    eye.requires_grad_(False)
    base_hand = academy.hand.eval()
    init_eval = _eval_prefix(eye, base_hand, tests, 0)
    rec["seconds"]["academy"] = time.time() - t0
    log(f"  [seed {seed}] academy {rec['seconds']['academy']:.1f}s  P0={init_eval[0]:.4f}")

    # ---- naive stream over 14 rooms (checkpoints at recovery horizons) ----
    t0 = time.time()
    hand = clone_hand(base_hand).to(device)
    hist: list[dict[int, float]] = [init_eval]   # hist[p] = eval after room p
    checkpoints: dict[int, dict] = {}
    for p in LONG_STREAM:
        train_schema(
            eye, hand, stream[p], epochs=C.STREAM_EPOCHS,
            batch_size=C.STREAM_BATCH, lr=C.STREAM_LR,
            seed=_s_stream(seed, p), device=device,
        )
        hist.append(_eval_prefix(eye, hand, tests, p))
        if p in RECOVERY_HORIZONS:
            checkpoints[p] = {k: v.detach().clone() for k, v in hand.state_dict().items()}
    rec["histories"]["naive"] = [
        {"p": p, "old": _mean_on(hist[p], range(0, p)),
         "own": hist[p][p], "all": _mean_on(hist[p], range(0, p + 1))}
        for p in LONG_STREAM
    ]
    rec["naive_final"] = {str(q): float(hist[-1][q]) for q in ALL_LONG}
    when_learned = {0: init_eval[0], **{p: hist[p][p] for p in LONG_STREAM}}
    rec["when_learned"] = {str(q): float(when_learned[q]) for q in ALL_LONG}
    rec["seconds"]["naive"] = time.time() - t0
    log(f"  [seed {seed}] naive(14 rooms) {rec['seconds']['naive']:.1f}s  "
        f"final old={_mean_on(hist[-1], range(0, N_LONG - 1)):.4f}")

    # ---- reservoir replay over 14 rooms ----------------------------------
    t0 = time.time()
    rng = np.random.default_rng(9100 + seed)
    hand_r = clone_hand(base_hand).to(device)
    seen = stream[0].clone()
    sel = np.sort(rng.choice(seen.shape[0], size=RESERVOIR_CAPACITY, replace=False))
    buffer = seen[torch.from_numpy(sel)].clone()
    r_hist: list[dict[int, float]] = [init_eval]
    for p in LONG_STREAM:
        seen = torch.cat([seen, stream[p]], dim=0)
        sel = np.sort(rng.choice(seen.shape[0], size=RESERVOIR_CAPACITY, replace=False))
        buffer = seen[torch.from_numpy(sel)].clone()
        _train_reservoir_mixed(
            eye, hand_r, stream[p], buffer, epochs=C.STREAM_EPOCHS,
            batch_size=C.STREAM_BATCH, lr=C.STREAM_LR,
            seed=_s_stream(seed, p), device=device,
        )
        r_hist.append(_eval_prefix(eye, hand_r, tests, p))
    rec["histories"][f"reservoir_{RESERVOIR_CAPACITY}"] = [
        {"p": p, "old": _mean_on(r_hist[p], range(0, p)),
         "own": r_hist[p][p], "all": _mean_on(r_hist[p], range(0, p + 1))}
        for p in LONG_STREAM
    ]
    rec["reservoir_final"] = {str(q): float(r_hist[-1][q]) for q in ALL_LONG}
    rec["seconds"]["reservoir"] = time.time() - t0
    log(f"  [seed {seed}] reservoir(14 rooms) {rec['seconds']['reservoir']:.1f}s  "
        f"final old={_mean_on(r_hist[-1], range(0, N_LONG - 1)):.4f}")

    # ---- joint oracle over all 15 conventions ----------------------------
    t0 = time.time()
    hand_o = clone_hand(base_hand).to(device)
    all_plates = torch.cat([stream[p] for p in ALL_LONG], dim=0)
    train_schema(
        eye, hand_o, all_plates, epochs=ORACLE_EPOCHS,
        batch_size=C.STREAM_BATCH, lr=C.STREAM_LR,
        seed=5000 + seed, device=device,
    )
    o_eval = evaluate_periods(eye, hand_o, tests)
    rec["oracle"] = {str(q): float(o_eval[q]) for q in ALL_LONG}
    rec["oracle_old_curve"] = [_mean_on(o_eval, range(0, p)) for p in LONG_STREAM]
    rec["seconds"]["oracle"] = time.time() - t0
    log(f"  [seed {seed}] oracle(15 periods) {rec['seconds']['oracle']:.1f}s  "
        f"mean all={_mean_on(o_eval, ALL_LONG):.4f}")

    # ---- recovery at horizons 4, 8, 14 -----------------------------------
    t0 = time.time()
    for H in RECOVERY_HORIZONS:
        hand_h = clone_hand(base_hand).to(device)
        hand_h.load_state_dict({k: v.to(device) for k, v in checkpoints[H].items()})
        hand_h.eval()
        n_periods = H + 1
        old = list(range(0, H))
        curve = [_mean_on(_eval_prefix(eye, hand_h, tests, H), old)]
        n_pool = n_periods * C.STREAM_N
        pool = torch.cat([stream[q] for q in range(n_periods)], dim=0)
        for k in range(C.RECOVERY_PASSES):
            rng_k = np.random.default_rng(_s_random_sel(seed, 200 + H * 10 + k))
            kk = C.RECOVERY_PER_PERIOD * n_periods
            idx = np.sort(rng_k.choice(n_pool, size=min(kk, n_pool), replace=False))
            imgs = pool[torch.from_numpy(idx)].clone()
            train_schema(
                eye, hand_h, imgs, epochs=1, batch_size=C.SALON_BATCH,
                lr=C.SALON_LR, seed=_s_recovery(seed, 100 * H + k), device=device,
            )
            curve.append(_mean_on(_eval_prefix(eye, hand_h, tests, H), old))
        floor_h = _mean_on(when_learned, old)
        gap = curve[0] - floor_h
        gap_closed = [(curve[0] - c) / gap if gap > 0 else float("nan") for c in curve]
        rec["recovery"][str(H)] = {
            "old_mean_curve": curve, "floor": floor_h, "gap": gap,
            "gap_closed": gap_closed,
        }
        log(f"  [seed {seed}] recovery H={H:>2}: old error " +
            " ".join(f"{c:.4f}" for c in curve) +
            f"  gap_closed(=pass6)={gap_closed[-1]*100:.0f}%")
    rec["seconds"]["recovery"] = time.time() - t0
    rec["seconds"]["seed_total"] = time.time() - t_seed
    log(f"  [seed {seed}] total {rec['seconds']['seed_total']:.1f}s")
    return rec


# --------------------------------------------------------------------------- #
# aggregation / output
# --------------------------------------------------------------------------- #
def aggregate(records: list[dict]) -> dict:
    arms_hist = {}
    for arm in ("naive", f"reservoir_{RESERVOIR_CAPACITY}"):
        curves = {}
        for p in LONG_STREAM:
            vals = [r["histories"][arm][p - 1]["old"] for r in records]
            curves[str(p)] = _summ(vals)
        arms_hist[arm] = curves
    oracle_curve = {
        str(p): _summ([r["oracle_old_curve"][p - 1] for r in records])
        for p in LONG_STREAM
    }
    oracle_all = _summ([_mean_on({int(k): v for k, v in r["oracle"].items()}, ALL_LONG)
                        for r in records])
    years = {}
    for H in RECOVERY_HORIZONS:
        npass = C.RECOVERY_PASSES + 1
        old_curve = [_summ([r["recovery"][str(H)]["old_mean_curve"][k] for r in records])
                     for k in range(npass)]
        gap_curve = [_summ([r["recovery"][str(H)]["gap_closed"][k] for r in records])
                     for k in range(npass)]
        years[str(H)] = {"old_mean_curve": old_curve, "gap_closed": gap_curve}

    return {
        "config": {"seeds": [r["seed"] for r in records],
                   "rooms": len(LONG_STREAM), "periods": N_LONG,
                   "recovery_horizons": RECOVERY_HORIZONS,
                   "reservoir": RESERVOIR_CAPACITY,
                   "oracle_epochs": ORACLE_EPOCHS},
        "periods": LONG_PERIODS,
        "histories": arms_hist,
        "oracle_old_curve": oracle_curve,
        "oracle_all_mean": oracle_all,
        "recovery": years,
    }


def write_csv(path: Path, agg: dict) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row_type", "arm_or_H", "rooms_learned_or_pass", "mean", "std", "n"])
        for arm, curves in agg["histories"].items():
            for p, s in curves.items():
                w.writerow(["history", arm, p, f"{s['mean']:.6f}", f"{s['std']:.6f}", s["n"]])
        for p, s in agg["oracle_old_curve"].items():
            w.writerow(["history", "joint_oracle", p, f"{s['mean']:.6f}", f"{s['std']:.6f}", s["n"]])
        for H, d in agg["recovery"].items():
            for k, s in enumerate(d["gap_closed"]):
                w.writerow(["recovery_gap_closed", f"H={H}", k,
                            f"{s['mean']:.6f}", f"{s['std']:.6f}", s["n"]])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="ATELIER step-2b horizon scaling (the Long Exhibition)")
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results/horizon")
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
    print(f"[horizon] device={device} seeds={args.seeds} rooms={len(LONG_STREAM)}", flush=True)

    data = load_data(root / args.data, device)
    long_data = build_long_data(data, device)
    long_data["academy_plates"] = data["academy_plates"]

    t0 = time.time()
    records = []
    for i, seed in enumerate(args.seeds, 1):
        print(f"[horizon] seed {seed} ({i}/{len(args.seeds)})", flush=True)
        records.append(run_seed(seed, long_data, device))
    total = time.time() - t0

    agg = aggregate(records)
    report = {
        "project": "ATELIER", "stage": "step 2c - horizon scaling (Long Exhibition)",
        "device": str(device), "total_seconds": total,
        **agg, "per_seed": records,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=float) + "\n")
    write_csv(out_dir / "summary.csv", agg)
    if not args.no_fig:
        try:
            fig_horizon(out_dir, report)
            docs_assets = root / "docs" / "assets"
            if docs_assets.is_dir():
                shutil.copy2(out_dir / "fig_horizon.png", docs_assets / "fig_horizon.png")
        except Exception as exc:  # pragma: no cover
            print(f"[horizon] figure failed: {exc!r}", flush=True)

    print(f"\n================ ATELIER horizon — the Long Exhibition "
          f"(mean over {len(records)} seeds) ================")
    print(f"{'rooms learned':>14}{'naive old MSE':>16}{'reservoir old MSE':>20}{'oracle old MSE':>17}")
    for p in LONG_STREAM:
        n = agg["histories"]["naive"][str(p)]
        r = agg["histories"][f"reservoir_{RESERVOIR_CAPACITY}"][str(p)]
        o = agg["oracle_old_curve"][str(p)]
        print(f"{p:>14}{n['mean']:>16.4f}{r['mean']:>20.4f}{o['mean']:>17.4f}")
    print("\nrecovery gap closed (fraction), by horizon and Salon pass:")
    for H, d in agg["recovery"].items():
        print(f"  H={H:>2}: " + "  ".join(f"{s['mean']*100:5.1f}%" for s in d["gap_closed"]))
    print(f"\ntotal {total:.1f}s   results: {out_dir}")


if __name__ == "__main__":
    main()
