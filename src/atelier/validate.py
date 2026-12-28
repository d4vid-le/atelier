"""Step-1 validation harness for ATELIER.

Runs seeded replicates of every arm and aggregates closed-book rendering
error (mean +- std across seeds) for:

  naive               one shared Hand through the five rooms, no memory
  ewc                 sequential rooms + exact EWC (per-task Fisher + anchor)
  replay_reservoir    a 2,000-plate reservoir, mixed into every batch (compute-matched)
  replay_full_random  full archive, same re-study budget as Atelier, uniform random plates
  atelier             full archive + Period-Eye Salon after every room
  joint_oracle        one Hand trained jointly on all six conventions (upper bound)
  recovery_period_eye six Salon passes from the naive final state (Period Eye)
  recovery_random     the same, with uniform random plates

Usage:
    python -m atelier.validate                       # 5 seeds, all arms
    python -m atelier.validate --seeds 0 1 --arms naive,atelier
    python -m atelier.validate --ewc-lambda 1000

Outputs (default ``results/validation/``):
    report.json  per-seed records, aggregates, paired comparisons
    summary.csv  one row per arm: mean/std, extra memory, plate-passes
    fig_validation.png
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats as sstats

from . import config as C
from .data import load_data
from .engine import (
    clone_hand,
    evaluate_periods,
    per_plate_errors,
    train_academy,
    train_schema,
)
from .figures import fig_validation
from .models import Academy, count_parameters
from .salon import archive_errors, plates_to_tensor, top_per_period

DEFAULT_SEEDS = [0, 1, 2, 3, 4]
ALL_ARMS = [
    "naive", "ewc", "replay_reservoir", "replay_full_random", "atelier",
    "joint_oracle", "recovery_period_eye", "recovery_random",
]
FLOOR = "when_learned"
OLD = [0, 1, 2, 3, 4]
ALLP = list(range(C.NUM_PERIODS))

ORACLE_EPOCHS = 8
EWC_LAMBDA = 1e7   # chosen on a pilot-seed sweep over {30 ... 3e7} (see README)
RESERVOIR_CAPACITY = 2000

# bytes of external state each arm carries (after the stream): see README
ARCHIVE_BYTES = C.NUM_PERIODS * C.STREAM_N * 28 * 28
RESERVOIR_BYTES = RESERVOIR_CAPACITY * 28 * 28
EWC_BYTES = C.NUM_PERIODS * 2 * 345_345 * 4  # Academy + 5 rooms: anchor + Fisher each
SALON_PLATE_PASSES = C.SALON_PER_PERIOD * sum(range(2, C.NUM_PERIODS + 1))  # 800..2400 per room


# --------------------------------------------------------------------------- #
# seeding helpers (deterministic per seed / room)
# --------------------------------------------------------------------------- #
def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def _s_academy(seed: int) -> int:
    return 100 + seed


def _s_stream(seed: int, p: int) -> int:
    return 1000 + seed * 100 + p


def _s_salon(seed: int, p: int) -> int:
    return 2000 + seed * 100 + p


def _s_fisher(seed: int, p: int) -> int:
    return 6000 + seed * 100 + p


def _s_oracle(seed: int) -> int:
    return 5000 + seed


def _s_recovery(seed: int, k: int) -> int:
    return 3000 + seed * 100 + k


def _s_random_sel(seed: int, k: int) -> int:
    return 7000 + seed * 100 + k


def _s_reservoir(seed: int) -> int:
    return 7100 + seed


# --------------------------------------------------------------------------- #
# data helpers
# --------------------------------------------------------------------------- #
def to_u8(plates: torch.Tensor) -> np.ndarray:
    x = plates.detach().cpu().clamp(0.0, 1.0) * 255.0
    return x.round().to(torch.uint8).view(x.shape[0], -1).numpy()


def build_archive_u8(stream_plates: dict[int, torch.Tensor]) -> np.ndarray:
    return np.concatenate([to_u8(stream_plates[p]) for p in range(C.NUM_PERIODS)])


def _mean_on(errs: dict, periods) -> float:
    return float(np.mean([errs[p] for p in periods]))


def _arm_record(errs: dict[int, float]) -> dict:
    return {
        "old_mean": _mean_on(errs, OLD),
        "all_mean": _mean_on(errs, ALLP),
        "per_period": {str(p): float(errs[p]) for p in ALLP},
    }


# --------------------------------------------------------------------------- #
# arms
# --------------------------------------------------------------------------- #
def run_naive(eye, base_hand, stream_plates, test_plates, seed, device):
    hand = clone_hand(base_hand).to(device)
    hist = [evaluate_periods(eye, hand, test_plates)]
    baselines = [per_plate_errors(eye, hand, stream_plates[0].to(device)).cpu().numpy()]
    for p in C.STREAM_PERIODS:
        train_schema(
            eye, hand, stream_plates[p], epochs=C.STREAM_EPOCHS,
            batch_size=C.STREAM_BATCH, lr=C.STREAM_LR,
            seed=_s_stream(seed, p), device=device,
        )
        baselines.append(
            per_plate_errors(eye, hand, stream_plates[p].to(device)).cpu().numpy()
        )
        hist.append(evaluate_periods(eye, hand, test_plates))
    return hand, hist, np.concatenate(baselines)


def run_atelier(eye, base_hand, stream_plates, arch_u8, periods, test_plates, seed, device):
    hand = clone_hand(base_hand).to(device)
    hist = [evaluate_periods(eye, hand, test_plates)]
    baselines = [per_plate_errors(eye, hand, stream_plates[0].to(device)).cpu().numpy()]
    for p in C.STREAM_PERIODS:
        train_schema(
            eye, hand, stream_plates[p], epochs=C.STREAM_EPOCHS,
            batch_size=C.STREAM_BATCH, lr=C.STREAM_LR,
            seed=_s_stream(seed, p), device=device,
        )
        baselines.append(
            per_plate_errors(eye, hand, stream_plates[p].to(device)).cpu().numpy()
        )
        baseline = np.concatenate(baselines)
        n = (p + 1) * C.STREAM_N
        cur = archive_errors(eye, hand, arch_u8[:n], device)
        idx = top_per_period(cur - baseline, periods[:n], C.SALON_PER_PERIOD)
        imgs = plates_to_tensor(arch_u8, idx, device)
        train_schema(
            eye, hand, imgs, epochs=C.SALON_EPOCHS, batch_size=C.SALON_BATCH,
            lr=C.SALON_LR, seed=_s_salon(seed, p), device=device,
        )
        hist.append(evaluate_periods(eye, hand, test_plates))
    return hand, hist


def run_replay_full_random(eye, base_hand, stream_plates, arch_u8, test_plates, seed, device):
    """Same archive and same re-study budget as Atelier, but uniform random plates."""
    hand = clone_hand(base_hand).to(device)
    hist = [evaluate_periods(eye, hand, test_plates)]
    for p in C.STREAM_PERIODS:
        train_schema(
            eye, hand, stream_plates[p], epochs=C.STREAM_EPOCHS,
            batch_size=C.STREAM_BATCH, lr=C.STREAM_LR,
            seed=_s_stream(seed, p), device=device,
        )
        n = (p + 1) * C.STREAM_N
        k = C.SALON_PER_PERIOD * (p + 1)
        rng = np.random.default_rng(_s_random_sel(seed, p))
        idx = np.sort(rng.choice(n, size=k, replace=False))
        imgs = plates_to_tensor(arch_u8, idx, device)
        train_schema(
            eye, hand, imgs, epochs=C.SALON_EPOCHS, batch_size=C.SALON_BATCH,
            lr=C.SALON_LR, seed=_s_salon(seed, p), device=device,
        )
        hist.append(evaluate_periods(eye, hand, test_plates))
    return hand, hist


def _train_reservoir_mixed(eye, hand, current, buffer, *, epochs, batch_size, lr,
                           seed, device):
    """Compute-matched replay: same steps and batch size as naive; half of each
    batch is the current room, half is drawn from the reservoir."""
    eye.eval()
    hand.to(device)
    hand.train()
    current = current.to(device)
    buffer = buffer.to(device)
    opt = torch.optim.Adam(hand.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed)
    n = current.shape[0]
    half = batch_size // 2
    steps = n // batch_size
    for _ in range(epochs):
        for _ in range(steps):
            ic = torch.randint(0, n, (half,), generator=gen).to(device)
            ir = torch.randint(0, buffer.shape[0], (batch_size - half,), generator=gen).to(device)
            xb = torch.cat([current[ic], buffer[ir]], dim=0)
            with torch.no_grad():
                zb = eye(xb)
            loss = F.mse_loss(hand(zb), xb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    hand.eval()
    return hand


def run_replay_reservoir(eye, base_hand, stream_plates, test_plates, seed, device,
                         capacity: int = RESERVOIR_CAPACITY):
    """A fixed 2,000-plate uniform reservoir; replay is mixed into every batch."""
    rng = np.random.default_rng(_s_reservoir(seed))
    hand = clone_hand(base_hand).to(device)
    hist = [evaluate_periods(eye, hand, test_plates)]
    seen = stream_plates[0].clone()  # experiences from the Academy
    sel = np.sort(rng.choice(seen.shape[0], size=capacity, replace=False))
    buffer = seen[torch.from_numpy(sel)].clone()
    for p in C.STREAM_PERIODS:
        seen = torch.cat([seen, stream_plates[p]], dim=0)
        sel = np.sort(rng.choice(seen.shape[0], size=capacity, replace=False))
        buffer = seen[torch.from_numpy(sel)].clone()
        _train_reservoir_mixed(
            eye, hand, stream_plates[p], buffer, epochs=C.STREAM_EPOCHS,
            batch_size=C.STREAM_BATCH, lr=C.STREAM_LR,
            seed=_s_stream(seed, p), device=device,
        )
        hist.append(evaluate_periods(eye, hand, test_plates))
    return hand, hist


def compute_fisher(eye, hand, images, device, *, batch_size: int = 128, seed: int = 0):
    """Diagonal empirical Fisher: mean over batches of squared batch-mean gradients."""
    eye.eval()
    hand.eval()
    images = images.to(device)
    fisher = {n: torch.zeros_like(p) for n, p in hand.named_parameters()}
    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(images.shape[0], generator=gen)
    steps = 0
    for i in range(0, images.shape[0], batch_size):
        idx = perm[i:i + batch_size].to(device)
        xb = images[idx]
        with torch.no_grad():
            zb = eye(xb)
        loss = F.mse_loss(hand(zb), xb)
        hand.zero_grad(set_to_none=True)
        loss.backward()
        for name, p in hand.named_parameters():
            if p.grad is not None:
                fisher[name] += p.grad.detach().pow(2)
        steps += 1
    hand.zero_grad(set_to_none=True)
    hand.eval()
    return {name: (g / max(steps, 1)).detach() for name, g in fisher.items()}


def _train_schema_ewc(eye, hand, images, ewc_tasks, lam, *, epochs, batch_size, lr,
                      seed, device):
    eye.eval()
    hand.to(device)
    hand.train()
    images = images.to(device)
    params = dict(hand.named_parameters())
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
            loss = F.mse_loss(hand(zb), xb)
            if ewc_tasks:
                pen = torch.zeros((), device=device)
                for anchor, fisher in ewc_tasks:
                    for name, p in params.items():
                        pen = pen + (fisher[name] * (p - anchor[name]).pow(2)).sum()
                loss = loss + 0.5 * lam * pen
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    hand.eval()
    return hand


def run_ewc(eye, base_hand, stream_plates, test_plates, seed, device, lam: float = EWC_LAMBDA):
    """Exact EWC: one Fisher + anchor snapshot per task (Academy + each room)."""
    hand = clone_hand(base_hand).to(device)
    hist = [evaluate_periods(eye, hand, test_plates)]
    tasks: list[tuple[dict, dict]] = []

    def add_task(images, p: int):
        fisher = compute_fisher(eye, hand, images, device, seed=_s_fisher(seed, p))
        anchor = {k: v.detach().clone() for k, v in hand.state_dict().items()}
        tasks.append((anchor, fisher))

    add_task(stream_plates[0], 0)  # protect the Academy too
    for p in C.STREAM_PERIODS:
        _train_schema_ewc(
            eye, hand, stream_plates[p], tasks, lam, epochs=C.STREAM_EPOCHS,
            batch_size=C.STREAM_BATCH, lr=C.STREAM_LR,
            seed=_s_stream(seed, p), device=device,
        )
        add_task(stream_plates[p], p)
        hist.append(evaluate_periods(eye, hand, test_plates))
    return hand, hist


def run_oracle(eye, base_hand, stream_plates, test_plates, seed, device,
               epochs: int = ORACLE_EPOCHS):
    """Upper bound: one Hand trained jointly on all six conventions at once."""
    hand = clone_hand(base_hand).to(device)
    all_plates = torch.cat([stream_plates[p] for p in range(C.NUM_PERIODS)], dim=0)
    train_schema(
        eye, hand, all_plates, epochs=epochs, batch_size=C.STREAM_BATCH,
        lr=C.STREAM_LR, seed=_s_oracle(seed), device=device,
    )
    return hand, evaluate_periods(eye, hand, test_plates)


def run_recovery(eye, base_hand, naive_state, arch_u8, periods, baseline_full,
                 test_plates, seed, device, selector: str):
    hand = clone_hand(base_hand).to(device)
    hand.load_state_dict({k: v.to(device) for k, v in naive_state.items()})
    hand.eval()
    curve = [evaluate_periods(eye, hand, test_plates)]
    n_total = arch_u8.shape[0]
    for k in range(C.RECOVERY_PASSES):
        if selector == "period_eye":
            cur = archive_errors(eye, hand, arch_u8, device)
            idx = top_per_period(cur - baseline_full, periods, C.RECOVERY_PER_PERIOD)
        else:
            rng = np.random.default_rng(_s_random_sel(seed, 50 + k))
            kk = C.RECOVERY_PER_PERIOD * C.NUM_PERIODS
            idx = np.sort(rng.choice(n_total, size=kk, replace=False))
        imgs = plates_to_tensor(arch_u8, idx, device)
        train_schema(
            eye, hand, imgs, epochs=1, batch_size=C.SALON_BATCH, lr=C.SALON_LR,
            seed=_s_recovery(seed, k), device=device,
        )
        curve.append(evaluate_periods(eye, hand, test_plates))
    return curve


# --------------------------------------------------------------------------- #
# one replicate
# --------------------------------------------------------------------------- #
def run_seed(seed: int, data: dict, arch_u8: np.ndarray, periods: np.ndarray,
             device, *, arms: set[str], ewc_lambda: float, oracle_epochs: int,
             reservoir: int, log=print) -> dict:
    t_seed = time.time()
    _seed_all(seed)
    test_plates = data["test_plates"]
    stream_plates = data["stream_plates"]

    t0 = time.time()
    academy = Academy().to(device)
    train_academy(
        academy, data["academy_plates"], epochs=C.ACADEMY_EPOCHS,
        batch_size=C.ACADEMY_BATCH, lr=C.ACADEMY_LR,
        seed=_s_academy(seed), device=device,
    )
    eye = academy.eye.eval()
    eye.requires_grad_(False)
    base_hand = academy.hand.eval()
    init_eval = evaluate_periods(eye, base_hand, test_plates)
    log(f"  [seed {seed}] academy {time.time() - t0:.1f}s  P0={init_eval[0]:.4f}")
    torch.save({"eye": eye.state_dict(), "hand": base_hand.state_dict()},
               Path(getattr(run_seed, "ckpt_dir", ".")) / f"academy_seed{seed}.pt")

    rec: dict = {
        "seed": seed,
        "arms": {},
        "curves": {},
        "seconds": {},
    }
    naive_state = None
    floor_period = {}

    # ---- naive -----------------------------------------------------------
    if "naive" in arms or "recovery_period_eye" in arms or "recovery_random" in arms:
        t0 = time.time()
        naive_hand, naive_hist, baseline_full = run_naive(
            eye, base_hand, stream_plates, test_plates, seed, device,
        )
        naive_state = {k: v.detach().clone() for k, v in naive_hand.state_dict().items()}
        rec["seconds"]["naive"] = time.time() - t0
        rec["naive_history"] = [
            _arm_record({p: hist[p] for p in ALLP}) for hist in naive_hist
        ]
        if "naive" in arms:
            rec["arms"]["naive"] = _arm_record(naive_hist[-1])
        floor_period[0] = init_eval[0]
        for p in C.STREAM_PERIODS:
            floor_period[p] = naive_hist[p][p]
        rec["arms"][FLOOR] = _arm_record(floor_period)
        log(f"  [seed {seed}] naive {rec['seconds']['naive']:.1f}s  "
            f"old={rec['arms']['naive']['old_mean']:.4f}" if "naive" in arms else
            f"  [seed {seed}] naive {rec['seconds']['naive']:.1f}s")

    # ---- atelier ---------------------------------------------------------
    if "atelier" in arms:
        t0 = time.time()
        _, hist = run_atelier(eye, base_hand, stream_plates, arch_u8, periods,
                              test_plates, seed, device)
        rec["seconds"]["atelier"] = time.time() - t0
        rec["arms"]["atelier"] = _arm_record(hist[-1])
        log(f"  [seed {seed}] atelier {rec['seconds']['atelier']:.1f}s  "
            f"old={rec['arms']['atelier']['old_mean']:.4f}")

    # ---- replay_full_random ---------------------------------------------
    if "replay_full_random" in arms:
        t0 = time.time()
        _, hist = run_replay_full_random(eye, base_hand, stream_plates, arch_u8,
                                         test_plates, seed, device)
        rec["seconds"]["replay_full_random"] = time.time() - t0
        rec["arms"]["replay_full_random"] = _arm_record(hist[-1])
        log(f"  [seed {seed}] replay_full_random {rec['seconds']['replay_full_random']:.1f}s  "
            f"old={rec['arms']['replay_full_random']['old_mean']:.4f}")

    # ---- replay_reservoir -----------------------------------------------
    if "replay_reservoir" in arms:
        t0 = time.time()
        _, hist = run_replay_reservoir(eye, base_hand, stream_plates, test_plates,
                                       seed, device, capacity=reservoir)
        rec["seconds"]["replay_reservoir"] = time.time() - t0
        rec["arms"]["replay_reservoir"] = _arm_record(hist[-1])
        log(f"  [seed {seed}] replay_reservoir {rec['seconds']['replay_reservoir']:.1f}s  "
            f"old={rec['arms']['replay_reservoir']['old_mean']:.4f}")

    # ---- ewc -------------------------------------------------------------
    if "ewc" in arms:
        t0 = time.time()
        _, hist = run_ewc(eye, base_hand, stream_plates, test_plates, seed, device,
                          lam=ewc_lambda)
        rec["seconds"]["ewc"] = time.time() - t0
        rec["arms"]["ewc"] = _arm_record(hist[-1])
        log(f"  [seed {seed}] ewc(lambda={ewc_lambda:g}) {rec['seconds']['ewc']:.1f}s  "
            f"old={rec['arms']['ewc']['old_mean']:.4f}")

    # ---- joint oracle ----------------------------------------------------
    if "joint_oracle" in arms:
        t0 = time.time()
        _, ev = run_oracle(eye, base_hand, stream_plates, test_plates, seed, device,
                           epochs=oracle_epochs)
        rec["seconds"]["joint_oracle"] = time.time() - t0
        rec["arms"]["joint_oracle"] = _arm_record(ev)
        log(f"  [seed {seed}] joint_oracle {rec['seconds']['joint_oracle']:.1f}s  "
            f"old={rec['arms']['joint_oracle']['old_mean']:.4f}")

    # ---- recovery arms (need naive final state) --------------------------
    for selector, arm in (("period_eye", "recovery_period_eye"),
                          ("random", "recovery_random")):
        if arm not in arms:
            continue
        assert naive_state is not None and baseline_full is not None
        t0 = time.time()
        curve = run_recovery(eye, base_hand, naive_state, arch_u8, periods,
                             baseline_full, test_plates, seed, device, selector)
        rec["seconds"][arm] = time.time() - t0
        rec["curves"][selector] = [_arm_record(c) for c in curve]
        rec["arms"][arm] = _arm_record(curve[-1])
        log(f"  [seed {seed}] {arm} {rec['seconds'][arm]:.1f}s  "
            f"old={rec['arms'][arm]['old_mean']:.4f}  curve=" +
            " ".join(f"{c['old_mean']:.4f}" for c in rec["curves"][selector]))

    rec["seconds"]["seed_total"] = time.time() - t_seed
    log(f"  [seed {seed}] total {rec['seconds']['seed_total']:.1f}s")
    return rec


# --------------------------------------------------------------------------- #
# aggregation
# --------------------------------------------------------------------------- #
ARM_META = {
    "when_learned": {
        "label": "When learned (floor)", "extra_mb": 0.0, "plate_passes": 0,
        "note": "error on each room the moment it was learned — a reference, not a method",
    },
    "joint_oracle": {
        "label": "Joint oracle (upper bound)", "extra_mb": 0.0,
        "plate_passes": ORACLE_EPOCHS * C.NUM_PERIODS * C.STREAM_N,
        "note": "one Hand trained jointly on all six conventions at once; not a stream method",
    },
    "atelier": {
        "label": "Atelier: archive + Salon", "extra_mb": ARCHIVE_BYTES / 1e6,
        "plate_passes": 200_000 + SALON_PLATE_PASSES,
        "note": "append-only archive; Period-Eye Salon after every room (800–2,400 plates each)",
    },
    "replay_full_random": {
        "label": "Full archive + random re-study", "extra_mb": ARCHIVE_BYTES / 1e6,
        "plate_passes": 200_000 + SALON_PLATE_PASSES,
        "note": "same archive and re-study budget as Atelier; uniform random plates",
    },
    "replay_reservoir": {
        "label": "Reservoir replay (2k plates)", "extra_mb": RESERVOIR_BYTES / 1e6,
        "plate_passes": 199_680,
        "note": "fixed 2,000-plate reservoir; half of every batch is replay — compute-matched with naive",
    },
    "ewc": {
        "label": "EWC (exact)", "extra_mb": EWC_BYTES / 1e6,
        "plate_passes": 230_000,
        "note": "per-task Fisher + anchor (6 snapshots); +30,000 Fisher plate-passes",
    },
    "naive": {
        "label": "Naive sequential", "extra_mb": 0.0, "plate_passes": 200_000,
        "note": "one shared Hand, no memory — the control",
    },
    "recovery_period_eye": {
        "label": "Recovery: Period Eye", "extra_mb": ARCHIVE_BYTES / 1e6,
        "plate_passes": C.RECOVERY_PASSES * C.RECOVERY_PER_PERIOD * C.NUM_PERIODS,
        "note": "6 Salon passes from the naive final state; plates that fell furthest",
    },
    "recovery_random": {
        "label": "Recovery: random revisit", "extra_mb": ARCHIVE_BYTES / 1e6,
        "plate_passes": C.RECOVERY_PASSES * C.RECOVERY_PER_PERIOD * C.NUM_PERIODS,
        "note": "same 6 passes, uniform random plates",
    },
}
TABLE_ORDER = [
    "when_learned", "joint_oracle", "atelier", "replay_full_random",
    "replay_reservoir", "ewc", "naive", "recovery_period_eye", "recovery_random",
]
STREAM_ARMS_FOR_FIG = [
    "joint_oracle", "atelier", "replay_full_random", "replay_reservoir", "ewc", "naive",
]


def _summ(vals) -> dict:
    a = np.asarray(vals, dtype=float)
    n = len(a)
    sd = float(np.std(a, ddof=1)) if n > 1 else 0.0
    return {
        "mean": float(np.mean(a)),
        "std": sd,
        "n": int(n),
        "ci95": float(1.96 * sd / math.sqrt(n)) if n > 1 else 0.0,
        "min": float(np.min(a)),
        "max": float(np.max(a)),
    }


def aggregate(records: list[dict], arms_run: list[str], ewc_lambda: float,
              oracle_epochs: int, reservoir: int) -> dict:
    present = []
    for arm in TABLE_ORDER:
        if arm == FLOOR:
            if all(
                FLOOR in r["arms"] and math.isfinite(r["arms"][FLOOR]["old_mean"])
                for r in records
            ):
                present.append(arm)
        elif arm in arms_run and any(arm in r["arms"] for r in records):
            present.append(arm)

    agg = {}
    for arm in present:
        olds = [r["arms"][arm]["old_mean"] for r in records]
        alls = [r["arms"][arm]["all_mean"] for r in records]
        per_period = {}
        for p in ALLP:
            vals = [r["arms"][arm]["per_period"][str(p)] for r in records]
            per_period[str(p)] = _summ(vals)
        agg[arm] = {
            "old": _summ(olds),
            "all": _summ(alls),
            "per_period": per_period,
            **ARM_META[arm],
            "extra_mb": EWC_BYTES / 1e6 if arm == "ewc" else ARM_META[arm]["extra_mb"],
        }

    # derived per-seed metrics (gap closure / avoidance)
    derived: dict[str, dict] = {}
    for r in records:
        arms = r["arms"]
        if FLOOR not in arms or not math.isfinite(arms[FLOOR]["old_mean"]):
            continue
        floor_old = arms[FLOOR]["old_mean"]
        d = {}
        if "naive" in arms:
            naive_old = arms["naive"]["old_mean"]
            gap = naive_old - floor_old
            d["forgetting_factor_naive"] = naive_old / floor_old if floor_old > 0 else float("nan")
            for arm in ("atelier", "replay_full_random", "replay_reservoir", "ewc"):
                if arm in arms:
                    d[f"{arm}_gap_avoided"] = (
                        (naive_old - arms[arm]["old_mean"]) / gap if gap > 0 else float("nan")
                    )
            if "joint_oracle" in arms:
                d["oracle_old_vs_floor_ratio"] = (
                    arms["joint_oracle"]["old_mean"] / floor_old if floor_old > 0 else float("nan")
                )
            for selector, arm in (("period_eye", "recovery_period_eye"),
                                  ("random", "recovery_random")):
                if selector in r.get("curves", {}):
                    curve = r["curves"][selector]
                    d[f"{arm}_pass1_gap_closed"] = (
                        (naive_old - curve[1]["old_mean"]) / gap if gap > 0 else float("nan")
                    )
                    d[f"{arm}_final_gap_closed"] = (
                        (naive_old - curve[-1]["old_mean"]) / gap if gap > 0 else float("nan")
                    )
        derived[str(r["seed"])] = d

    derived_agg = {}
    if derived:
        keys = sorted({k for d in derived.values() for k in d})
        for k in keys:
            vals = [derived[str(r["seed"])][k] for r in records if k in derived[str(r["seed"])]]
            derived_agg[k] = _summ(vals)

    # paired comparisons on old-room MSE
    pairs = []
    candidates = [
        ("atelier", "naive"), ("atelier", "replay_full_random"),
        ("atelier", "replay_reservoir"), ("atelier", "ewc"),
        ("atelier", "joint_oracle"), ("replay_full_random", "naive"),
        ("replay_reservoir", "naive"), ("ewc", "naive"),
        ("recovery_period_eye", "recovery_random"),
        ("joint_oracle", "naive"),
    ]
    for a, b in candidates:
        if all(a in r["arms"] and b in r["arms"] for r in records):
            va = np.array([r["arms"][a]["old_mean"] for r in records])
            vb = np.array([r["arms"][b]["old_mean"] for r in records])
            diff = va - vb
            if np.allclose(diff, diff[0]):
                pval = 1.0 if abs(diff[0]) < 1e-12 else 0.0
                tstat = 0.0
            else:
                tstat, pval = sstats.ttest_rel(va, vb)
                tstat, pval = float(tstat), float(pval)
            pairs.append({
                "a": a, "b": b,
                "mean_diff_a_minus_b": float(np.mean(diff)),
                "std_diff": float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0,
                "a_better_in": int(np.sum(diff < 0)),
                "n": int(len(diff)),
                "paired_t": float(tstat) if not (isinstance(tstat, float) and math.isnan(tstat)) else 0.0,
                "p_value": float(pval) if not math.isnan(pval) else 1.0,
            })

    # recovery curves aggregated
    curves_agg = {}
    for selector in ("period_eye", "random"):
        if all(selector in r.get("curves", {}) for r in records):
            passes = len(records[0]["curves"][selector])
            curves_agg[selector] = [
                _summ([r["curves"][selector][k]["old_mean"] for r in records])
                for k in range(passes)
            ]

    return {
        "arms_run": present,
        "config": {
            "seeds": [r["seed"] for r in records],
            "ewc_lambda": ewc_lambda,
            "oracle_epochs": oracle_epochs,
            "reservoir_capacity": reservoir,
            "stream_epochs": C.STREAM_EPOCHS,
            "academy_epochs": C.ACADEMY_EPOCHS,
            "salon_per_period": C.SALON_PER_PERIOD,
            "recovery_passes": C.RECOVERY_PASSES,
            "recovery_per_period": C.RECOVERY_PER_PERIOD,
            "old_rooms": OLD,
        },
        "aggregates": agg,
        "derived": derived_agg,
        "paired": pairs,
        "curves": curves_agg,
    }


def write_summary_csv(path: Path, agg_result: dict) -> None:
    agg = agg_result["aggregates"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "label", "old_mean_mse", "old_std", "old_ci95",
                    "all_mean_mse", "all_std", "extra_memory_mb",
                    "plate_passes", "note"])
        for arm in agg_result["arms_run"]:
            a = agg[arm]
            w.writerow([
                arm, a["label"], f"{a['old']['mean']:.6f}", f"{a['old']['std']:.6f}",
                f"{a['old']['ci95']:.6f}", f"{a['all']['mean']:.6f}",
                f"{a['all']['std']:.6f}", f"{a['extra_mb']:.2f}",
                a["plate_passes"], a["note"],
            ])


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="ATELIER step-1 validation (seeded replicates)")
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    ap.add_argument("--arms", default="all",
                    help="comma-separated arms, or 'all' (default)")
    ap.add_argument("--ewc-lambda", type=float, default=EWC_LAMBDA)
    ap.add_argument("--oracle-epochs", type=int, default=ORACLE_EPOCHS)
    ap.add_argument("--reservoir", type=int, default=RESERVOIR_CAPACITY)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results/validation")
    ap.add_argument("--runs", default="runs/validation")
    ap.add_argument("--no-fig", action="store_true")
    args = ap.parse_args(argv)

    root = Path(__file__).resolve().parents[2]
    out_dir = root / args.results
    runs_dir = root / args.runs
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    if args.arms == "all":
        arms = set(ALL_ARMS)
    else:
        arms = {a.strip() for a in args.arms.split(",") if a.strip()}
        bad = arms - set(ALL_ARMS)
        if bad:
            raise SystemExit(f"unknown arms: {sorted(bad)}; valid: {ALL_ARMS}")
    # recovery needs naive; make sure it is computed
    if arms & {"recovery_period_eye", "recovery_random"}:
        arms_for_run = set(arms) | {"naive"}
    else:
        arms_for_run = set(arms)

    if args.device == "cpu":
        device = torch.device("cpu")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"[validate] device={device} seeds={args.seeds} arms={sorted(arms)} "
          f"ewc_lambda={args.ewc_lambda:g}", flush=True)

    data = load_data(root / args.data, device)
    arch_u8 = build_archive_u8(data["stream_plates"])
    periods = np.repeat(np.arange(C.NUM_PERIODS), C.STREAM_N)
    run_seed.ckpt_dir = str(runs_dir)

    t0 = time.time()
    records = []
    for i, seed in enumerate(args.seeds, 1):
        print(f"[validate] seed {seed} ({i}/{len(args.seeds)})", flush=True)
        records.append(run_seed(
            seed, data, arch_u8, periods, device, arms=arms_for_run,
            ewc_lambda=args.ewc_lambda, oracle_epochs=args.oracle_epochs,
            reservoir=args.reservoir,
        ))
    total = time.time() - t0

    agg_result = aggregate(records, sorted(arms), args.ewc_lambda,
                           args.oracle_epochs, args.reservoir)
    report = {
        "project": "ATELIER",
        "stage": "step-1 validation",
        "device": str(device),
        "total_seconds": total,
        "config": agg_result["config"],
        "aggregates": agg_result["aggregates"],
        "derived": agg_result["derived"],
        "paired": agg_result["paired"],
        "curves": agg_result["curves"],
        "per_seed": records,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=float) + "\n")
    write_summary_csv(out_dir / "summary.csv", agg_result)

    if not args.no_fig and len(records) > 0:
        try:
            fig_validation(out_dir, agg_result)
            docs_assets = root / "docs" / "assets"
            if docs_assets.is_dir():
                shutil.copy2(out_dir / "fig_validation.png", docs_assets / "fig_validation.png")
        except Exception as exc:  # pragma: no cover - figure is optional
            print(f"[validate] figure failed: {exc!r}", flush=True)

    # ------------------------------------------------------------ printout
    print("\n================ ATELIER validation (mean ± std over "
          f"{len(records)} seeds) ================")
    print(f"{'arm':<24}{'old 0-4 MSE':>22}{'all 0-5 MSE':>22}{'extra':>10}{'passes':>10}")
    for arm in agg_result["arms_run"]:
        a = agg_result["aggregates"][arm]
        print(f"{arm:<24}{a['old']['mean']:>10.4f} ± {a['old']['std']:<7.4f}"
              f"{a['all']['mean']:>10.4f} ± {a['all']['std']:<7.4f}"
              f"{a['extra_mb']:>8.1f}M{a['plate_passes']:>10,}")
    print("\npaired comparisons (a − b, old-room MSE; negative favours a):")
    for p in agg_result["paired"]:
        print(f"  {p['a']:<22} − {p['b']:<22} "
              f"{p['mean_diff_a_minus_b']:+.4f} ± {p['std_diff']:.4f}  "
              f"a better in {p['a_better_in']}/{p['n']}  p={p['p_value']:.4f}")
    print(f"\ntotal {total:.1f}s   results: {out_dir}")
    print(f"csv: {out_dir / 'summary.csv'}   report: {out_dir / 'report.json'}")


if __name__ == "__main__":
    main()
