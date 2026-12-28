"""Step 2a - the Curator: interleaved replay from curated archive pools.

Step 1 showed that a compute-matched reservoir replay buffer beats the v0
post-room Salon. Here every replay arm replays *during* training instead:
each batch is half current room, half drawn from a pool chosen from the archive.

    reservoir_K        uniform random K-plate sample of everything seen so far
    curator_kcenter_K  per-room greedy k-center coverage (extremes, the avant-garde)
    curator_kmeans_K   per-room k-means prototypes (typical works, the academy)
    archive_30k        uniform replay from every plate seen so far (no curation)

All arms are compute-matched with naive: same number of steps (8 epochs x 39
steps per room) and same batch size (128). 5 seeds (0-4).

Usage:
    python -m atelier.curator                 # 5 seeds, all arms (~5 min on MPS)
    python -m atelier.curator --seeds 0 1

Outputs (default ``results/curator/``):
    report.json, summary.csv, fig_curator.png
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
from scipy import stats as sstats
from scipy.cluster.vq import kmeans2

from . import config as C
from .data import load_data
from .engine import (
    clone_hand,
    evaluate_periods,
    train_academy,
    train_schema,
)
from .figures import fig_curator
from .models import Academy
from .validate import (
    ALLP,
    OLD,
    _arm_record,
    _s_academy,
    _s_stream,
    _seed_all,
    _summ,
    _train_reservoir_mixed,
)

SEEDS = [0, 1, 2, 3, 4]
NAIVE = "naive"
FLOOR = "when_learned"

ARM_SPECS = {
    "reservoir_300": ("reservoir", 300),
    "reservoir_600": ("reservoir", 600),
    "reservoir_2000": ("reservoir", 2000),
    "curator_kcenter_300": ("kcenter", 300),
    "curator_kcenter_600": ("kcenter", 600),
    "curator_kcenter_1200": ("kcenter", 1200),
    "curator_kmeans_300": ("kmeans", 300),
    "curator_kmeans_600": ("kmeans", 600),
    "archive_30k": ("all", 10 ** 9),
}
ALL_ARMS = [NAIVE] + list(ARM_SPECS.keys())

ARM_META = {
    NAIVE: {"label": "Naive sequential", "family": "naive", "pool": 0,
            "note": "no replay — the control"},
    "reservoir_300": {"label": "Reservoir · 300", "family": "reservoir", "pool": 300,
                      "note": "uniform random pool of 300 seen plates"},
    "reservoir_600": {"label": "Reservoir · 600", "family": "reservoir", "pool": 600,
                      "note": "uniform random pool of 600 seen plates"},
    "reservoir_2000": {"label": "Reservoir · 2,000", "family": "reservoir", "pool": 2000,
                       "note": "uniform random pool of 2,000 seen plates (Step-1 anchor)"},
    "curator_kcenter_300": {"label": "Curator k-center · 300", "family": "kcenter", "pool": 300,
                            "note": "per-room greedy k-center coverage, 300 plates"},
    "curator_kcenter_600": {"label": "Curator k-center · 600", "family": "kcenter", "pool": 600,
                            "note": "per-room greedy k-center coverage, 600 plates"},
    "curator_kcenter_1200": {"label": "Curator k-center · 1,200", "family": "kcenter", "pool": 1200,
                             "note": "per-room greedy k-center coverage, 1,200 plates"},
    "curator_kmeans_300": {"label": "Curator k-means · 300", "family": "kmeans", "pool": 300,
                           "note": "per-room k-means prototypes (nearest plate per centre), 300 plates"},
    "curator_kmeans_600": {"label": "Curator k-means · 600", "family": "kmeans", "pool": 600,
                           "note": "per-room k-means prototypes (nearest plate per centre), 600 plates"},
    "archive_30k": {"label": "Archive · all seen", "family": "all", "pool": 30000,
                    "note": "uniform replay from every plate seen so far (up to 30,000)"},
}
FIG_ORDER = [
    "naive", "reservoir_300", "reservoir_600", "reservoir_2000",
    "curator_kcenter_300", "curator_kcenter_600", "curator_kcenter_1200",
    "curator_kmeans_300", "curator_kmeans_600", "archive_30k",
]
TABLE_ORDER = [FLOOR] + FIG_ORDER


def _memory_mb(arm: str) -> float:
    return ARM_META[arm]["pool"] * 28 * 28 / 1e6


# --------------------------------------------------------------------------- #
# curators: how to choose a replay pool from everything seen so far
# --------------------------------------------------------------------------- #
def encode_plates(eye, plates: torch.Tensor, device, batch_size: int = 2048) -> np.ndarray:
    """Frozen Eye latents for a stack of plates, as float32 numpy (N, d)."""
    eye.eval()
    out = []
    with torch.no_grad():
        for i in range(0, plates.shape[0], batch_size):
            xb = plates[i:i + batch_size].to(device)
            out.append(eye(xb).cpu())
    return torch.cat(out).numpy().astype(np.float32)


def select_reservoir(n_seen: int, k: int, rng: np.random.Generator) -> np.ndarray:
    k = min(k, n_seen)
    return np.sort(rng.choice(n_seen, size=k, replace=False)).astype(np.int64)


def select_kcenter(latents_seen: np.ndarray, periods_seen: np.ndarray, k: int) -> np.ndarray:
    """Per-room greedy k-center coverage: maximise the covered radius in latent space.

    Starts from the plate nearest the room centroid, then repeatedly adds the
    plate farthest from everything already chosen. This is coverage, not
    surprise: it deliberately selects the extremities of each room.
    """
    chosen_all: list[int] = []
    ps = sorted(np.unique(periods_seen).tolist())
    quota = max(1, k // len(ps))
    for p in ps:
        idx = np.flatnonzero(periods_seen == p)
        X = latents_seen[idx]
        q = min(quota, len(idx))
        first = int(np.argmin(((X - X.mean(0)) ** 2).sum(1)))
        sel = [first]
        min_d = ((X - X[first]) ** 2).sum(1)
        for _ in range(q - 1):
            nxt = int(np.argmax(min_d))
            sel.append(nxt)
            min_d = np.minimum(min_d, ((X - X[nxt]) ** 2).sum(1))
        chosen_all.extend(idx[sel].tolist())
    return np.array(sorted(chosen_all), dtype=np.int64)


def select_kmeans(latents_seen: np.ndarray, periods_seen: np.ndarray, k: int,
                  seed: int) -> np.ndarray:
    """Per-room k-means prototypes: q clusters, the real plate nearest each centre.

    Typical works rather than extremes: each chosen plate stands for a cluster
    of similar plates in its room.
    """
    chosen_all: list[int] = []
    ps = sorted(np.unique(periods_seen).tolist())
    quota = max(1, k // len(ps))
    for p in ps:
        idx = np.flatnonzero(periods_seen == p)
        X = latents_seen[idx].astype(np.float64)
        q = min(quota, len(idx))
        centroids, _ = kmeans2(X, q, iter=8, minit="++", seed=int(seed + 17 * p))
        sel = []
        for c in centroids:
            if not np.isfinite(c).all():
                continue
            sel.append(int(np.argmin(((X - c) ** 2).sum(1))))
        chosen_all.extend(idx[sorted(set(sel))].tolist())
    return np.array(sorted(chosen_all), dtype=np.int64)


# --------------------------------------------------------------------------- #
# one seed
# --------------------------------------------------------------------------- #
def run_seed(seed: int, data: dict, device, arms: list[str], log=print) -> dict:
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
    log(f"  [seed {seed}] academy {time.time() - t0:.1f}s")

    all_seen = torch.cat([stream_plates[p] for p in range(C.NUM_PERIODS)], dim=0)
    latents = encode_plates(eye, all_seen, device)
    periods = np.repeat(np.arange(C.NUM_PERIODS), C.STREAM_N)

    rec: dict = {"seed": seed, "arms": {}, "seconds": {}, "naive_history": []}

    # ---- naive control (also yields the when-learned floor) --------------
    t0 = time.time()
    hand = clone_hand(base_hand).to(device)
    hist = [evaluate_periods(eye, hand, test_plates)]
    for p in C.STREAM_PERIODS:
        train_schema(
            eye, hand, stream_plates[p], epochs=C.STREAM_EPOCHS,
            batch_size=C.STREAM_BATCH, lr=C.STREAM_LR,
            seed=_s_stream(seed, p), device=device,
        )
        hist.append(evaluate_periods(eye, hand, test_plates))
    floor = {0: init_eval[0], **{p: hist[p][p] for p in C.STREAM_PERIODS}}
    rec["arms"][NAIVE] = _arm_record(hist[-1])
    rec["arms"][FLOOR] = _arm_record(floor)
    rec["naive_history"] = [_arm_record(h) for h in hist]
    rec["seconds"][NAIVE] = time.time() - t0
    log(f"  [seed {seed}] naive {rec['seconds'][NAIVE]:.1f}s  "
        f"old={rec['arms'][NAIVE]['old_mean']:.4f}")

    # ---- replay arms ------------------------------------------------------
    for ai, arm in enumerate(a for a in arms if a != NAIVE):
        kind, k = ARM_SPECS[arm]
        t0 = time.time()
        hand = clone_hand(base_hand).to(device)
        hist = [evaluate_periods(eye, hand, test_plates)]
        rng = np.random.default_rng(8100 + seed * 100 + ai)
        pool_sizes = []
        for p in C.STREAM_PERIODS:
            n_seen = (p + 1) * C.STREAM_N
            seen_lat = latents[:n_seen]
            seen_per = periods[:n_seen]
            if kind == "reservoir":
                idx = select_reservoir(n_seen, k, rng)
            elif kind == "all":
                idx = np.arange(n_seen, dtype=np.int64)
            elif kind == "kcenter":
                idx = select_kcenter(seen_lat, seen_per, k)
            elif kind == "kmeans":
                idx = select_kmeans(seen_lat, seen_per, k, seed=seed * 1000 + p * 31 + 7)
            else:  # pragma: no cover
                raise ValueError(kind)
            pool_sizes.append(int(len(idx)))
            pool = all_seen[idx].clone()
            _train_reservoir_mixed(
                eye, hand, stream_plates[p], pool, epochs=C.STREAM_EPOCHS,
                batch_size=C.STREAM_BATCH, lr=C.STREAM_LR,
                seed=_s_stream(seed, p), device=device,
            )
            hist.append(evaluate_periods(eye, hand, test_plates))
        rec["arms"][arm] = _arm_record(hist[-1])
        rec["arms"][arm]["pool_sizes"] = pool_sizes
        rec["seconds"][arm] = time.time() - t0
        log(f"  [seed {seed}] {arm:<22} {rec['seconds'][arm]:5.1f}s  "
            f"old={rec['arms'][arm]['old_mean']:.4f}  pools={pool_sizes}")

    rec["seconds"]["seed_total"] = time.time() - t_seed
    log(f"  [seed {seed}] total {rec['seconds']['seed_total']:.1f}s")
    return rec


# --------------------------------------------------------------------------- #
# aggregation / output
# --------------------------------------------------------------------------- #
def aggregate(records: list[dict], arms_run: list[str]) -> dict:
    present = []
    for arm in TABLE_ORDER:
        if arm == FLOOR:
            present.append(arm)
        elif arm in arms_run:
            present.append(arm)
    agg = {}
    for arm in present:
        olds = [r["arms"][arm]["old_mean"] for r in records]
        alls = [r["arms"][arm]["all_mean"] for r in records]
        per_period = {
            str(p): _summ([r["arms"][arm]["per_period"][str(p)] for r in records])
            for p in ALLP
        }
        meta = ({"label": "When learned (floor)", "family": "floor", "pool": 0,
                 "note": "error on each room the moment it was learned — a reference, not a method"}
                if arm == FLOOR else ARM_META[arm])
        agg[arm] = {
            "old": _summ(olds), "all": _summ(alls), "per_period": per_period,
            **meta, "memory_mb": 0.0 if arm == FLOOR else _memory_mb(arm),
        }

    pairs = []
    candidates = [
        (NAIVE, FLOOR),
        ("reservoir_300", NAIVE), ("reservoir_600", NAIVE), ("reservoir_2000", NAIVE),
        ("curator_kcenter_300", NAIVE), ("curator_kcenter_600", NAIVE),
        ("curator_kcenter_1200", NAIVE), ("curator_kmeans_300", NAIVE),
        ("curator_kmeans_600", NAIVE), ("archive_30k", NAIVE),
        ("curator_kcenter_600", "reservoir_600"),
        ("curator_kcenter_300", "reservoir_300"),
        ("curator_kmeans_300", "reservoir_300"),
        ("curator_kmeans_300", "reservoir_600"),
        ("curator_kmeans_300", "reservoir_2000"),
        ("curator_kmeans_600", "reservoir_600"),
        ("curator_kmeans_600", "reservoir_2000"),
        ("curator_kmeans_600", "curator_kmeans_300"),
        ("curator_kcenter_600", "curator_kmeans_600"),
        ("curator_kcenter_600", "reservoir_2000"),
        ("curator_kcenter_1200", "reservoir_2000"),
        ("archive_30k", "reservoir_2000"),
        ("archive_30k", "curator_kmeans_600"),
    ]
    for a, b in candidates:
        if not all(a in r["arms"] and b in r["arms"] for r in records):
            continue
        va = np.array([r["arms"][a]["old_mean"] for r in records])
        vb = np.array([r["arms"][b]["old_mean"] for r in records])
        diff = va - vb
        if np.allclose(diff, diff[0]):
            tstat, pval = 0.0, (1.0 if abs(diff[0]) < 1e-12 else 0.0)
        else:
            tstat, pval = sstats.ttest_rel(va, vb)
            tstat, pval = float(tstat), float(pval)
        pairs.append({
            "a": a, "b": b,
            "mean_diff_a_minus_b": float(np.mean(diff)),
            "std_diff": float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0,
            "a_better_in": int(np.sum(diff < 0)),
            "n": int(len(diff)), "paired_t": float(tstat),
            "p_value": float(pval) if not math.isnan(pval) else 1.0,
        })

    return {
        "arms_run": present,
        "config": {"seeds": [r["seed"] for r in records], "stream_epochs": C.STREAM_EPOCHS,
                   "academy_epochs": C.ACADEMY_EPOCHS, "old_rooms": OLD},
        "aggregates": agg,
        "paired": pairs,
    }


def write_summary_csv(path: Path, agg_result: dict) -> None:
    agg = agg_result["aggregates"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "label", "pool_plates", "memory_mb", "old_mean_mse", "old_std",
                    "old_ci95", "all_mean_mse", "all_std", "note"])
        for arm in agg_result["arms_run"]:
            a = agg[arm]
            w.writerow([
                arm, a["label"], a["pool"], f"{a['memory_mb']:.3f}",
                f"{a['old']['mean']:.6f}", f"{a['old']['std']:.6f}",
                f"{a['old']['ci95']:.6f}", f"{a['all']['mean']:.6f}",
                f"{a['all']['std']:.6f}", a["note"],
            ])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Stage 2 - curator / interleaved replay experiment")
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--arms", default="all",
                    help="comma-separated arms, or 'all' (default)")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results/curator")
    ap.add_argument("--no-fig", action="store_true")
    args = ap.parse_args(argv)

    root = Path(__file__).resolve().parents[2]
    out_dir = root / args.results
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.arms == "all":
        arms = list(ALL_ARMS)
    else:
        arms = [a.strip() for a in args.arms.split(",") if a.strip()]
        bad = set(arms) - set(ALL_ARMS)
        if bad:
            raise SystemExit(f"unknown arms: {sorted(bad)}; valid: {ALL_ARMS}")
        if NAIVE not in arms:
            arms = [NAIVE] + arms

    if args.device == "cpu":
        device = torch.device("cpu")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"[curator] device={device} seeds={args.seeds} arms={arms}", flush=True)

    data = load_data(root / args.data, device)
    t0 = time.time()
    records = []
    for i, seed in enumerate(args.seeds, 1):
        print(f"[curator] seed {seed} ({i}/{len(args.seeds)})", flush=True)
        records.append(run_seed(seed, data, device, arms))
    total = time.time() - t0

    agg_result = aggregate(records, arms)
    report = {
        "project": "ATELIER", "stage": "step 2a - the Curator (curated interleaved replay)",
        "device": str(device), "total_seconds": total,
        "config": agg_result["config"],
        "aggregates": agg_result["aggregates"],
        "paired": agg_result["paired"],
        "per_seed": records,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=float) + "\n")
    write_summary_csv(out_dir / "summary.csv", agg_result)
    if not args.no_fig:
        try:
            fig_curator(out_dir, agg_result)
            docs_assets = root / "docs" / "assets"
            if docs_assets.is_dir():
                shutil.copy2(out_dir / "fig_curator.png", docs_assets / "fig_curator.png")
        except Exception as exc:  # pragma: no cover
            print(f"[curator] figure failed: {exc!r}", flush=True)

    print(f"\n================ ATELIER Step 2a — the Curator "
          f"(mean ± std over {len(records)} seeds) ================")
    print(f"{'arm':<24}{'old 0-4 MSE':>22}{'all 0-5 MSE':>22}{'memory':>10}")
    for arm in agg_result["arms_run"]:
        a = agg_result["aggregates"][arm]
        print(f"{arm:<24}{a['old']['mean']:>10.4f} ± {a['old']['std']:<7.4f}"
              f"{a['all']['mean']:>10.4f} ± {a['all']['std']:<7.4f}"
              f"{a['memory_mb']:>8.2f}MB")
    print("\npaired comparisons (a − b, old-room MSE; negative favours a):")
    for p in agg_result["paired"]:
        print(f"  {p['a']:<24} − {p['b']:<22} "
              f"{p['mean_diff_a_minus_b']:+.4f} ± {p['std_diff']:.4f}  "
              f"a better in {p['a_better_in']}/{p['n']}  p={p['p_value']:.4f}")
    print(f"\ntotal {total:.1f}s   results: {out_dir}")
    print(f"csv: {out_dir / 'summary.csv'}   report: {out_dir / 'report.json'}")


if __name__ == "__main__":
    main()
