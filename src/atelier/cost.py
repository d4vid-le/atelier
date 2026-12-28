"""Step 7 - the Cost of Memory (v1.4): retention per byte on the frozen canvas.

Step 6 made forgetting small (naive 1.27x) with a frozen TAESD canvas, a taught
Eye (170k) and a 74k-param Hand. v1.4 asks the cost question: how little memory
does retention actually need, and does curation matter at equal bytes?

Memory variants (all replayed interleaved into the Hand, same schedule):
  reservoir_K      K random seen plates, stored as (Eye latent, canvas target) pairs
                   2,048 bytes each - K in {50, 150, 500, 1,500}
  prototypes_K     K k-means prototype medoids per culture (balanced), same
                   latent-pair format, ~2 KB each - K in {32, 100, 320}
  archive_raw      every seen plate as uint8 RGB (12,288 bytes each, 98.2 MB)
  naive            no memory at all

Plus recovery from the naive final Hand using only 320 prototypes (0.66 MB),
compared with the raw-archive recovery of Step 6 (95.2%).

Usage:
    python -m atelier.cost                # 5 seeds, ~4 min after TAESD/PACS cached
Outputs: results/cost/{report.json, summary.csv, fig_cost.png}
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
from scipy.cluster.vq import kmeans2

from .canvas import (
    EyeCanvas,
    HandAdapter,
    eval_domains,
    load_canvas,
    native_latents,
    _record,
    train_eye_hand,
    train_hand,
)
from .figures import fig_cost
from .pacs import (
    ACADEMY_DOMAIN,
    DOMAINS,
    ROOM_DOMAINS,
    load_pacs,
)
from .validate import _seed_all, _summ

DEFAULT_SEEDS = [0, 1, 2, 3, 4]
ACADEMY_EPOCHS = 20
STREAM_EPOCHS = 15
ORACLE_EPOCHS = 15
BATCH = 128
LR = 1e-3
RECOVERY_PASSES = 6
RECOVERY_PER_PERIOD = 300
RECOVERY_USES = "prototypes_320"

OLD = [ACADEMY_DOMAIN, ROOM_DOMAINS[0], ROOM_DOMAINS[1]]
RESERVOIR_KS = [50, 150, 500, 1500]
PROTOTYPE_KS = [32, 100, 320]

RAW_BYTES_PER_PLATE = 64 * 64 * 3           # uint8 RGB
PAIR_BYTES = 2 * 4 * 8 * 8 * 4              # E + L latents, float32
ARCHIVE_BYTES = 7993 * RAW_BYTES_PER_PLATE  # every seen train plate, raw

ARMS = ["naive", "reservoir_50", "reservoir_150", "reservoir_500", "reservoir_1500",
        "prototypes_32", "prototypes_100", "prototypes_320", "archive_raw",
        "recovery_prototypes", "joint_oracle", "when_learned"]

ARM_META = {
    "when_learned": {"label": "When learned (floor)", "memory_bytes": 0, "family": "ref"},
    "joint_oracle": {"label": "Joint oracle (all 4 at once)", "memory_bytes": 0, "family": "ref"},
    "naive": {"label": "Naive sequential (no memory)", "memory_bytes": 0, "family": "naive"},
    **{f"reservoir_{k}": {"label": f"Reservoir · {k}", "memory_bytes": k * PAIR_BYTES,
                          "family": "reservoir"} for k in RESERVOIR_KS},
    **{f"prototypes_{k}": {"label": f"Prototypes · {k}", "memory_bytes": k * PAIR_BYTES,
                           "family": "prototypes"} for k in PROTOTYPE_KS},
    "archive_raw": {"label": "Archive · all seen raw", "memory_bytes": ARCHIVE_BYTES,
                    "family": "archive"},
    "recovery_prototypes": {"label": "Recovery · prototypes · 320",
                            "memory_bytes": 320 * PAIR_BYTES, "family": "prototypes"},
}


# --------------------------------------------------------------------------- #
# prototypes
# --------------------------------------------------------------------------- #
def build_prototypes(E: torch.Tensor, L: torch.Tensor, m: int, seed: int):
    """k-means medoids in Eye-latent space: m real (E, L) pairs per culture.

    Each prototype is an actual plate's (Eye latent, canvas target) pair, chosen
    as the plate nearest to one of m k-means centroids of that culture.
    """
    X = E.flatten(1).numpy().astype(np.float64)
    m = min(m, X.shape[0])
    centroids, _ = kmeans2(X, m, iter=8, minit="++", seed=int(seed))
    chosen = []
    for c in centroids:
        if not np.isfinite(c).all():
            continue
        d = ((X - c) ** 2).sum(1)
        chosen.append(int(np.argmin(d)))
    chosen = sorted(set(chosen))
    idx = torch.tensor(chosen, dtype=torch.long)
    return E[idx].clone(), L[idx].clone()


# --------------------------------------------------------------------------- #
# one seed
# --------------------------------------------------------------------------- #
def run_seed(seed: int, pacs: dict, L_train: dict, ae, device, log=print) -> dict:
    t_seed = time.time()
    _seed_all(seed)
    train = pacs["train"]
    test = pacs["test"]
    rec: dict = {"seed": seed, "arms": {}, "seconds": {}}

    # ---- Academy -----------------------------------------------------------
    t0 = time.time()
    eye = EyeCanvas().to(device)
    hand = HandAdapter().to(device)
    train_eye_hand(eye, hand, train[ACADEMY_DOMAIN], L_train[ACADEMY_DOMAIN],
                   epochs=ACADEMY_EPOCHS, batch=BATCH, lr=LR, seed=100 + seed, device=device)
    for p in eye.parameters():
        p.requires_grad_(False)
    eye.eval()
    E_train = {d: eye(train[d].to(device)).cpu() for d in DOMAINS}
    E_test = {d: eye(test[d].to(device)).cpu() for d in DOMAINS}
    init_eval = eval_domains(ae, hand, E_test, test, device)
    base_hand_state = {k: v.detach().clone() for k, v in hand.state_dict().items()}
    rec["seconds"]["academy"] = time.time() - t0
    log(f"  [seed {seed}] academy {rec['seconds']['academy']:.1f}s  "
        f"photo={init_eval[ACADEMY_DOMAIN]:.4f}")

    def reset_hand():
        hand.load_state_dict({k: v.to(device) for k, v in base_hand_state.items()})
        hand.eval()

    def eval_now():
        return eval_domains(ae, hand, E_test, test, device)

    # ---- naive -------------------------------------------------------------
    reset_hand()
    t0 = time.time()
    hist = [init_eval]
    for i, dom in enumerate(ROOM_DOMAINS):
        train_hand(eye, hand, E_train[dom], L_train[dom], epochs=STREAM_EPOCHS,
                   batch=BATCH, lr=LR, seed=1000 + seed * 100 + i, device=device)
        hist.append(eval_now())
    naive_state = {k: v.detach().clone() for k, v in hand.state_dict().items()}
    when_learned = {ACADEMY_DOMAIN: init_eval[ACADEMY_DOMAIN],
                    **{dom: hist[i + 1][dom] for i, dom in enumerate(ROOM_DOMAINS)}}
    rec["arms"]["naive"] = _record(hist[-1])
    rec["arms"]["when_learned"] = _record(when_learned)
    rec["seconds"]["naive"] = time.time() - t0

    # ---- joint oracle ------------------------------------------------------
    reset_hand()
    t0 = time.time()
    all_E = torch.cat([E_train[d] for d in DOMAINS], dim=0)
    all_L = torch.cat([L_train[d] for d in DOMAINS], dim=0)
    train_hand(eye, hand, all_E, all_L, epochs=ORACLE_EPOCHS, batch=BATCH, lr=LR,
               seed=5000 + seed, device=device)
    rec["arms"]["joint_oracle"] = _record(eval_now())
    rec["seconds"]["joint_oracle"] = time.time() - t0

    # ---- reservoir_K: random seen latent pairs -----------------------------
    for k in RESERVOIR_KS:
        reset_hand()
        rng = np.random.default_rng(7100 + seed + k)
        seen_E = E_train[ACADEMY_DOMAIN].clone()
        seen_L = L_train[ACADEMY_DOMAIN].clone()
        t0 = time.time()
        for i, dom in enumerate(ROOM_DOMAINS):
            seen_E = torch.cat([seen_E, E_train[dom]], dim=0)
            seen_L = torch.cat([seen_L, L_train[dom]], dim=0)
            kk = min(k, seen_E.shape[0])
            sel = np.sort(rng.choice(seen_E.shape[0], size=kk, replace=False))
            train_hand(eye, hand, E_train[dom], L_train[dom], epochs=STREAM_EPOCHS,
                       batch=BATCH, lr=LR, seed=1000 + seed * 100 + i, device=device,
                       replay_E=seen_E[sel], replay_L=seen_L[sel])
        rec["arms"][f"reservoir_{k}"] = _record(eval_now())
        rec["seconds"][f"reservoir_{k}"] = time.time() - t0

    # ---- prototypes_K: k-means medoids per culture, appended as seen --------
    # Compute each culture's prototypes once per K (quota = K // 4 per culture).
    proto_E = {k: {} for k in PROTOTYPE_KS}
    proto_L = {k: {} for k in PROTOTYPE_KS}
    for k in PROTOTYPE_KS:
        m = max(1, k // len(DOMAINS))
        for di, dom in enumerate([ACADEMY_DOMAIN] + ROOM_DOMAINS):
            pe, pl = build_prototypes(E_train[dom], L_train[dom], m,
                                      seed=seed * 1000 + k * 10 + di)
            proto_E[k][dom] = pe
            proto_L[k][dom] = pl

    for k in PROTOTYPE_KS:
        reset_hand()
        t0 = time.time()
        pool_E = proto_E[k][ACADEMY_DOMAIN].clone()
        pool_L = proto_L[k][ACADEMY_DOMAIN].clone()
        for i, dom in enumerate(ROOM_DOMAINS):
            pool_E = torch.cat([pool_E, proto_E[k][dom]], dim=0)
            pool_L = torch.cat([pool_L, proto_L[k][dom]], dim=0)
            train_hand(eye, hand, E_train[dom], L_train[dom], epochs=STREAM_EPOCHS,
                       batch=BATCH, lr=LR, seed=1000 + seed * 100 + i, device=device,
                       replay_E=pool_E, replay_L=pool_L)
        rec["arms"][f"prototypes_{k}"] = _record(eval_now())
        rec["seconds"][f"prototypes_{k}"] = time.time() - t0

    # ---- archive_raw: all seen, raw-storage accounting ---------------------
    reset_hand()
    t0 = time.time()
    seen_E = E_train[ACADEMY_DOMAIN].clone()
    seen_L = L_train[ACADEMY_DOMAIN].clone()
    for i, dom in enumerate(ROOM_DOMAINS):
        seen_E = torch.cat([seen_E, E_train[dom]], dim=0)
        seen_L = torch.cat([seen_L, L_train[dom]], dim=0)
        train_hand(eye, hand, E_train[dom], L_train[dom], epochs=STREAM_EPOCHS,
                   batch=BATCH, lr=LR, seed=1000 + seed * 100 + i, device=device,
                   replay_E=seen_E, replay_L=seen_L)
    rec["arms"]["archive_raw"] = _record(eval_now())
    rec["seconds"]["archive_raw"] = time.time() - t0

    # ---- recovery from naive using only prototypes (K = 320, 0.66 MB) ------
    reset_hand()
    hand.load_state_dict({k: v.to(device) for k, v in naive_state.items()})
    hand.eval()
    t0 = time.time()
    k_rec = PROTOTYPE_KS[-1]
    rec_E = torch.cat([proto_E[k_rec][d] for d in [ACADEMY_DOMAIN] + ROOM_DOMAINS], dim=0)
    rec_L = torch.cat([proto_L[k_rec][d] for d in [ACADEMY_DOMAIN] + ROOM_DOMAINS], dim=0)
    n_proto = rec_E.shape[0]
    curve = [_record(eval_now())]
    for k in range(RECOVERY_PASSES):
        rng_k = np.random.default_rng(4000 + seed * 100 + k)
        kk = RECOVERY_PER_PERIOD * len(DOMAINS)
        idx = torch.from_numpy(rng_k.integers(0, n_proto, size=kk))
        train_hand(eye, hand, rec_E[idx], rec_L[idx], epochs=1, batch=BATCH, lr=LR,
                   seed=3000 + seed * 100 + k, device=device)
        curve.append(_record(eval_now()))
    rec["arms"]["recovery_prototypes"] = curve[-1]
    rec["recovery_curve"] = curve
    rec["seconds"]["recovery_prototypes"] = time.time() - t0

    # ---- derived gap metrics ------------------------------------------------
    floor_old = rec["arms"]["when_learned"]["old_mean"]
    naive_old = rec["arms"]["naive"]["old_mean"]
    gap = naive_old - floor_old
    d = {"forgetting_factor_naive": naive_old / floor_old if floor_old > 0 else float("nan")}
    for arm in ARMS:
        if arm in ("when_learned", "joint_oracle", "naive"):
            continue
        d[f"{arm}_gap_avoided_or_closed"] = (
            (naive_old - rec["arms"][arm]["old_mean"]) / gap if gap > 0 else float("nan")
        )
    d["recovery_pass1_gap_closed"] = (
        (naive_old - curve[1]["old_mean"]) / gap if gap > 0 else float("nan")
    )
    d["recovery_final_gap_closed"] = (
        (naive_old - curve[-1]["old_mean"]) / gap if gap > 0 else float("nan")
    )
    rec["derived"] = d
    rec["recovery_gap_curve"] = [
        (naive_old - c["old_mean"]) / gap if gap > 0 else float("nan") for c in curve
    ]
    rec["seconds"]["seed_total"] = time.time() - t_seed
    log(f"  [seed {seed}] naive={rec['arms']['naive']['old_mean']:.4f} "
        f"archive={rec['arms']['archive_raw']['old_mean']:.4f} "
        f"res1500={rec['arms']['reservoir_1500']['old_mean']:.4f} "
        f"proto320={rec['arms']['prototypes_320']['old_mean']:.4f} "
        f"recov={rec['arms']['recovery_prototypes']['old_mean']:.4f} "
        f"({rec['seconds']['seed_total']:.1f}s)")
    return rec


# --------------------------------------------------------------------------- #
# aggregation / output
# --------------------------------------------------------------------------- #
def aggregate(records: list[dict]) -> dict:
    arms = {}
    for arm in ARMS:
        arms[arm] = {
            "old": _summ([r["arms"][arm]["old_mean"] for r in records]),
            "all": _summ([r["arms"][arm]["all_mean"] for r in records]),
            "per_domain": {d: _summ([r["arms"][arm]["per_domain"][d] for r in records])
                           for d in DOMAINS},
            **ARM_META[arm],
        }
    rec_curve = [
        {"old": _summ([r["recovery_curve"][i]["old_mean"] for r in records]),
         "all": _summ([r["recovery_curve"][i]["all_mean"] for r in records])}
        for i in range(RECOVERY_PASSES + 1)
    ]
    derived = {k: _summ([r["derived"][k] for r in records])
               for k in sorted(records[0]["derived"])}
    gap_curve = [
        _summ([r["recovery_gap_curve"][i] for r in records])
        for i in range(RECOVERY_PASSES + 1)
    ]
    return {
        "config": {"seeds": [r["seed"] for r in records], "domains": DOMAINS,
                   "academy_domain": ACADEMY_DOMAIN, "rooms": ROOM_DOMAINS,
                   "reservoir_ks": RESERVOIR_KS, "prototype_ks": PROTOTYPE_KS,
                   "raw_bytes_per_plate": RAW_BYTES_PER_PLATE, "pair_bytes": PAIR_BYTES,
                   "archive_bytes": ARCHIVE_BYTES,
                   "recovery_uses": RECOVERY_USES},
        "arms": arms, "recovery_curve": rec_curve,
        "recovery_gap_curve": gap_curve, "derived": derived,
    }


def write_csv(path: Path, agg: dict) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["section", "arm_or_key", "memory_bytes", "old_mean_mse", "old_std",
                    "all_mean_mse", "all_std"])
        for arm, a in agg["arms"].items():
            w.writerow(["arm", arm, a["memory_bytes"], f"{a['old']['mean']:.6f}",
                        f"{a['old']['std']:.6f}", f"{a['all']['mean']:.6f}",
                        f"{a['all']['std']:.6f}"])
        for i, c in enumerate(agg["recovery_curve"]):
            w.writerow(["recovery_prototypes_pass", i, "", f"{c['old']['mean']:.6f}",
                        f"{c['old']['std']:.6f}", "", ""])
        for k, s in agg["derived"].items():
            w.writerow(["derived", k, "", f"{s['mean']:.6f}", f"{s['std']:.6f}", "", ""])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="ATELIER step 7 - the Cost of Memory (v1.4)")
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"])
    ap.add_argument("--data", default="data/pacs")
    ap.add_argument("--results", default="results/cost")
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
    print(f"[cost] device={device} seeds={args.seeds}", flush=True)

    pacs = load_pacs(root / args.data)
    ae = load_canvas(device)
    t0 = time.time()
    L_train = {d: native_latents(ae, pacs["train"][d], device) for d in DOMAINS}
    print(f"[cost] teacher latents in {time.time() - t0:.1f}s", flush=True)

    t0 = time.time()
    records = []
    for i, seed in enumerate(args.seeds, 1):
        print(f"[cost] seed {seed} ({i}/{len(args.seeds)})", flush=True)
        records.append(run_seed(seed, pacs, L_train, ae, device))
    total = time.time() - t0

    agg = aggregate(records)
    report = {
        "project": "ATELIER", "stage": "step 7 - the Cost of Memory (v1.4)",
        "device": str(device), "total_seconds": total, **agg, "per_seed": records,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=float) + "\n")
    write_csv(out_dir / "summary.csv", agg)
    if not args.no_fig:
        try:
            fig_cost(out_dir, report)
            docs_assets = root / "docs" / "assets"
            if docs_assets.is_dir():
                shutil.copy2(out_dir / "fig_cost.png", docs_assets / "fig_cost.png")
        except Exception as exc:  # pragma: no cover
            print(f"[cost] figure failed: {exc!r}", flush=True)

    print(f"\n================ ATELIER Step 7 — the Cost of Memory (v1.4) "
          f"(mean ± std over {len(records)} seeds) ================")
    print(f"{'arm':<22}{'memory':>12}{'old MSE':>20}{'all MSE':>20}")
    for arm in ARMS:
        a = agg["arms"][arm]
        mem = a["memory_bytes"] / 1e6
        mem_s = f"{mem:.2f} MB" if a["memory_bytes"] > 0 else "—"
        print(f"{arm:<22}{mem_s:>12}{a['old']['mean']:>10.4f} ± {a['old']['std']:<7.4f}"
              f"{a['all']['mean']:>10.4f} ± {a['all']['std']:<7.4f}")
    print("\nderived:")
    for k, s in agg["derived"].items():
        print(f"  {k:<40}{s['mean']:.4f} ± {s['std']:.4f}")
    print(f"\ntotal {total:.1f}s   results: {out_dir}")


if __name__ == "__main__":
    main()
