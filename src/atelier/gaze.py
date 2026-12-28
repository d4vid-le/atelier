"""Step 11 - Attention after coverage (v1.8): who gets replayed at 0.14 MB?

Step 9 got 31% of the forgetting gap from 80 mixup prototypes (0.14 MB, k-means
medoids, 20 per culture). v1.8 asks whether a better *selector* -- coverage or
active gaze -- can push that tighter at the same bytes, or whether uniform
mixup over k-means medoids is already the control to beat.

All arms replay 64 current + 64 generated (mixup) pairs per batch, 15 epochs
per room, on the 64x64 frozen-canvas studio (TAESD canvas, taught Eye 170k,
plastic Hand 74k), PACS cultures photo (Academy) -> art -> cartoon -> sketch.

  naive                    no replay
  mixup_kmeans_80          20 k-means medoids per culture + mixup
  mixup_herding_80         20 linear-herding representatives per culture + mixup
  mixup_kcenter_80         20 farthest-point coverage medoids per culture + mixup
  mixup_random_80          20 random plates per culture + mixup
  mixup_active_gaze_80     k-means medoids + mixup, but the replay culture is
                           chosen in proportion to the Hand's current error on
                           that culture (active gaze: look where you are worst)

Memory: each prototype pair is 2 x 256 float32 = 2,048 bytes (~0.14 MB for 80).

Seeds: 5 (0-4).
Usage:
    python -m atelier.gaze                  # ~3 min on MPS after TAESD/PACS cached
Outputs: results/gaze/{report.json, summary.csv, fig_gaze.png}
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

from .canvas import (
    EyeCanvas,
    HandAdapter,
    eval_domains,
    load_canvas,
    native_latents,
    _record,
    train_eye_hand,
)
from .cost import PAIR_BYTES, build_prototypes
from .figures import fig_gaze
from .lean import mixup_fn, train_with_replay
from .pacs import ACADEMY_DOMAIN, DOMAINS, ROOM_DOMAINS, load_pacs
from .validate import _seed_all, _summ

DEFAULT_SEEDS = [0, 1, 2, 3, 4]
ACADEMY_EPOCHS = 20
STREAM_EPOCHS = 15
ORACLE_EPOCHS = 15
BATCH = 128
LR = 1e-3
K_TOTAL = 80
PER_DOMAIN = K_TOTAL // 4          # 20 prototypes per culture
DOMS = [ACADEMY_DOMAIN] + ROOM_DOMAINS
OLD = [ACADEMY_DOMAIN, ROOM_DOMAINS[0], ROOM_DOMAINS[1]]

SELECTORS = ["kmeans", "herding", "kcenter", "random"]
ARMS = ["naive", "mixup_random_80", "mixup_kcenter_80", "mixup_herding_80",
        "mixup_kmeans_80", "mixup_active_gaze_80"]
ARM_LABELS = {
    "naive": "Naive · no replay",
    "mixup_random_80": "Random plates + mixup",
    "mixup_kcenter_80": "k-center coverage + mixup",
    "mixup_herding_80": "Herding + mixup",
    "mixup_kmeans_80": "k-means medoids + mixup",
    "mixup_active_gaze_80": "k-means + active gaze + mixup",
}


# --------------------------------------------------------------------------- #
# prototype selectors (20 medoids per culture, 0.14 MB for all four)
# --------------------------------------------------------------------------- #
def select_herding(E: torch.Tensor, L: torch.Tensor, m: int, seed: int):
    """Greedy linear kernel herding: pick plates so their mean matches the culture mean."""
    X = E.flatten(1).double().numpy()
    mu = X.mean(0)
    chosen: list[int] = []
    s = np.zeros_like(mu)
    for t in range(1, m + 1):
        scores = X @ (t * mu - s)
        if chosen:
            scores[chosen] = -np.inf
        i = int(np.argmax(scores))
        chosen.append(i)
        s += X[i]
    idx = torch.tensor(chosen, dtype=torch.long)
    return E[idx].clone(), L[idx].clone()


def select_kcenter(E: torch.Tensor, L: torch.Tensor, m: int, seed: int):
    """Greedy farthest-point coverage: start at the plate nearest the centroid, then add extremes."""
    X = E.flatten(1).numpy().astype(np.float32)
    mu = X.mean(0)
    first = int(np.argmin(((X - mu) ** 2).sum(1)))
    chosen = [first]
    min_d = ((X - X[first]) ** 2).sum(1)
    for _ in range(m - 1):
        nxt = int(np.argmax(min_d))
        chosen.append(nxt)
        min_d = np.minimum(min_d, ((X - X[nxt]) ** 2).sum(1))
    idx = torch.tensor(chosen, dtype=torch.long)
    return E[idx].clone(), L[idx].clone()


def select_random(E: torch.Tensor, L: torch.Tensor, m: int, seed: int):
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(E.shape[0], size=min(m, E.shape[0]), replace=False))
    idx = torch.from_numpy(idx, )
    idx = idx.to(torch.long)
    return E[idx].clone(), L[idx].clone()


def select_protos(E: torch.Tensor, L: torch.Tensor, selector: str, m: int, seed: int):
    if selector == "kmeans":
        return build_prototypes(E, L, m, seed)
    if selector == "herding":
        return select_herding(E, L, m, seed)
    if selector == "kcenter":
        return select_kcenter(E, L, m, seed)
    if selector == "random":
        return select_random(E, L, m, seed)
    raise ValueError(selector)


# --------------------------------------------------------------------------- #
# weighted mixup for active gaze
# --------------------------------------------------------------------------- #
def mixup_fn_weighted(dom_E: list[torch.Tensor], dom_L: list[torch.Tensor], probs_fn):
    """Like mixup_fn, but the replay culture is drawn from probs_fn()."""
    def fn(gen: torch.Generator, m: int):
        nd = len(dom_E)
        sizes = [e.shape[0] for e in dom_E]
        probs = probs_fn().detach().cpu().clamp_min(1e-6)
        probs = probs / probs.sum()
        dsel = torch.multinomial(probs, m, replacement=True, generator=gen)
        re_ = torch.empty((m,) + tuple(dom_E[0].shape[1:]))
        rl_ = torch.empty((m,) + tuple(dom_L[0].shape[1:]))
        for d in range(nd):
            mask = dsel == d
            k = int(mask.sum())
            if k == 0:
                continue
            i = torch.randint(0, sizes[d], (k,), generator=gen)
            j = torch.randint(0, sizes[d], (k,), generator=gen)
            lam = torch.rand(k, 1, 1, 1, generator=gen)
            re_[mask] = lam * dom_E[d][i] + (1.0 - lam) * dom_E[d][j]
            rl_[mask] = lam * dom_L[d][i] + (1.0 - lam) * dom_L[d][j]
        return re_, rl_
    return fn


# --------------------------------------------------------------------------- #
# one seed
# --------------------------------------------------------------------------- #
def run_seed(seed: int, pacs: dict, L_train: dict, ae, device, log=print) -> dict:
    t_seed = time.time()
    _seed_all(seed)
    train, test = pacs["train"], pacs["test"]
    rec: dict = {"seed": seed, "arms": {}, "proto_counts": {}, "seconds": {}}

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
    base_state = {k: v.detach().clone() for k, v in hand.state_dict().items()}
    rec["seconds"]["academy"] = time.time() - t0

    def reset_hand():
        hand.load_state_dict({k: v.to(device) for k, v in base_state.items()})
        hand.eval()

    def eval_now():
        return eval_domains(ae, hand, E_test, test, device)

    # ---- naive -------------------------------------------------------------
    t0 = time.time()
    hist = [init_eval]
    for i, dom in enumerate(ROOM_DOMAINS):
        train_with_replay(eye, hand, E_train[dom], L_train[dom], None,
                          epochs=STREAM_EPOCHS, batch=BATCH, lr=LR,
                          seed=1000 + seed * 100 + i, device=device)
        hist.append(eval_now())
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
    train_with_replay(eye, hand, all_E, all_L, None, epochs=ORACLE_EPOCHS,
                      batch=BATCH, lr=LR, seed=5000 + seed, device=device)
    rec["arms"]["joint_oracle"] = _record(eval_now())
    rec["seconds"]["joint_oracle"] = time.time() - t0

    # ---- prototype sets per selector (20 per culture) -----------------------
    protos: dict[str, dict] = {sel: {} for sel in SELECTORS}
    for sel in SELECTORS:
        for di, dom in enumerate(DOMS):
            protos[sel][dom] = select_protos(
                E_train[dom], L_train[dom], sel, PER_DOMAIN,
                seed=seed * 10000 + 80 * 10 + di + (0 if sel == "kmeans" else 777),
            )

    def stream_with(sel: str, active_gaze: bool = False):
        reset_hand()
        p = protos[sel]
        dom_E, dom_L = [], []

        def run_room(i, dom, fn_factory):
            # grow the seen-prototype pool, then train the room
            dom_E_local = [p[d][0] for d in DOMS[: i + 2]]
            dom_L_local = [p[d][1] for d in DOMS[: i + 2]]
            train_with_replay(eye, hand, E_train[dom], L_train[dom],
                              fn_factory(dom_E_local, dom_L_local),
                              epochs=STREAM_EPOCHS, batch=BATCH, lr=LR,
                              seed=1000 + seed * 100 + i, device=device)

        if not active_gaze:
            for i, dom in enumerate(ROOM_DOMAINS):
                run_room(i, dom, lambda dE, dL: mixup_fn(dE, dL))
        else:
            for i, dom in enumerate(ROOM_DOMAINS):
                seen_doms = DOMS[: i + 2]

                def probs_fn(seen_doms=seen_doms):
                    with torch.no_grad():
                        errs = torch.stack([
                            ((hand(protos[sel][d][0].to(device)) -
                              protos[sel][d][1].to(device)) ** 2).mean()
                            for d in seen_doms
                        ])
                    tau = float(errs.mean().clamp_min(1e-8)) * 0.5
                    return torch.softmax((errs - errs.mean()) / tau, dim=0)

                run_room(i, dom, lambda dE, dL, pf=probs_fn: mixup_fn_weighted(dE, dL, pf))
        return eval_now()

    # ---- selector arms (K = 80 total, same bytes each) ----------------------
    for sel in SELECTORS:
        arm = f"mixup_{sel}_80"
        t0 = time.time()
        rec["arms"][arm] = _record(stream_with(sel))
        rec["seconds"][arm] = time.time() - t0
        rec["proto_counts"][arm] = int(sum(protos[sel][d][0].shape[0] for d in DOMS))

    # ---- active gaze (k-means prototypes, error-weighted replay culture) ----
    t0 = time.time()
    rec["arms"]["mixup_active_gaze_80"] = _record(stream_with("kmeans", active_gaze=True))
    rec["seconds"]["mixup_active_gaze_80"] = time.time() - t0
    rec["proto_counts"]["mixup_active_gaze_80"] = rec["proto_counts"]["mixup_kmeans_80"]

    rec["seconds"]["seed_total"] = time.time() - t_seed
    floor_old = rec["arms"]["when_learned"]["old_mean"]
    naive_old = rec["arms"]["naive"]["old_mean"]
    gap = naive_old - floor_old
    rec["derived"] = {"forgetting_factor_naive": naive_old / floor_old if floor_old > 0 else float("nan")}
    for arm in ARMS:
        if arm == "naive":
            continue
        rec["derived"][f"{arm}_gap_avoided"] = (
            (naive_old - rec["arms"][arm]["old_mean"]) / gap if gap > 0 else float("nan")
        )
    log(f"  [seed {seed}] naive={rec['arms']['naive']['old_mean']:.4f} " +
        " ".join(f"{a.replace('mixup_', '').replace('_80', '')}={rec['arms'][a]['old_mean']:.4f}"
                 for a in ARMS if a != "naive") +
        f"  ({rec['seconds']['seed_total']:.1f}s)")
    return rec


# --------------------------------------------------------------------------- #
# aggregation / output
# --------------------------------------------------------------------------- #
def aggregate(records: list[dict]) -> dict:
    arms = {}
    for arm in ARMS + ["when_learned", "joint_oracle"]:
        mem = 0.0
        if arm in records[0]["proto_counts"]:
            mem = float(np.mean([r["proto_counts"][arm] for r in records])) * PAIR_BYTES
        arms[arm] = {
            "old": _summ([r["arms"][arm]["old_mean"] for r in records]),
            "all": _summ([r["arms"][arm]["all_mean"] for r in records]),
            "memory_bytes": mem,
        }
    derived = {k: _summ([r["derived"][k] for r in records])
               for k in sorted(records[0]["derived"])}
    return {
        "config": {"seeds": [r["seed"] for r in records], "k_total": K_TOTAL,
                   "per_domain": PER_DOMAIN, "pair_bytes": PAIR_BYTES,
                   "budget_bytes": K_TOTAL * PAIR_BYTES},
        "arms": arms, "derived": derived,
    }


def write_csv(path: Path, agg: dict) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "memory_mb", "old_mean_mse", "old_std", "all_mean_mse", "all_std"])
        for arm in ARMS + ["when_learned", "joint_oracle"]:
            a = agg["arms"][arm]
            w.writerow([arm, f"{a['memory_bytes']/1e6:.4f}", f"{a['old']['mean']:.6f}",
                        f"{a['old']['std']:.6f}", f"{a['all']['mean']:.6f}",
                        f"{a['all']['std']:.6f}"])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="ATELIER step 11 - Attention after coverage (v1.8)")
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"])
    ap.add_argument("--data", default="data/pacs")
    ap.add_argument("--results", default="results/gaze")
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
    print(f"[gaze] device={device} seeds={args.seeds}", flush=True)

    pacs = load_pacs(root / args.data)
    ae = load_canvas(device)
    t0 = time.time()
    L_train = {d: native_latents(ae, pacs["train"][d], device) for d in DOMAINS}
    print(f"[gaze] teacher latents in {time.time() - t0:.1f}s", flush=True)

    t0 = time.time()
    records = []
    for i, seed in enumerate(args.seeds, 1):
        print(f"[gaze] seed {seed} ({i}/{len(args.seeds)})", flush=True)
        records.append(run_seed(seed, pacs, L_train, ae, device))
    total = time.time() - t0

    agg = aggregate(records)
    report = {
        "project": "ATELIER", "stage": "step 11 - attention after coverage (v1.8)",
        "device": str(device), "total_seconds": total, **agg, "per_seed": records,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=float) + "\n")
    write_csv(out_dir / "summary.csv", agg)
    if not args.no_fig:
        try:
            fig_gaze(out_dir, report)
            docs_assets = root / "docs" / "assets"
            if docs_assets.is_dir():
                shutil.copy2(out_dir / "fig_gaze.png", docs_assets / "fig_gaze.png")
        except Exception as exc:  # pragma: no cover
            print(f"[gaze] figure failed: {exc!r}", flush=True)

    print(f"\n================ ATELIER Step 11 — Attention after coverage (v1.8) "
          f"(mean ± std over {len(records)} seeds, 0.14 MB budget) ================")
    for arm in ["when_learned", "joint_oracle"] + ARMS:
        a = agg["arms"][arm]
        print(f"  {arm:<24}{a['old']['mean']:.4f} ± {a['old']['std']:.4f}   "
              f"all {a['all']['mean']:.4f} ± {a['all']['std']:.4f}")
    print("\nderived:")
    for k, s in agg["derived"].items():
        print(f"  {k:<38}{s['mean']:.4f} ± {s['std']:.4f}")
    print(f"\ntotal {total:.1f}s   results: {out_dir}")


if __name__ == "__main__":
    main()
