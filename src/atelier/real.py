"""Step 5 - the Real Studio (v1.2): real visual cultures at 64x64 RGB.

Leaves synthetic Fashion-MNIST conventions behind for PACS: real photographs
(photo), real paintings (art_painting), real cartoons (cartoon) and real
sketches (sketch) - 9,991 RGB images, resized to 64x64.

  Academy   : photo (1,337 train plates)
  Rooms     : art_painting -> cartoon -> sketch   (a stream of visual cultures)
  Model     : Studio64 - Eye64 (1.89M, frozen) + Renderer64 (1.75M, plastic),
              latent 192
  Arms      : naive, reservoir_2000 (interleaved, compute-matched),
              archive (all seen, interleaved), joint_oracle, recovery (from naive)
  v1.1 test : completion Hand on held-out plates (never in the archive) from
              64x64 cues: 16x16 hole, 32x32 hole, lower half missing.

Usage:
    python -m atelier.real               # 5 seeds, ~6 min on MPS (PACS ~191 MB once)
    python -m atelier.real --seeds 0
Outputs: results/real/{report.json, summary.csv, fig_real.png}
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
from .engine import clone_hand, evaluate_periods, train_academy, train_schema
from .figures import fig_real
from .pacs import (
    ACADEMY_DOMAIN,
    CUE_NAMES,
    DOMAINS,
    ROOM_DOMAINS,
    CompletionHand64,
    Studio64,
    corrupt_plates_64,
    cue_mask,
    load_pacs,
    make_cue,
)
from .protocol import encode_plates
from .validate import (
    _seed_all,
    _summ,
    _train_reservoir_mixed,
)

DEFAULT_SEEDS = [0, 1, 2, 3, 4]
ACADEMY_EPOCHS = 20
STREAM_EPOCHS = 8
ORACLE_EPOCHS = 8
LR = 1e-3
BATCH = 128
RESERVOIR = 2000
RECOVERY_PASSES = 6
RECOVERY_PER_PERIOD = 300
MLP_STEPS = 3000
MLP_BATCH = 256
MLP_HIDDEN = 512

OLD = [ACADEMY_DOMAIN, ROOM_DOMAINS[0], ROOM_DOMAINS[1]]   # photo, art_painting, cartoon
ARMS = ["when_learned", "joint_oracle", "archive", "reservoir_2000", "naive",
        "recovery_random"]


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _mean_dict(errs: dict, keys) -> float:
    return float(np.mean([errs[k] for k in keys]))


def _record(errs: dict) -> dict:
    return {
        "old_mean": _mean_dict(errs, OLD),
        "all_mean": _mean_dict(errs, DOMAINS),
        "per_domain": {d: float(errs[d]) for d in DOMAINS},
    }


def _train_completion64(eye, arch: torch.Tensor, Z: torch.Tensor, mu: torch.Tensor,
                        sd: torch.Tensor, *, seed: int, device) -> CompletionHand64:
    """Train the completion Hand on archive corruptions (normalized latent space)."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = CompletionHand64(hidden=MLP_HIDDEN).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    arch_dev = arch.to(device)
    Zn_dev = ((Z - mu) / sd).to(device)
    mu_d, sd_d = mu.to(device), sd.to(device)
    n = arch.shape[0]
    for _ in range(MLP_STEPS):
        idx = torch.randint(0, n, (MLP_BATCH,), generator=gen)
        xb = arch_dev[idx.to(device)]
        cb = corrupt_plates_64(xb.cpu(), gen).to(device)
        with torch.no_grad():
            zc = (eye(cb) - mu_d) / sd_d
        pred = model(zc)
        loss = F.mse_loss(pred, Zn_dev[idx.to(device)])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    model.eval()
    return model


def _masked_pixel_nn64(cues: torch.Tensor, arch: torch.Tensor, mask: torch.Tensor,
                       device, block: int = 256) -> torch.Tensor:
    """Nearest archived plate by MSE on the visible pixels (64x64 RGB)."""
    vis = (mask[0].reshape(-1) > 0).cpu()
    q = cues.reshape(cues.shape[0], -1)[:, vis].to(device).float()
    a = arch.reshape(arch.shape[0], -1)[:, vis].to(device).float()
    an = (a * a).sum(1).unsqueeze(0)
    out = []
    for i in range(0, q.shape[0], block):
        qb = q[i:i + block]
        d = (qb * qb).sum(1, keepdim=True) + an - 2.0 * (qb @ a.T)
        out.append(d.argmin(1).cpu())
    return torch.cat(out)


# --------------------------------------------------------------------------- #
# one seed
# --------------------------------------------------------------------------- #
def run_seed(seed: int, pacs: dict, device, log=print) -> dict:
    t_seed = time.time()
    _seed_all(seed)
    train = pacs["train"]
    test = {d: pacs["test"][d].to(device) for d in DOMAINS}
    rec: dict = {"seed": seed, "arms": {}, "seconds": {}}

    # ---- Academy on photographs --------------------------------------------
    t0 = time.time()
    studio = Studio64().to(device)
    train_academy(
        studio, train[ACADEMY_DOMAIN], epochs=ACADEMY_EPOCHS,
        batch_size=BATCH, lr=LR, seed=100 + seed, device=device,
    )
    eye = studio.eye.eval()
    eye.requires_grad_(False)
    base_hand = studio.hand.eval()
    init_eval = evaluate_periods(eye, base_hand, test)
    rec["seconds"]["academy"] = time.time() - t0
    log(f"  [seed {seed}] academy {rec['seconds']['academy']:.1f}s  "
        f"photo test MSE={init_eval[ACADEMY_DOMAIN]:.4f}")

    # ---- naive stream: art_painting -> cartoon -> sketch -------------------
    t0 = time.time()
    hand = clone_hand(base_hand).to(device)
    hist = [init_eval]
    for i, dom in enumerate(ROOM_DOMAINS):
        train_schema(
            eye, hand, train[dom], epochs=STREAM_EPOCHS, batch_size=BATCH,
            lr=LR, seed=1000 + seed * 100 + i, device=device,
        )
        hist.append(evaluate_periods(eye, hand, test))
        log(f"  [seed {seed}] naive room {dom:<13} learned: own={hist[-1][dom]:.4f}  "
            f"photo={hist[-1][ACADEMY_DOMAIN]:.4f}")
    naive_state = {k: v.detach().clone() for k, v in hand.state_dict().items()}
    when_learned = {ACADEMY_DOMAIN: init_eval[ACADEMY_DOMAIN],
                    **{dom: hist[i + 1][dom] for i, dom in enumerate(ROOM_DOMAINS)}}
    rec["arms"]["naive"] = _record(hist[-1])
    rec["arms"]["when_learned"] = _record(when_learned)
    rec["naive_history"] = [_record(h) for h in hist]
    rec["seconds"]["naive"] = time.time() - t0
    log(f"  [seed {seed}] naive {rec['seconds']['naive']:.1f}s  "
        f"old={rec['arms']['naive']['old_mean']:.4f}")

    # ---- reservoir 2,000: interleaved, compute-matched ----------------------
    t0 = time.time()
    rng = np.random.default_rng(7100 + seed)
    hand_r = clone_hand(base_hand).to(device)
    seen = train[ACADEMY_DOMAIN].clone()
    hist_r = [init_eval]
    for i, dom in enumerate(ROOM_DOMAINS):
        seen = torch.cat([seen, train[dom]], dim=0)
        sel = np.sort(rng.choice(seen.shape[0], size=RESERVOIR, replace=False))
        buf = seen[torch.from_numpy(sel)].clone()
        _train_reservoir_mixed(
            eye, hand_r, train[dom], buf, epochs=STREAM_EPOCHS, batch_size=BATCH,
            lr=LR, seed=1000 + seed * 100 + i, device=device,
        )
        hist_r.append(evaluate_periods(eye, hand_r, test))
    rec["arms"]["reservoir_2000"] = _record(hist_r[-1])
    rec["seconds"]["reservoir_2000"] = time.time() - t0
    log(f"  [seed {seed}] reservoir_2000 {rec['seconds']['reservoir_2000']:.1f}s  "
        f"old={rec['arms']['reservoir_2000']['old_mean']:.4f}")

    # ---- archive: every seen plate, interleaved ----------------------------
    t0 = time.time()
    hand_a = clone_hand(base_hand).to(device)
    seen = train[ACADEMY_DOMAIN].clone()
    hist_a = [init_eval]
    for i, dom in enumerate(ROOM_DOMAINS):
        seen = torch.cat([seen, train[dom]], dim=0)
        _train_reservoir_mixed(
            eye, hand_a, train[dom], seen, epochs=STREAM_EPOCHS, batch_size=BATCH,
            lr=LR, seed=1000 + seed * 100 + i, device=device,
        )
        hist_a.append(evaluate_periods(eye, hand_a, test))
    rec["arms"]["archive"] = _record(hist_a[-1])
    rec["seconds"]["archive"] = time.time() - t0
    log(f"  [seed {seed}] archive {rec['seconds']['archive']:.1f}s  "
        f"old={rec['arms']['archive']['old_mean']:.4f}")

    # ---- joint oracle over all four cultures -------------------------------
    t0 = time.time()
    hand_o = clone_hand(base_hand).to(device)
    all_train = torch.cat([train[d] for d in DOMAINS], dim=0)
    train_schema(
        eye, hand_o, all_train, epochs=ORACLE_EPOCHS, batch_size=BATCH, lr=LR,
        seed=5000 + seed, device=device,
    )
    o_eval = evaluate_periods(eye, hand_o, test)
    rec["arms"]["joint_oracle"] = _record(o_eval)
    rec["seconds"]["joint_oracle"] = time.time() - t0
    log(f"  [seed {seed}] joint_oracle {rec['seconds']['joint_oracle']:.1f}s  "
        f"old={rec['arms']['joint_oracle']['old_mean']:.4f}")

    # ---- recovery from the naive final state -------------------------------
    t0 = time.time()
    hand_c = clone_hand(base_hand).to(device)
    hand_c.load_state_dict({k: v.to(device) for k, v in naive_state.items()})
    hand_c.eval()
    curve = [_record(evaluate_periods(eye, hand_c, test))]
    n_pool = all_train.shape[0]
    for k in range(RECOVERY_PASSES):
        rng_k = np.random.default_rng(4000 + seed * 100 + k)
        kk = RECOVERY_PER_PERIOD * len(DOMAINS)
        idx = np.sort(rng_k.choice(n_pool, size=kk, replace=False))
        train_schema(
            eye, hand_c, all_train[torch.from_numpy(idx)], epochs=1,
            batch_size=BATCH, lr=LR, seed=3000 + seed * 100 + k, device=device,
        )
        curve.append(_record(evaluate_periods(eye, hand_c, test)))
    rec["arms"]["recovery_random"] = curve[-1]
    rec["recovery_curve"] = curve
    rec["seconds"]["recovery"] = time.time() - t0
    log(f"  [seed {seed}] recovery {rec['seconds']['recovery']:.1f}s  old=" +
        " ".join(f"{c['old_mean']:.4f}" for c in curve))

    # ---- v1.1 completion on held-out plates (not in the archive) -----------
    t0 = time.time()
    Z = encode_plates(eye, all_train, device)              # (7993, 192) CPU
    Z_np = Z.numpy().astype(np.float32)
    mu = torch.from_numpy(Z_np.mean(0, keepdims=True).astype(np.float32))
    sd = torch.from_numpy((Z_np.std(0, keepdims=True) + 1e-6).astype(np.float32))
    mlp = _train_completion64(eye, all_train, Z, mu, sd, seed=6000 + seed, device=device)

    # intact rendering error per domain (no cue)
    intact = {}
    with torch.no_grad():
        for d in DOMAINS:
            x = test[d]
            intact[d] = float(((hand_a(eye(x)) - x) ** 2).flatten(1).mean(1).mean().item())

    held: dict[str, dict] = {}
    for cue in CUE_NAMES:
        raw_mse = {d: [] for d in DOMAINS}
        mlp_mse = {d: [] for d in DOMAINS}
        near_mse = {d: [] for d in DOMAINS}
        for d in DOMAINS:
            x = test[d]
            mask = cue_mask(x, cue)
            cue_img = x * mask
            with torch.no_grad():
                zq = eye(cue_img)
                zh = mlp((zq - mu.to(device)) / sd.to(device)) * sd.to(device) + mu.to(device)
                raw = hand_a(zq)
                comp = hand_a(zh)
            raw_mse[d] = float(((raw - x) ** 2).flatten(1).mean(1).mean().item())
            mlp_mse[d] = float(((comp - x) ** 2).flatten(1).mean(1).mean().item())
            near = _masked_pixel_nn64(cue_img, all_train, mask, device)
            near_plates = all_train[near]
            near_mse[d] = float(((near_plates - x.cpu()) ** 2).flatten(1).mean(1).mean().item())
        held[cue] = {
            "raw_old": _mean_dict(raw_mse, OLD), "raw_all": _mean_dict(raw_mse, DOMAINS),
            "mlp_old": _mean_dict(mlp_mse, OLD), "mlp_all": _mean_dict(mlp_mse, DOMAINS),
            "intact_old": _mean_dict(intact, OLD), "intact_all": _mean_dict(intact, DOMAINS),
            "open_near_old": _mean_dict(near_mse, OLD), "open_near_all": _mean_dict(near_mse, DOMAINS),
        }
    rec["held_out"] = held
    rec["seconds"]["completion"] = time.time() - t0
    log(f"  [seed {seed}] held-out completion {rec['seconds']['completion']:.1f}s  " +
        " | ".join(f"{cue}: {held[cue]['mlp_old']:.4f} (raw {held[cue]['raw_old']:.4f})"
                   for cue in CUE_NAMES))
    rec["seconds"]["seed_total"] = time.time() - t_seed
    log(f"  [seed {seed}] total {rec['seconds']['seed_total']:.1f}s")

    # gap-closed fractions
    floor_old = rec["arms"]["when_learned"]["old_mean"]
    naive_old = rec["arms"]["naive"]["old_mean"]
    gap = naive_old - floor_old
    rec["derived"] = {
        "forgetting_factor_naive": naive_old / floor_old if floor_old > 0 else float("nan"),
        "archive_gap_avoided": (naive_old - rec["arms"]["archive"]["old_mean"]) / gap if gap > 0 else float("nan"),
        "reservoir_2000_gap_avoided": (naive_old - rec["arms"]["reservoir_2000"]["old_mean"]) / gap if gap > 0 else float("nan"),
        "recovery_pass1_gap_closed": (naive_old - curve[1]["old_mean"]) / gap if gap > 0 else float("nan"),
        "recovery_final_gap_closed": (naive_old - curve[-1]["old_mean"]) / gap if gap > 0 else float("nan"),
    }
    return rec


# --------------------------------------------------------------------------- #
# aggregation / output
# --------------------------------------------------------------------------- #
def aggregate(records: list[dict]) -> dict:
    arms = {}
    for arm in ARMS:
        olds = [r["arms"][arm]["old_mean"] for r in records]
        alls = [r["arms"][arm]["all_mean"] for r in records]
        per = {d: _summ([r["arms"][arm]["per_domain"][d] for r in records]) for d in DOMAINS}
        arms[arm] = {"old": _summ(olds), "all": _summ(alls), "per_domain": per}
    held = {}
    for cue in CUE_NAMES:
        held[cue] = {k: _summ([r["held_out"][cue][k] for r in records])
                     for k in records[0]["held_out"][cue]}
    rec_curve = [
        {"old": _summ([r["recovery_curve"][k]["old_mean"] for r in records]),
         "all": _summ([r["recovery_curve"][k]["all_mean"] for r in records])}
        for k in range(RECOVERY_PASSES + 1)
    ]
    derived = {}
    for k in sorted(records[0]["derived"]):
        derived[k] = _summ([r["derived"][k] for r in records])
    return {
        "config": {"seeds": [r["seed"] for r in records], "domains": DOMAINS,
                   "academy_domain": ACADEMY_DOMAIN, "rooms": ROOM_DOMAINS,
                   "image_size": 64, "latent_dim": 192,
                   "academy_epochs": ACADEMY_EPOCHS, "stream_epochs": STREAM_EPOCHS,
                   "oracle_epochs": ORACLE_EPOCHS, "reservoir": RESERVOIR,
                   "mlp_steps": MLP_STEPS, "cues": CUE_NAMES},
        "arms": arms, "held_out": held, "recovery_curve": rec_curve,
        "derived": derived, "old_domains": OLD,
    }


def write_csv(path: Path, agg: dict) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["section", "key", "sub", "mean", "std"])
        for arm, a in agg["arms"].items():
            w.writerow(["arm_old_mean", arm, "old(photo,art,cartoon)", f"{a['old']['mean']:.6f}", f"{a['old']['std']:.6f}"])
            w.writerow(["arm_all_mean", arm, "all(4 domains)", f"{a['all']['mean']:.6f}", f"{a['all']['std']:.6f}"])
            for d, s in a["per_domain"].items():
                w.writerow(["arm_domain", arm, d, f"{s['mean']:.6f}", f"{s['std']:.6f}"])
        for cue, h in agg["held_out"].items():
            for k, s in h.items():
                w.writerow(["held_out_mse", cue, k, f"{s['mean']:.6f}", f"{s['std']:.6f}"])
        for i, c in enumerate(agg["recovery_curve"]):
            w.writerow(["recovery_curve", f"pass_{i}", "old_mean", f"{c['old']['mean']:.6f}", f"{c['old']['std']:.6f}"])
        for k, s in agg["derived"].items():
            w.writerow(["derived", k, "", f"{s['mean']:.6f}", f"{s['std']:.6f}"])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="ATELIER step 5 - the Real Studio (PACS 64x64)")
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"])
    ap.add_argument("--data", default="data/pacs")
    ap.add_argument("--results", default="results/real")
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
    print(f"[real] device={device} seeds={args.seeds}", flush=True)

    pacs = load_pacs(root / args.data)
    t0 = time.time()
    records = []
    for i, seed in enumerate(args.seeds, 1):
        print(f"[real] seed {seed} ({i}/{len(args.seeds)})", flush=True)
        records.append(run_seed(seed, pacs, device))
    total = time.time() - t0

    agg = aggregate(records)
    report = {
        "project": "ATELIER", "stage": "step 5 - the Real Studio (PACS 64x64, v1.2)",
        "device": str(device), "total_seconds": total, **agg, "per_seed": records,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=float) + "\n")
    write_csv(out_dir / "summary.csv", agg)
    if not args.no_fig:
        try:
            fig_real(out_dir, report)
            docs_assets = root / "docs" / "assets"
            if docs_assets.is_dir():
                shutil.copy2(out_dir / "fig_real.png", docs_assets / "fig_real.png")
        except Exception as exc:  # pragma: no cover
            print(f"[real] figure failed: {exc!r}", flush=True)

    print(f"\n================ ATELIER Step 5 — the Real Studio (PACS 64x64) "
          f"(mean ± std over {len(records)} seeds) ================")
    print("A. Closed-book MSE, old domains (photo, art_painting, cartoon)")
    for arm in ARMS:
        a = agg["arms"][arm]["old"]
        print(f"  {arm:<18}{a['mean']:>10.4f} ± {a['std']:<7.4f}")
    print("\nB. Held-out plates (never in the archive) — completion MSE, old domains")
    print(f"  {'cue':<8}{'raw (v0)':>20}{'MLP (v1)':>20}{'intact':>20}{'nearest archived':>20}")
    for cue in CUE_NAMES:
        h = agg["held_out"][cue]
        print(f"  {cue:<8}{h['raw_old']['mean']:>10.4f} ± {h['raw_old']['std']:<5.4f}"
              f"{h['mlp_old']['mean']:>10.4f} ± {h['mlp_old']['std']:<5.4f}"
              f"{h['intact_old']['mean']:>10.4f} ± {h['intact_old']['std']:<5.4f}"
              f"{h['open_near_old']['mean']:>10.4f} ± {h['open_near_old']['std']:<5.4f}")
    print("\nderived:")
    for k, s in agg["derived"].items():
        print(f"  {k:<32}{s['mean']:.4f} ± {s['std']:.4f}")
    print(f"\ntotal {total:.1f}s   results: {out_dir}")


if __name__ == "__main__":
    main()
