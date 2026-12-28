"""Step 9 - Lean Memory & the Open Book (v1.6).

Two roadmap items on the 64x64 frozen-canvas studio (TAESD canvas, taught Eye
170,212 params, plastic Hand 74,436 params):

A. Online retention under 1 MB via generative latent replay.
   Instead of replaying stored prototype pairs as they are, MIXUP PROTOTYPES
   draw two prototypes of the same culture and interpolate them in latent
   space: E' = lam E_i + (1-lam) E_j, L' = lam L_i + (1-lam) L_j. Memory stays
   K x 2,048 bytes - far below the ~1 MB random reservoir.

       naive  |  prototypes_320 (plain)  |  mixup_80 / mixup_160 / mixup_320
       reservoir_500  |  archive_raw  |  joint_oracle
       recovery_mixup: 6 passes from the naive final Hand on mixup prototypes

B. Matched open-book test-time retrieval vs closed-book completion.
   Held-out plates (old domains), cues hole16 / hole32 / half. Same completion
   MLP (trained on archive corruptions); at test time we compare
       closed_mlp      : MLP(z_cue)
       knn_mean16      : mean of the 16 nearest archived plates' Hand latents
       mlp_resid16     : MLP(z_cue) + inverse-distance-weighted mean residual
                         delta_j = z_full_j - MLP(z_cue_j) over the 16 nearest
   Retrieval distance = masked pixel MSE on the visible pixels.

Seeds: 5 (0-4).
Usage:
    python -m atelier.lean                 # ~5-6 min on MPS after TAESD/PACS cached
Outputs: results/lean/{report.json, summary.csv, fig_lean.png}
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
import torch.nn.functional as F

from .canvas import (
    EyeCanvas,
    HandAdapter,
    eval_domains,
    load_canvas,
    native_latents,
    render_canvas,
    _record,
    train_eye_hand,
)
from .cost import PAIR_BYTES, RAW_BYTES_PER_PLATE, build_prototypes
from .figures import fig_lean
from .pacs import (
    ACADEMY_DOMAIN,
    CUE_NAMES,
    DOMAINS,
    ROOM_DOMAINS,
    CompletionHand64,
    corrupt_plates_64,
    cue_mask,
    load_pacs,
    make_cue,
)
from .validate import _seed_all, _summ

DEFAULT_SEEDS = [0, 1, 2, 3, 4]
ACADEMY_EPOCHS = 20
STREAM_EPOCHS = 15
ORACLE_EPOCHS = 15
BATCH = 128
LR = 1e-3
RESERVOIR_K = 500
ARCHIVE_BYTES = 7993 * RAW_BYTES_PER_PLATE
MIXUP_KS = [80, 160, 320]
PLAIN_K = 320
RECOVERY_PASSES = 6
RECOVERY_PER_PERIOD = 300
MLP_STEPS = 2000
MLP_BATCH = 256
MLP_HIDDEN = 512
KNN_K = 16

OLD = [ACADEMY_DOMAIN, ROOM_DOMAINS[0], ROOM_DOMAINS[1]]
ARMS = ["when_learned", "joint_oracle", "archive_raw", "reservoir_500",
        "mixup_320", "mixup_160", "mixup_80", "prototypes_320", "naive",
        "recovery_mixup"]
OB_METHODS = ["raw", "closed_mlp", "knn_mean16", "mlp_resid16"]


# --------------------------------------------------------------------------- #
# replay samplers
# --------------------------------------------------------------------------- #
def uniform_fn(pool_E: torch.Tensor, pool_L: torch.Tensor):
    def fn(gen: torch.Generator, m: int):
        idx = torch.randint(0, pool_E.shape[0], (m,), generator=gen)
        return pool_E[idx], pool_L[idx]
    return fn


def mixup_fn(dom_E: list[torch.Tensor], dom_L: list[torch.Tensor]):
    """Interpolate two prototypes of the same culture (generative latent replay)."""
    def fn(gen: torch.Generator, m: int):
        nd = len(dom_E)
        sizes = [e.shape[0] for e in dom_E]
        dsel = torch.randint(0, nd, (m,), generator=gen)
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


def train_with_replay(eye, hand, E, L, replay_fn, *, epochs, batch, lr, seed, device):
    """Train the Hand on cached Eye latents E -> targets L with optional replay."""
    eye.eval()
    hand.train()
    opt = torch.optim.Adam(hand.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed)
    n = E.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, batch):
            ic = perm[i:i + batch]
            eb = E[ic].to(device)
            lb = L[ic].to(device)
            if replay_fn is not None:
                re_, rl_ = replay_fn(gen, len(ic))
                eb = torch.cat([eb, re_.to(device)], dim=0)
                lb = torch.cat([lb, rl_.to(device)], dim=0)
            loss = F.mse_loss(hand(eb), lb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    hand.eval()


def _build_protos(E_train, L_train, k: int, seed: int) -> dict:
    quota = max(1, k // len(DOMAINS))
    out = {}
    for di, dom in enumerate([ACADEMY_DOMAIN] + ROOM_DOMAINS):
        out[dom] = build_prototypes(E_train[dom], L_train[dom], quota,
                                    seed=seed * 10000 + k * 10 + di)
    return out


# --------------------------------------------------------------------------- #
# Part B: matched open-book test-time retrieval
# --------------------------------------------------------------------------- #
def train_completion_mlp(eye, hand, arch_imgs, E_arch, mu, sd, *, seed, device):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = CompletionHand64(d=256, hidden=MLP_HIDDEN).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    mu_d, sd_d = mu.to(device), sd.to(device)
    with torch.no_grad():
        z_full = hand(E_arch.to(device)).flatten(1)
        z_target = ((z_full - mu_d) / sd_d).detach()
    n = arch_imgs.shape[0]
    for _ in range(MLP_STEPS):
        idx = torch.randint(0, n, (MLP_BATCH,), generator=gen)
        cb = corrupt_plates_64(arch_imgs[idx], gen)
        with torch.no_grad():
            z_cue = hand(eye(cb.to(device))).flatten(1)
            z_in = (z_cue - mu_d) / sd_d
        pred = model(z_in)
        loss = F.mse_loss(pred, z_target[idx.to(device)])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    model.eval()
    return model


@torch.no_grad()
def openbook_eval(eye, hand, ae, mlp, arch_imgs, E_arch, test, mu, sd, device):
    """Closed-book completion vs open-book retrieval variants on held-out plates."""
    mu_d, sd_d = mu.to(device), sd.to(device)
    z_full_arch = hand(E_arch.to(device)).flatten(1)
    z_full_np = z_full_arch.cpu().numpy()
    mean_fn = lambda v: float(np.mean([v[d] for d in OLD]))
    results: dict[str, dict] = {}

    for cue in CUE_NAMES:
        # archive residuals for this cue: delta_j = z_full_j - MLP(z_cue_j)
        cue_arch = make_cue(arch_imgs, cue)
        e_cue_arch = torch.cat([eye(cue_arch[i:i + 512].to(device))
                                for i in range(0, cue_arch.shape[0], 512)])
        z_cue_arch = hand(e_cue_arch).flatten(1)
        z_mlp_arch = mlp((z_cue_arch - mu_d) / sd_d) * sd_d + mu_d
        delta_arch = (z_full_arch - z_mlp_arch).cpu().numpy()          # (7993, 256)

        mask1 = cue_mask(arch_imgs[:1], cue)
        vis = (mask1[0].reshape(-1) > 0).cpu()
        A = arch_imgs.reshape(arch_imgs.shape[0], -1)[:, vis].to(device).float()
        An = (A * A).sum(1).unsqueeze(0)
        mse = {m: {} for m in OB_METHODS}
        for d in OLD:
            x = test[d]
            cue_img = make_cue(x, cue)
            q = cue_img.reshape(x.shape[0], -1)[:, vis].to(device).float()
            D = (q * q).sum(1, keepdim=True) + An - 2.0 * (q @ A.T)    # (N, 7993)
            negd, idx = torch.topk(-D, KNN_K, dim=1)
            topd = (-negd).cpu().numpy()                               # (N, K)
            idx_np = idx.cpu().numpy()
            w = 1.0 / (topd + 1e-6)
            w = w / w.sum(1, keepdims=True)                             # (N, K)

            z_knn = (z_full_np[idx_np] * w[:, :, None]).sum(1)          # (N, 256)
            corr = (delta_arch[idx_np] * w[:, :, None]).sum(1)          # (N, 256)

            z_cue = hand(eye(cue_img.to(device))).flatten(1)
            z_mlp = mlp((z_cue - mu_d) / sd_d) * sd_d + mu_d
            z_res = z_mlp + torch.from_numpy(corr).float().to(device)

            renders = {
                "raw": render_canvas(ae, z_cue.view(-1, 4, 8, 8), device),
                "closed_mlp": render_canvas(ae, z_mlp.view(-1, 4, 8, 8), device),
                "knn_mean16": render_canvas(ae, torch.from_numpy(z_knn).float().view(-1, 4, 8, 8), device),
                "mlp_resid16": render_canvas(ae, z_res.view(-1, 4, 8, 8), device),
            }
            for m in OB_METHODS:
                mse[m][d] = float(((renders[m] - x) ** 2).flatten(1).mean(1).mean().item())
        results[cue] = {m: mean_fn(mse[m]) for m in OB_METHODS}
    return results


# --------------------------------------------------------------------------- #
# one seed
# --------------------------------------------------------------------------- #
def run_seed(seed: int, pacs: dict, L_train: dict, ae, device, log=print) -> dict:
    t_seed = time.time()
    _seed_all(seed)
    train, test = pacs["train"], pacs["test"]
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
    base_state = {k: v.detach().clone() for k, v in hand.state_dict().items()}
    rec["seconds"]["academy"] = time.time() - t0
    log(f"  [seed {seed}] academy {rec['seconds']['academy']:.1f}s  "
        f"photo={init_eval[ACADEMY_DOMAIN]:.4f}")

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
    train_with_replay(eye, hand, all_E, all_L, None, epochs=ORACLE_EPOCHS,
                      batch=BATCH, lr=LR, seed=5000 + seed, device=device)
    rec["arms"]["joint_oracle"] = _record(eval_now())
    rec["seconds"]["joint_oracle"] = time.time() - t0

    def run_stream(replay_factory):
        """Run the 3-room stream; replay_factory(i, seen_E, seen_L) -> replay_fn."""
        reset_hand()
        seen_E = E_train[ACADEMY_DOMAIN].clone()
        seen_L = L_train[ACADEMY_DOMAIN].clone()
        for i, dom in enumerate(ROOM_DOMAINS):
            seen_E = torch.cat([seen_E, E_train[dom]], dim=0)
            seen_L = torch.cat([seen_L, L_train[dom]], dim=0)
            fn = replay_factory(i, seen_E, seen_L)
            train_with_replay(eye, hand, E_train[dom], L_train[dom], fn,
                              epochs=STREAM_EPOCHS, batch=BATCH, lr=LR,
                              seed=1000 + seed * 100 + i, device=device)
        return eval_now()

    # ---- reservoirs and archive --------------------------------------------
    rng_res = np.random.default_rng(7100 + seed + RESERVOIR_K)

    def res_factory(i, seen_E, seen_L):
        sel = np.sort(rng_res.choice(seen_E.shape[0], size=min(RESERVOIR_K, seen_E.shape[0]),
                                     replace=False))
        return uniform_fn(seen_E[sel], seen_L[sel])

    t0 = time.time()
    rec["arms"]["reservoir_500"] = _record(run_stream(res_factory))
    rec["seconds"]["reservoir_500"] = time.time() - t0

    t0 = time.time()
    rec["arms"]["archive_raw"] = _record(run_stream(lambda i, sE, sL: uniform_fn(sE, sL)))
    rec["seconds"]["archive_raw"] = time.time() - t0
    archive_state = {k: v.detach().clone() for k, v in hand.state_dict().items()}
    log(f"  [seed {seed}] naive={rec['arms']['naive']['old_mean']:.4f} "
        f"archive={rec['arms']['archive_raw']['old_mean']:.4f} "
        f"oracle={rec['arms']['joint_oracle']['old_mean']:.4f}")

    # ---- prototypes (plain) + mixup prototypes -----------------------------
    rec["proto_counts"] = {}
    for K in sorted(set(MIXUP_KS + [PLAIN_K])):
        protos = _build_protos(E_train, L_train, K, seed)
        n_proto = sum(v[0].shape[0] for v in protos.values())
        rec["proto_counts"][K] = n_proto
        domains = [ACADEMY_DOMAIN] + ROOM_DOMAINS

        # plain prototypes (only for PLAIN_K)
        if K == PLAIN_K:
            t0 = time.time()

            def plain_factory(i, seen_E, seen_L, protos=protos):
                doms = domains[: i + 2]
                pe = torch.cat([protos[d][0] for d in doms], dim=0)
                pl = torch.cat([protos[d][1] for d in doms], dim=0)
                return uniform_fn(pe, pl)

            rec["arms"][f"prototypes_{K}"] = _record(run_stream(plain_factory))
            rec["seconds"][f"prototypes_{K}"] = time.time() - t0

        # mixup prototypes
        t0 = time.time()

        def mix_factory(i, seen_E, seen_L, protos=protos):
            doms = domains[: i + 2]
            return mixup_fn([protos[d][0] for d in doms], [protos[d][1] for d in doms])

        rec["arms"][f"mixup_{K}"] = _record(run_stream(mix_factory))
        rec["seconds"][f"mixup_{K}"] = time.time() - t0

    # ---- recovery from naive with mixup prototypes (K = 320) ----------------
    t0 = time.time()
    reset_hand()
    hand.load_state_dict({k: v.to(device) for k, v in naive_state.items()})
    hand.eval()
    protos_rec = _build_protos(E_train, L_train, PLAIN_K, seed)
    mix_all = mixup_fn([protos_rec[d][0] for d in [ACADEMY_DOMAIN] + ROOM_DOMAINS],
                       [protos_rec[d][1] for d in [ACADEMY_DOMAIN] + ROOM_DOMAINS])
    curve = [_record(eval_now())]
    for k in range(RECOVERY_PASSES):
        gen_k = torch.Generator().manual_seed(3000 + seed * 100 + k)
        kk = RECOVERY_PER_PERIOD * len(DOMAINS)
        e_s, l_s = mix_all(gen_k, kk)
        train_with_replay(eye, hand, e_s, l_s, None, epochs=1, batch=BATCH, lr=LR,
                          seed=3000 + seed * 100 + k, device=device)
        curve.append(_record(eval_now()))
    rec["arms"]["recovery_mixup"] = curve[-1]
    rec["recovery_curve"] = curve
    rec["seconds"]["recovery_mixup"] = time.time() - t0

    # ---- Part B: matched open-book test-time retrieval -----------------------
    t0 = time.time()
    hand.load_state_dict({k: v.to(device) for k, v in archive_state.items()})
    hand.eval()
    arch_imgs = torch.cat([train[d] for d in DOMAINS], dim=0)
    E_arch = torch.cat([E_train[d] for d in DOMAINS], dim=0)
    with torch.no_grad():
        z_full_arch = hand(E_arch.to(device)).flatten(1).cpu()
    mu = z_full_arch.mean(0, keepdim=True)
    sd = z_full_arch.std(0, keepdim=True) + 1e-6
    mlp = train_completion_mlp(eye, hand, arch_imgs, E_arch, mu, sd,
                               seed=6000 + seed, device=device)
    rec["openbook"] = openbook_eval(eye, hand, ae, mlp, arch_imgs, E_arch, test,
                                    mu, sd, device)
    rec["seconds"]["openbook"] = time.time() - t0
    log(f"  [seed {seed}] mixup320={rec['arms']['mixup_320']['old_mean']:.4f} "
        f"plain320={rec['arms']['prototypes_320']['old_mean']:.4f} "
        f"mixup80={rec['arms']['mixup_80']['old_mean']:.4f} | openbook " +
        " ".join(f"{cue}: mlp {rec['openbook'][cue]['closed_mlp']:.4f} "
                 f"resid {rec['openbook'][cue]['mlp_resid16']:.4f}" for cue in CUE_NAMES))

    rec["seconds"]["seed_total"] = time.time() - t_seed
    floor_old = rec["arms"]["when_learned"]["old_mean"]
    naive_old = rec["arms"]["naive"]["old_mean"]
    gap = naive_old - floor_old
    d = {"forgetting_factor_naive": naive_old / floor_old if floor_old > 0 else float("nan")}
    for arm in ("archive_raw", "reservoir_500", "mixup_80", "mixup_160", "mixup_320",
                "prototypes_320"):
        d[f"{arm}_gap_avoided"] = ((naive_old - rec["arms"][arm]["old_mean"]) / gap
                                   if gap > 0 else float("nan"))
    d["recovery_pass1_gap_closed"] = (naive_old - curve[1]["old_mean"]) / gap if gap > 0 else float("nan")
    d["recovery_final_gap_closed"] = (naive_old - curve[-1]["old_mean"]) / gap if gap > 0 else float("nan")
    for cue in CUE_NAMES:
        ob = rec["openbook"][cue]
        d[f"openbook_{cue}_resid_gain_pct"] = (
            100.0 * (ob["closed_mlp"] - ob["mlp_resid16"]) / ob["closed_mlp"]
        )
    rec["derived"] = d
    rec["recovery_gap_curve"] = [
        (naive_old - c["old_mean"]) / gap if gap > 0 else float("nan") for c in curve
    ]
    log(f"  [seed {seed}] total {rec['seconds']['seed_total']:.1f}s")
    return rec


# --------------------------------------------------------------------------- #
# aggregation / output
# --------------------------------------------------------------------------- #
def aggregate(records: list[dict]) -> dict:
    mean_counts = {str(K): float(np.mean([r["proto_counts"][K] for r in records]))
                   for K in sorted(set(MIXUP_KS + [PLAIN_K]))}
    arms = {}
    for arm in ARMS:
        if arm in ("when_learned", "joint_oracle", "naive"):
            mem = 0.0
        elif arm.startswith("mixup_"):
            mem = mean_counts[arm.split("_")[1]] * PAIR_BYTES
        elif arm.startswith("prototypes_"):
            mem = mean_counts[arm.split("_")[1]] * PAIR_BYTES
        elif arm == "recovery_mixup":
            mem = mean_counts[str(PLAIN_K)] * PAIR_BYTES
        elif arm == "reservoir_500":
            mem = RESERVOIR_K * PAIR_BYTES
        elif arm == "archive_raw":
            mem = ARCHIVE_BYTES
        else:  # pragma: no cover
            mem = 0.0
        arms[arm] = {
            "old": _summ([r["arms"][arm]["old_mean"] for r in records]),
            "all": _summ([r["arms"][arm]["all_mean"] for r in records]),
            "per_domain": {d: _summ([r["arms"][arm]["per_domain"][d] for r in records])
                           for d in DOMAINS},
            "memory_bytes": float(mem),
        }
    openbook = {cue: {m: _summ([r["openbook"][cue][m] for r in records])
                      for m in OB_METHODS} for cue in CUE_NAMES}
    rec_curve = [{"old": _summ([r["recovery_curve"][i]["old_mean"] for r in records]),
                  "all": _summ([r["recovery_curve"][i]["all_mean"] for r in records])}
                 for i in range(RECOVERY_PASSES + 1)]
    derived = {k: _summ([r["derived"][k] for r in records])
               for k in sorted(records[0]["derived"])}
    return {
        "config": {"seeds": [r["seed"] for r in records], "domains": DOMAINS,
                   "reservoir_k": RESERVOIR_K, "mixup_ks": MIXUP_KS,
                   "plain_k": PLAIN_K, "mlp_steps": MLP_STEPS, "knn_k": KNN_K,
                   "pair_bytes": PAIR_BYTES, "raw_bytes_per_plate": RAW_BYTES_PER_PLATE,
                   "cues": CUE_NAMES, "proto_counts_mean": mean_counts},
        "arms": arms, "openbook": openbook, "recovery_curve": rec_curve,
        "recovery_gap_curve": [_summ([r["recovery_gap_curve"][i] for r in records])
                               for i in range(RECOVERY_PASSES + 1)],
        "derived": derived,
    }


def write_csv(path: Path, agg: dict) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["section", "key", "sub", "memory_mb", "old_mean", "old_std",
                    "all_mean", "all_std"])
        for arm, a in agg["arms"].items():
            w.writerow(["arm", arm, "old_domains", f"{a['memory_bytes']/1e6:.3f}",
                        f"{a['old']['mean']:.6f}", f"{a['old']['std']:.6f}",
                        f"{a['all']['mean']:.6f}", f"{a['all']['std']:.6f}"])
        for cue, h in agg["openbook"].items():
            for m, s in h.items():
                w.writerow(["openbook_mse", cue, m, "", f"{s['mean']:.6f}",
                            f"{s['std']:.6f}", "", ""])
        for i, c in enumerate(agg["recovery_curve"]):
            w.writerow(["recovery_curve", f"pass_{i}", "", "", f"{c['old']['mean']:.6f}",
                        f"{c['old']['std']:.6f}", "", ""])
        for k, s in agg["derived"].items():
            w.writerow(["derived", k, "", "", f"{s['mean']:.6f}", f"{s['std']:.6f}", "", ""])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="ATELIER step 9 - Lean Memory & the Open Book (v1.6)")
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"])
    ap.add_argument("--data", default="data/pacs")
    ap.add_argument("--results", default="results/lean")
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
    print(f"[lean] device={device} seeds={args.seeds}", flush=True)

    pacs = load_pacs(root / args.data)
    ae = load_canvas(device)
    t0 = time.time()
    L_train = {d: native_latents(ae, pacs["train"][d], device) for d in DOMAINS}
    print(f"[lean] teacher latents in {time.time() - t0:.1f}s", flush=True)

    t0 = time.time()
    records = []
    for i, seed in enumerate(args.seeds, 1):
        print(f"[lean] seed {seed} ({i}/{len(args.seeds)})", flush=True)
        records.append(run_seed(seed, pacs, L_train, ae, device))
    total = time.time() - t0

    agg = aggregate(records)
    report = {
        "project": "ATELIER", "stage": "step 9 - Lean Memory & the Open Book (v1.6)",
        "device": str(device), "total_seconds": total, **agg, "per_seed": records,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=float) + "\n")
    write_csv(out_dir / "summary.csv", agg)
    if not args.no_fig:
        try:
            fig_lean(out_dir, report)
            docs_assets = root / "docs" / "assets"
            if docs_assets.is_dir():
                shutil.copy2(out_dir / "fig_lean.png", docs_assets / "fig_lean.png")
        except Exception as exc:  # pragma: no cover
            print(f"[lean] figure failed: {exc!r}", flush=True)

    print(f"\n================ ATELIER Step 9 — Lean Memory & the Open Book (v1.6) "
          f"(mean ± std over {len(records)} seeds) ================")
    print("A. Closed-book MSE, old domains")
    for arm in ARMS:
        a = agg["arms"][arm]
        mb = a["memory_bytes"] / 1e6
        ms = f"{mb:.2f} MB" if a["memory_bytes"] > 0 else "—"
        print(f"  {arm:<20}{ms:>10}  {a['old']['mean']:.4f} ± {a['old']['std']:.4f}   "
              f"all {a['all']['mean']:.4f} ± {a['all']['std']:.4f}")
    print("\nB. Matched open-book at test time — held-out plates, old domains MSE")
    print(f"  {'cue':<8}{'raw':>10}{'closed MLP':>13}{'kNN mean16':>13}{'MLP+resid16':>14}")
    for cue in CUE_NAMES:
        h = agg["openbook"][cue]
        print(f"  {cue:<8}{h['raw']['mean']:>10.4f}{h['closed_mlp']['mean']:>13.4f}"
              f"{h['knn_mean16']['mean']:>13.4f}{h['mlp_resid16']['mean']:>14.4f}")
    print("\nderived:")
    for k, s in agg["derived"].items():
        print(f"  {k:<40}{s['mean']:.4f} ± {s['std']:.4f}")
    print(f"\ntotal {total:.1f}s   results: {out_dir}")


if __name__ == "__main__":
    main()
