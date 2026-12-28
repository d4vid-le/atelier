"""Step 12 - The Compressed Open Book (v1.9): 0.14-0.59 MB at test time.

Steps 7-11 showed that a tiny replay memory of prototype pairs (E, L) is
enough to keep the Hand from forgetting while it learns online. Step 9 also
showed that the full 98 MB raw Archive helps held-out cue completion only as a
residual correction (+1-5%) on top of the closed-book CompletionHand64 MLP.

This step asks the next question on the roadmap: can the compressed memory
itself -- K prototype pairs, 2,048 bytes each, the same 0.14-0.59 MB that
suffices for online replay -- be the open book at test time, with no raw
Archive?

Setup per seed (64x64 PACS, frozen-canvas studio: TAESD canvas, taught
EyeCanvas 170,212 frozen, plastic HandAdapter 74,436):
  1. Academy (photo) -> Eye frozen; naive stream and archive-interleaved
     stream through art_painting -> cartoon -> sketch (as in Step 9).
  2. CompletionHand64 MLP trained on corruptions of the 7,993 archive plates
     (the same closed-book baseline as Step 9).
  3. Compressed memories: k-center coverage and k-means medoids at K = 80
     (~0.14-0.16 MB) and K = 320 (~0.59-0.66 MB), 20/80 per culture.

At test time, only the prototype pairs (E_j, L_j) are available:
  Z_j = Hand(E_j),   R_j = L_j - Z_j      (Hand's drift residual on prototype j)
Retrieval is k = 16 nearest prototypes by squared L2 in the Hand's latent
space, inverse-distance weighted.

A. Intact held-out plates, old domains (no cue):
     closed Hand (archive-streamed and naive)  vs  Hand + prototype residual
     vs  pure prototype teacher retrieval.
B. Cued completion, held-out plates, cues hole16 / hole32 / half:
     closed-book CompletionHand64  vs  MLP + prototype residual
     vs  pure prototype retrieval
     and the 98.2 MB raw-Archive open book recomputed as the Step 9 reference.

Seeds: 5 (0-4).
Usage:
    python -m atelier.compressed            # ~6-8 min on MPS after TAESD/PACS cached
Outputs: results/compressed/{report.json, summary.csv, fig_compressed.png}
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
    render_canvas,
    train_eye_hand,
    _record,
)
from .cost import PAIR_BYTES
from .figures import fig_compressed
from .gaze import select_protos
from .lean import (
    openbook_eval,
    train_completion_mlp,
    train_with_replay,
    uniform_fn,
)
from .pacs import ACADEMY_DOMAIN, CUE_NAMES, DOMAINS, ROOM_DOMAINS, load_pacs, make_cue
from .validate import _seed_all, _summ

DEFAULT_SEEDS = [0, 1, 2, 3, 4]
ACADEMY_EPOCHS = 20
STREAM_EPOCHS = 15
ORACLE_EPOCHS = 15
BATCH = 128
LR = 1e-3
MLP_STEPS = 2000
MLP_BATCH = 256
MLP_HIDDEN = 512
KNN_K = 16
DOMS = [ACADEMY_DOMAIN] + ROOM_DOMAINS
OLD = [ACADEMY_DOMAIN, ROOM_DOMAINS[0], ROOM_DOMAINS[1]]
CONFIGS = [("kcenter", 80), ("kmeans", 80), ("kcenter", 320), ("kmeans", 320)]
CFG_NAMES = [f"{s}_{k}" for s, k in CONFIGS]
INTACT_CFGS = ["kcenter_80", "kmeans_320"]
OB_METHODS = ["raw", "closed_mlp", "knn_mean16", "mlp_resid16"]
ARMS = ["when_learned", "joint_oracle", "naive", "archive_raw"]
ARM_LABELS = {
    "when_learned": "When learned (floor)",
    "joint_oracle": "Joint oracle",
    "naive": "Naive stream · no memory",
    "archive_raw": "Archive stream · 98.2 MB replay",
}


# --------------------------------------------------------------------------- #
# compressed memories + retrieval helpers
# --------------------------------------------------------------------------- #
def build_memory(selector: str, K: int, E_train: dict, L_train: dict, seed: int):
    """K real prototype pairs (E, L), balanced across the four cultures."""
    quota = max(1, K // len(DOMS))
    Es, Ls = [], []
    for di, dom in enumerate(DOMS):
        s = seed * 10000 + K * 10 + di + (0 if selector == "kmeans" else 777)
        pe, pl = select_protos(E_train[dom], L_train[dom], selector, quota, s)
        Es.append(pe)
        Ls.append(pl)
    return torch.cat(Es, dim=0), torch.cat(Ls, dim=0)


def topk_weights(query: torch.Tensor, db: torch.Tensor, k: int):
    """k nearest database rows by squared L2; inverse-distance weights (as Step 9)."""
    q = query.float()
    d = db.float()
    q2 = (q * q).sum(1, keepdim=True)
    d2 = (d * d).sum(1).unsqueeze(0)
    dist = (q2 + d2 - 2.0 * (q @ d.T)).clamp_min(0.0)
    kk = min(k, d.shape[0])
    negd, idx = torch.topk(-dist, kk, dim=1)
    topd = (-negd).clamp_min(0.0)
    w = 1.0 / (topd + 1e-6)
    w = w / w.sum(1, keepdim=True)
    return idx, w


def _mse(rendered: torch.Tensor, x: torch.Tensor) -> float:
    return float(((rendered - x) ** 2).flatten(1).mean(1).mean().item())


def _old_mean(per_dom: dict) -> float:
    return float(np.mean([per_dom[d] for d in OLD]))


@torch.no_grad()
def eval_intact(hand, E_test, test, memE, memL, ae, device, k: int = KNN_K) -> dict:
    """Held-out intact plates: closed Hand, + prototype residual, pure prototype retrieval."""
    Z_mem = hand(memE.to(device)).flatten(1).cpu()
    L_mem = memL.flatten(1).cpu()
    R_mem = L_mem - Z_mem
    outs = {m: {} for m in ("closed", "resid16", "teacher16")}
    for d in DOMAINS:
        z = hand(E_test[d].to(device)).flatten(1).cpu()
        idx, w = topk_weights(z, Z_mem, k)
        z_res = z + (R_mem[idx] * w[:, :, None]).sum(1)
        z_teacher = (L_mem[idx] * w[:, :, None]).sum(1)
        x = test[d]
        outs["closed"][d] = _mse(render_canvas(ae, z.view(-1, 4, 8, 8), device), x)
        outs["resid16"][d] = _mse(render_canvas(ae, z_res.view(-1, 4, 8, 8), device), x)
        outs["teacher16"][d] = _mse(render_canvas(ae, z_teacher.view(-1, 4, 8, 8), device), x)
    return outs


@torch.no_grad()
def eval_cue_base(eye, hand, mlp, ae, test, mu, sd, device) -> dict:
    """Held-out cues: raw Hand latent and closed-book CompletionHand64 MLP."""
    mu_d, sd_d = mu.to(device), sd.to(device)
    out: dict[str, dict] = {}
    for cue in CUE_NAMES:
        raw_d, mlp_d = {}, {}
        for d in OLD:
            x = test[d]
            cue_img = make_cue(x, cue)
            z_cue = hand(eye(cue_img.to(device))).flatten(1)
            z_mlp = mlp((z_cue - mu_d) / sd_d) * sd_d + mu_d
            raw_d[d] = _mse(render_canvas(ae, z_cue.view(-1, 4, 8, 8), device), x)
            mlp_d[d] = _mse(render_canvas(ae, z_mlp.view(-1, 4, 8, 8), device), x)
        out[cue] = {"raw": _old_mean(raw_d), "closed_mlp": _old_mean(mlp_d)}
    return out


@torch.no_grad()
def eval_cue_proto(eye, hand, mlp, ae, test, memE, memL, mu, sd, device,
                   k: int = KNN_K) -> dict:
    """Held-out cues: MLP completion + prototype residual, and pure prototype retrieval."""
    mu_d, sd_d = mu.to(device), sd.to(device)
    Z_mem = hand(memE.to(device)).flatten(1).cpu()
    L_mem = memL.flatten(1).cpu()
    R_mem = L_mem - Z_mem
    out: dict[str, dict] = {}
    for cue in CUE_NAMES:
        res_d, teacher_d = {}, {}
        for d in OLD:
            x = test[d]
            cue_img = make_cue(x, cue)
            z_cue = hand(eye(cue_img.to(device))).flatten(1).cpu()
            z_mlp = (mlp((z_cue.to(device) - mu_d) / sd_d) * sd_d + mu_d).cpu()
            idx, w = topk_weights(z_mlp, Z_mem, k)
            z_res = z_mlp + (R_mem[idx] * w[:, :, None]).sum(1)
            z_teacher = (L_mem[idx] * w[:, :, None]).sum(1)
            res_d[d] = _mse(render_canvas(ae, z_res.view(-1, 4, 8, 8), device), x)
            teacher_d[d] = _mse(render_canvas(ae, z_teacher.view(-1, 4, 8, 8), device), x)
        out[cue] = {"proto_resid16": _old_mean(res_d),
                    "proto_teacher16": _old_mean(teacher_d)}
    return out


# --------------------------------------------------------------------------- #
# one seed
# --------------------------------------------------------------------------- #
def run_seed(seed: int, pacs: dict, L_train: dict, ae, device, log=print) -> dict:
    t_seed = time.time()
    _seed_all(seed)
    train, test = pacs["train"], pacs["test"]
    rec: dict = {"seed": seed, "arms": {}, "memories": {}, "seconds": {}}

    # ---- Academy + Eye latents ----------------------------------------------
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

    def store_arm(name, ev):
        rec["arms"][name] = {"old": _record_old(ev), "all": float(np.mean([ev[d] for d in DOMAINS]))}

    # ---- naive stream ---------------------------------------------------------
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
    rec["arms"]["when_learned"] = {"old": _record_old(when_learned),
                                   "all": float(np.mean([when_learned[d] for d in DOMAINS]))}
    store_arm("naive", hist[-1])
    rec["seconds"]["naive"] = time.time() - t0

    # ---- joint oracle ---------------------------------------------------------
    reset_hand()
    t0 = time.time()
    all_E = torch.cat([E_train[d] for d in DOMAINS], dim=0)
    all_L = torch.cat([L_train[d] for d in DOMAINS], dim=0)
    train_with_replay(eye, hand, all_E, all_L, None, epochs=ORACLE_EPOCHS,
                      batch=BATCH, lr=LR, seed=5000 + seed, device=device)
    store_arm("joint_oracle", eval_now())
    rec["seconds"]["joint_oracle"] = time.time() - t0

    # ---- archive-interleaved stream (the Step 9 Hand) -------------------------
    reset_hand()
    t0 = time.time()
    seen_E = E_train[ACADEMY_DOMAIN].clone()
    seen_L = L_train[ACADEMY_DOMAIN].clone()
    for i, dom in enumerate(ROOM_DOMAINS):
        seen_E = torch.cat([seen_E, E_train[dom]], dim=0)
        seen_L = torch.cat([seen_L, L_train[dom]], dim=0)
        train_with_replay(eye, hand, E_train[dom], L_train[dom],
                          uniform_fn(seen_E, seen_L), epochs=STREAM_EPOCHS,
                          batch=BATCH, lr=LR, seed=1000 + seed * 100 + i, device=device)
    archive_state = {k: v.detach().clone() for k, v in hand.state_dict().items()}
    store_arm("archive_raw", eval_now())
    rec["seconds"]["archive_stream"] = time.time() - t0
    log(f"  [seed {seed}] naive={rec['arms']['naive']['old']:.4f} "
        f"archive={rec['arms']['archive_raw']['old']:.4f} "
        f"floor={rec['arms']['when_learned']['old']:.4f} "
        f"oracle={rec['arms']['joint_oracle']['old']:.4f}")

    # ---- completion MLP (same as Step 9) ---------------------------------------
    t0 = time.time()
    arch_imgs = torch.cat([train[d] for d in DOMAINS], dim=0)
    E_arch = torch.cat([E_train[d] for d in DOMAINS], dim=0)
    with torch.no_grad():
        z_full_arch = hand(E_arch.to(device)).flatten(1).cpu()
    mu = z_full_arch.mean(0, keepdim=True)
    sd = z_full_arch.std(0, keepdim=True) + 1e-6
    mlp = train_completion_mlp(eye, hand, arch_imgs, E_arch, mu, sd,
                               seed=6000 + seed, device=device)
    rec["seconds"]["mlp"] = time.time() - t0

    # ---- compressed memories ----------------------------------------------------
    t0 = time.time()
    memories = {}
    for (selector, K), cfg in zip(CONFIGS, CFG_NAMES):
        memories[cfg] = build_memory(selector, K, E_train, L_train, seed)
    rec["seconds"]["prototypes"] = time.time() - t0

    # ---- A. intact held-out plates ---------------------------------------------
    t0 = time.time()
    for cfg in INTACT_CFGS:
        memE, memL = memories[cfg]
        rec["memories"].setdefault(cfg, {})
        rec["memories"][cfg]["pairs"] = int(memE.shape[0])
        rec["memories"][cfg]["bytes"] = int(memE.shape[0]) * PAIR_BYTES
        for state_name, state in (("archive", archive_state), ("naive", naive_state)):
            hand.load_state_dict({k: v.to(device) for k, v in state.items()})
            hand.eval()
            res = eval_intact(hand, E_test, test, memE, memL, ae, device)
            rec["memories"][cfg][f"intact_{state_name}"] = {
                m: _old_mean(v) for m, v in res.items()}
    rec["seconds"]["intact"] = time.time() - t0

    # ---- B. cued completion ------------------------------------------------------
    t0 = time.time()
    hand.load_state_dict({k: v.to(device) for k, v in archive_state.items()})
    hand.eval()
    rec["cue_base"] = eval_cue_base(eye, hand, mlp, ae, test, mu, sd, device)
    rec["seconds"]["cue_base"] = time.time() - t0

    # raw-Archive reference (Step 9 protocol: 98.2 MB open book)
    t0 = time.time()
    rec["archive_openbook"] = openbook_eval(eye, hand, ae, mlp, arch_imgs, E_arch,
                                            test, mu, sd, device)
    rec["seconds"]["archive_openbook"] = time.time() - t0

    t0 = time.time()
    for (selector, K), cfg in zip(CONFIGS, CFG_NAMES):
        memE, memL = memories[cfg]
        entry = rec["memories"].setdefault(cfg, {})
        entry["pairs"] = int(memE.shape[0])
        entry["bytes"] = int(memE.shape[0]) * PAIR_BYTES
        entry["cues"] = eval_cue_proto(eye, hand, mlp, ae, test, memE, memL,
                                       mu, sd, device)
    rec["seconds"]["cue_proto"] = time.time() - t0

    # ---- derived numbers ---------------------------------------------------------
    floor = rec["arms"]["when_learned"]["old"]
    naive = rec["arms"]["naive"]["old"]
    derived = {
        "forgetting_factor_naive": naive / floor if floor > 0 else float("nan"),
    }
    for cfg in INTACT_CFGS:
        for state_name in ("archive", "naive"):
            e = rec["memories"][cfg][f"intact_{state_name}"]
            derived[f"intact_{state_name}_{cfg}_resid_gain_pct"] = (
                100.0 * (e["closed"] - e["resid16"]) / e["closed"] if e["closed"] > 0
                else float("nan"))
            derived[f"intact_{state_name}_{cfg}_teacher_gain_pct"] = (
                100.0 * (e["closed"] - e["teacher16"]) / e["closed"] if e["closed"] > 0
                else float("nan"))
            if state_name == "naive" and naive > floor:
                derived[f"naive_{cfg}_resid_gap_closed_pct"] = (
                    100.0 * (naive - e["resid16"]) / (naive - floor))
    for cfg in CFG_NAMES:
        for cue in CUE_NAMES:
            base = rec["cue_base"][cue]["closed_mlp"]
            p = rec["memories"][cfg]["cues"][cue]
            derived[f"cue_{cue}_{cfg}_resid_gain_pct"] = (
                100.0 * (base - p["proto_resid16"]) / base if base > 0 else float("nan"))
            derived[f"cue_{cue}_{cfg}_teacher_gain_pct"] = (
                100.0 * (base - p["proto_teacher16"]) / base if base > 0 else float("nan"))
    for cue in CUE_NAMES:
        base = rec["cue_base"][cue]["closed_mlp"]
        ob = rec["archive_openbook"][cue]
        derived[f"cue_{cue}_archive_resid_gain_pct"] = (
            100.0 * (base - ob["mlp_resid16"]) / base if base > 0 else float("nan"))
        derived[f"cue_{cue}_archive_knn_gain_pct"] = (
            100.0 * (base - ob["knn_mean16"]) / base if base > 0 else float("nan"))
    rec["derived"] = {k: float(v) for k, v in derived.items()}
    rec["seconds"]["seed_total"] = time.time() - t_seed

    log(f"  [seed {seed}] intact naive {rec['memories']['kcenter_80']['intact_naive']['closed']:.4f}"
        f"->{rec['memories']['kcenter_80']['intact_naive']['resid16']:.4f}"
        f"/{rec['memories']['kmeans_320']['intact_naive']['resid16']:.4f} "
        f"| archive {rec['memories']['kcenter_80']['intact_archive']['closed']:.4f}"
        f"->{rec['memories']['kcenter_80']['intact_archive']['resid16']:.4f}"
        f"/{rec['memories']['kmeans_320']['intact_archive']['resid16']:.4f} "
        f"| cues mlp {rec['cue_base']['hole32']['closed_mlp']:.4f} "
        f"kcenter80 {rec['memories']['kcenter_80']['cues']['hole32']['proto_resid16']:.4f} "
        f"kmeans320 {rec['memories']['kmeans_320']['cues']['hole32']['proto_resid16']:.4f} "
        f"archive {rec['archive_openbook']['hole32']['mlp_resid16']:.4f} "
        f"({rec['seconds']['seed_total']:.1f}s)")
    return rec


def _record_old(ev: dict) -> float:
    return float(np.mean([ev[d] for d in OLD]))


# --------------------------------------------------------------------------- #
# aggregation / output
# --------------------------------------------------------------------------- #
def aggregate(records: list[dict]) -> dict:
    arms = {arm: {"old": _summ([r["arms"][arm]["old"] for r in records]),
                  "all": _summ([r["arms"][arm]["all"] for r in records])}
            for arm in ARMS}
    cue_base = {cue: {m: _summ([r["cue_base"][cue][m] for r in records])
                      for m in ("raw", "closed_mlp")}
                for cue in CUE_NAMES}
    archive_ob = {cue: {m: _summ([r["archive_openbook"][cue][m] for r in records])
                        for m in OB_METHODS}
                  for cue in CUE_NAMES}
    memories = {}
    for cfg in CFG_NAMES:
        present = [r for r in records if cfg in r["memories"]]
        entry = {
            "pairs_mean": float(np.mean([r["memories"][cfg]["pairs"] for r in present])),
            "bytes_mean": float(np.mean([r["memories"][cfg]["bytes"] for r in present])),
        }
        for state_name in ("archive", "naive"):
            if f"intact_{state_name}" in present[0]["memories"][cfg]:
                entry[f"intact_{state_name}"] = {
                    m: _summ([r["memories"][cfg][f"intact_{state_name}"][m] for r in present])
                    for m in ("closed", "resid16", "teacher16")
                }
        entry["cues"] = {
            cue: {m: _summ([r["memories"][cfg]["cues"][cue][m] for r in present])
                  for m in ("proto_resid16", "proto_teacher16")}
            for cue in CUE_NAMES
        }
        memories[cfg] = entry
    derived = {k: _summ([r["derived"][k] for r in records])
               for k in sorted(records[0]["derived"])}
    return {
        "config": {
            "seeds": [r["seed"] for r in records], "configs": CFG_NAMES,
            "intact_cfgs": INTACT_CFGS, "knn_k": KNN_K, "pair_bytes": PAIR_BYTES,
            "mlp_steps": MLP_STEPS, "mlp_hidden": MLP_HIDDEN,
            "archive_bytes": 7993 * 12288, "cues": CUE_NAMES,
        },
        "arms": arms, "cue_base": cue_base, "archive_openbook": archive_ob,
        "memories": memories, "derived": derived,
    }


def write_csv(path: Path, agg: dict) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["section", "method", "x", "mean", "std"])
        for arm in ARMS:
            a = agg["arms"][arm]["old"]
            w.writerow(["stream_old_mse", arm, "", f"{a['mean']:.6f}", f"{a['std']:.6f}"])
        for cfg in agg["config"]["intact_cfgs"]:
            m = agg["memories"][cfg]
            for state_name in ("archive", "naive"):
                for meth, s in m[f"intact_{state_name}"].items():
                    w.writerow(["intact_old_mse", f"{cfg}:{state_name}:{meth}", "",
                                f"{s['mean']:.6f}", f"{s['std']:.6f}"])
        for cue in CUE_NAMES:
            w.writerow(["cue_base_mse", "raw", cue,
                        f"{agg['cue_base'][cue]['raw']['mean']:.6f}",
                        f"{agg['cue_base'][cue]['raw']['std']:.6f}"])
            w.writerow(["cue_base_mse", "closed_mlp", cue,
                        f"{agg['cue_base'][cue]['closed_mlp']['mean']:.6f}",
                        f"{agg['cue_base'][cue]['closed_mlp']['std']:.6f}"])
            for m in OB_METHODS:
                s = agg["archive_openbook"][cue][m]
                w.writerow(["archive_openbook_mse", m, cue,
                            f"{s['mean']:.6f}", f"{s['std']:.6f}"])
            for cfg in CFG_NAMES:
                for m, s in agg["memories"][cfg]["cues"][cue].items():
                    w.writerow(["proto_openbook_mse", f"{cfg}:{m}", cue,
                                f"{s['mean']:.6f}", f"{s['std']:.6f}"])
        for k, s in agg["derived"].items():
            w.writerow(["derived", k, "", f"{s['mean']:.6f}", f"{s['std']:.6f}"])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="ATELIER step 12 - The Compressed Open Book (v1.9)")
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"])
    ap.add_argument("--data", default="data/pacs")
    ap.add_argument("--results", default="results/compressed")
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
    print(f"[compressed] device={device} seeds={args.seeds}", flush=True)

    pacs = load_pacs(root / args.data)
    ae = load_canvas(device)
    t0 = time.time()
    L_train = {d: native_latents(ae, pacs["train"][d], device) for d in DOMAINS}
    print(f"[compressed] teacher latents in {time.time() - t0:.1f}s", flush=True)

    t0 = time.time()
    records = []
    for i, seed in enumerate(args.seeds, 1):
        print(f"[compressed] seed {seed} ({i}/{len(args.seeds)})", flush=True)
        records.append(run_seed(seed, pacs, L_train, ae, device))
    total = time.time() - t0

    agg = aggregate(records)
    report = {
        "project": "ATELIER", "stage": "step 12 - the Compressed Open Book (v1.9)",
        "device": str(device), "total_seconds": total, **agg, "per_seed": records,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=float) + "\n")
    write_csv(out_dir / "summary.csv", agg)
    if not args.no_fig:
        try:
            fig_compressed(out_dir, report)
            docs_assets = root / "docs" / "assets"
            if docs_assets.is_dir():
                shutil.copy2(out_dir / "fig_compressed.png", docs_assets / "fig_compressed.png")
        except Exception as exc:  # pragma: no cover
            print(f"[compressed] figure failed: {exc!r}", flush=True)

    print(f"\n================ ATELIER Step 12 — The Compressed Open Book (v1.9) "
          f"(mean ± std over {len(records)} seeds) ================")
    print("A. intact held-out plates, old domains (MSE):")
    for arm in ARMS:
        a = agg["arms"][arm]["old"]
        print(f"  {ARM_LABELS[arm]:<34}{a['mean']:.4f} ± {a['std']:.4f}")
    for cfg in INTACT_CFGS:
        m = agg["memories"][cfg]
        for state_name in ("archive", "naive"):
            e = m[f"intact_{state_name}"]
            print(f"  {cfg} ({m['bytes_mean']/1e6:.2f} MB) on {state_name:<8} Hand: "
                  f"closed {e['closed']['mean']:.4f} | +resid {e['resid16']['mean']:.4f} | "
                  f"teacher-knn {e['teacher16']['mean']:.4f}")
    print("\nB. cued completion, held-out old domains (MSE):")
    print(f"  {'method':<36}" + "".join(f"{c:>10}" for c in CUE_NAMES))
    print(f"  {'raw Hand latent':<36}" +
          "".join(f"{agg['cue_base'][c]['raw']['mean']:>10.4f}" for c in CUE_NAMES))
    print(f"  {'closed-book CompletionHand64':<36}" +
          "".join(f"{agg['cue_base'][c]['closed_mlp']['mean']:>10.4f}" for c in CUE_NAMES))
    for cue in CUE_NAMES:
        pass
    print(f"  {'98.2 MB archive: kNN mean16':<36}" +
          "".join(f"{agg['archive_openbook'][c]['knn_mean16']['mean']:>10.4f}" for c in CUE_NAMES))
    print(f"  {'98.2 MB archive: MLP+resid16':<36}" +
          "".join(f"{agg['archive_openbook'][c]['mlp_resid16']['mean']:>10.4f}" for c in CUE_NAMES))
    for cfg in CFG_NAMES:
        m = agg["memories"][cfg]
        tag = f"{cfg} ({m['bytes_mean']/1e6:.2f} MB)"
        print(f"  {tag + ': teacher-kNN16':<36}" +
              "".join(f"{m['cues'][c]['proto_teacher16']['mean']:>10.4f}" for c in CUE_NAMES))
        print(f"  {tag + ': MLP+resid16':<36}" +
              "".join(f"{m['cues'][c]['proto_resid16']['mean']:>10.4f}" for c in CUE_NAMES))
    print(f"\ntotal {total:.1f}s   results: {out_dir}")


if __name__ == "__main__":
    main()
