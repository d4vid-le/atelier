"""Step 14 - The Full Plate (v2.1): the frozen-canvas studio at 256x256 RGB.

PACS images are natively 227x227; v1.5 stopped at 128x128. v2.1 runs the same
frozen-canvas architecture at 256x256: the fully-convolutional TAESD canvas
(latent 4x32x32 = 4,096 dims), the taught EyeCanvas encoder (170,212 params,
frozen after the Academy), the plastic HandAdapter (74,436 params). Memory
accounting scales accordingly: 32,768 bytes per latent pair (E + L, float32),
196,608 bytes per raw 256x256 RGB plate.

  Academy : photo (1,337 plates, 20 epochs)
  Rooms   : art_painting -> cartoon -> sketch (12 epochs each)
  Arms    : naive, reservoir_500 (16.4 MB), archive_raw (1.57 GB accounting),
            joint_oracle, recovery_prototypes (10.5 MB, K = 320, 6 passes;
            scored at pass 0, pass 1 and pass 6)
  Held-out completion from 256x256 cues: centre hole 64x64 (6%), centre hole
  128x128 (25%), lower half (50%). CompletionHand64 is 4,096 -> 512 -> 512 ->
  4,096 (4.46M params) trained on random 256x256 corruptions.

Seeds: 3 (0-2).
Usage:
    python -m atelier.fullplate          # ~18 min on MPS after PACS/TAESD cached
Outputs: results/fullplate/{report.json, summary.csv, fig_fullplate.png}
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
    train_hand,
)
from .cost import build_prototypes
from .figures import fig_fullplate
from .pacs import (
    ACADEMY_DOMAIN,
    DOMAINS,
    ROOM_DOMAINS,
    CompletionHand64,
    load_pacs,
)
from .validate import _seed_all, _summ

SIZE = 256
LATENT_HW = 32                      # 4 x 32 x 32 canvas latent
PAIR_BYTES = 2 * 4 * LATENT_HW * LATENT_HW * 4      # E + L, float32 = 32,768 B
RAW_PLATE_BYTES = SIZE * SIZE * 3                   # uint8 RGB = 196,608 B
ARCHIVE_BYTES = 7993 * RAW_PLATE_BYTES
DEFAULT_SEEDS = [0, 1, 2]
ACADEMY_EPOCHS = 20
STREAM_EPOCHS = 12
ORACLE_EPOCHS = 12
BATCH = 128
LR = 1e-3
RESERVOIR_KS = [500]
PROTOTYPE_K = 320
RECOVERY_PASSES = 6
RECOVERY_PER_PERIOD = 300
MLP_STEPS = 1200
MLP_BATCH = 128
MLP_HIDDEN = 512
CUES = ["hole64", "hole128", "half"]
CUE_BOXES = {"hole64": (96, 160, 96, 160),
             "hole128": (64, 192, 64, 192),
             "half": (128, 256, 0, 256)}

OLD = [ACADEMY_DOMAIN, ROOM_DOMAINS[0], ROOM_DOMAINS[1]]
ARMS = ["when_learned", "joint_oracle", "archive_raw", "reservoir_500",
        "recovery_prototypes", "naive"]

MEMORY_BYTES = {
    "when_learned": 0, "joint_oracle": 0, "naive": 0,
    "reservoir_500": RESERVOIR_KS[0] * PAIR_BYTES,
    "archive_raw": ARCHIVE_BYTES,
    "recovery_prototypes": PROTOTYPE_K * PAIR_BYTES,
}


# --------------------------------------------------------------------------- #
# 256x256 cues and corruptions
# --------------------------------------------------------------------------- #
def cue_mask256(x: torch.Tensor, cue: str) -> torch.Tensor:
    r0, r1, c0, c1 = CUE_BOXES[cue]
    m = torch.ones_like(x)
    m[:, :, r0:r1, c0:c1] = 0.0
    return m


def make_cue256(x: torch.Tensor, cue: str) -> torch.Tensor:
    return x * cue_mask256(x, cue)


def corrupt_plates_256(plates: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Random occlusions at 256x256: holes, halves, one block, two blocks, small hole."""
    out = plates.clone()
    b = out.shape[0]
    ts = torch.randint(0, 5, (b,), generator=gen)
    for i in range(b):
        t = int(ts[i])
        if t == 0:      # centre square hole, side 48..144
            s = int(torch.randint(48, 145, (1,), generator=gen))
            a = (256 - s) // 2
            out[i, :, a:a + s, a:a + s] = 0.0
        elif t == 1:    # one half missing (4 sides)
            side = int(torch.randint(0, 4, (1,), generator=gen))
            if side == 0:
                out[i, :, 128:, :] = 0.0
            elif side == 1:
                out[i, :, :128, :] = 0.0
            elif side == 2:
                out[i, :, :, 128:] = 0.0
            else:
                out[i, :, :, :128] = 0.0
        elif t == 2:    # one random block, side 64..144
            s = int(torch.randint(64, 145, (1,), generator=gen))
            x = int(torch.randint(0, 256 - s + 1, (1,), generator=gen))
            y = int(torch.randint(0, 256 - s + 1, (1,), generator=gen))
            out[i, :, y:y + s, x:x + s] = 0.0
        elif t == 3:    # two random blocks, side 48..96
            for _ in range(2):
                s = int(torch.randint(48, 97, (1,), generator=gen))
                x = int(torch.randint(0, 256 - s + 1, (1,), generator=gen))
                y = int(torch.randint(0, 256 - s + 1, (1,), generator=gen))
                out[i, :, y:y + s, x:x + s] = 0.0
        else:           # small centre hole, side 32..64
            s = int(torch.randint(32, 65, (1,), generator=gen))
            a = (256 - s) // 2
            out[i, :, a:a + s, a:a + s] = 0.0
    return out


# --------------------------------------------------------------------------- #
# completion Hand at 256 (4,096-d latent space)
# --------------------------------------------------------------------------- #
def _train_completion256(eye, hand, arch: torch.Tensor, E_arch: torch.Tensor,
                         mu: torch.Tensor, sd: torch.Tensor, *, seed: int, device):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = CompletionHand64(d=4 * LATENT_HW * LATENT_HW, hidden=MLP_HIDDEN).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    mu_d, sd_d = mu.to(device), sd.to(device)
    with torch.no_grad():
        z_full = hand(E_arch.to(device)).flatten(1)
        z_target = ((z_full - mu_d) / sd_d).detach()
    n = arch.shape[0]
    for _ in range(MLP_STEPS):
        idx = torch.randint(0, n, (MLP_BATCH,), generator=gen)
        cb = corrupt_plates_256(arch[idx], gen)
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
        train_hand(eye, hand, E_train[dom], L_train[dom], epochs=STREAM_EPOCHS,
                   batch=BATCH, lr=LR, seed=1000 + seed * 100 + i, device=device)
        hist.append(eval_now())
        log(f"  [seed {seed}] naive {dom:<13}: own={hist[-1][dom]:.4f} "
            f"photo={hist[-1][ACADEMY_DOMAIN]:.4f}")
    naive_state = {k: v.detach().clone() for k, v in hand.state_dict().items()}
    when_learned = {ACADEMY_DOMAIN: init_eval[ACADEMY_DOMAIN],
                    **{dom: hist[i + 1][dom] for i, dom in enumerate(ROOM_DOMAINS)}}
    rec["arms"]["naive"] = _record(hist[-1])
    rec["arms"]["when_learned"] = _record(when_learned)
    rec["seconds"]["naive"] = time.time() - t0
    log(f"  [seed {seed}] naive {rec['seconds']['naive']:.1f}s  "
        f"old={rec['arms']['naive']['old_mean']:.4f}")

    # ---- joint oracle ------------------------------------------------------
    reset_hand()
    t0 = time.time()
    all_E = torch.cat([E_train[d] for d in DOMAINS], dim=0)
    all_L = torch.cat([L_train[d] for d in DOMAINS], dim=0)
    train_hand(eye, hand, all_E, all_L, epochs=ORACLE_EPOCHS, batch=BATCH, lr=LR,
               seed=5000 + seed, device=device)
    rec["arms"]["joint_oracle"] = _record(eval_now())
    rec["seconds"]["joint_oracle"] = time.time() - t0
    log(f"  [seed {seed}] joint_oracle {rec['seconds']['joint_oracle']:.1f}s  "
        f"old={rec['arms']['joint_oracle']['old_mean']:.4f}")

    # ---- reservoirs (latent pairs) ------------------------------------------
    for k in RESERVOIR_KS:
        reset_hand()
        rng = np.random.default_rng(7100 + seed + k)
        seen_E = E_train[ACADEMY_DOMAIN].clone()
        seen_L = L_train[ACADEMY_DOMAIN].clone()
        t0 = time.time()
        for i, dom in enumerate(ROOM_DOMAINS):
            seen_E = torch.cat([seen_E, E_train[dom]], dim=0)
            seen_L = torch.cat([seen_L, L_train[dom]], dim=0)
            sel = np.sort(rng.choice(seen_E.shape[0], size=min(k, seen_E.shape[0]), replace=False))
            train_hand(eye, hand, E_train[dom], L_train[dom], epochs=STREAM_EPOCHS,
                       batch=BATCH, lr=LR, seed=1000 + seed * 100 + i, device=device,
                       replay_E=seen_E[sel], replay_L=seen_L[sel])
        rec["arms"][f"reservoir_{k}"] = _record(eval_now())
        rec["seconds"][f"reservoir_{k}"] = time.time() - t0
        log(f"  [seed {seed}] reservoir_{k} {rec['seconds'][f'reservoir_{k}']:.1f}s  "
            f"old={rec['arms'][f'reservoir_{k}']['old_mean']:.4f}")

    # ---- archive (all seen, raw accounting) ----------------------------------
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
    log(f"  [seed {seed}] archive_raw {rec['seconds']['archive_raw']:.1f}s  "
        f"old={rec['arms']['archive_raw']['old_mean']:.4f}")
    archive_hand_state = {k: v.detach().clone() for k, v in hand.state_dict().items()}

    # ---- recovery from naive using prototypes (K = 320, 10.5 MB) -------------
    t0 = time.time()
    proto_E, proto_L = {}, {}
    m = max(1, PROTOTYPE_K // len(DOMAINS))
    for di, dom in enumerate([ACADEMY_DOMAIN] + ROOM_DOMAINS):
        pe, pl = build_prototypes(E_train[dom], L_train[dom], m,
                                  seed=seed * 1000 + PROTOTYPE_K * 10 + di)
        proto_E[dom], proto_L[dom] = pe, pl
    reset_hand()
    hand.load_state_dict({k: v.to(device) for k, v in naive_state.items()})
    hand.eval()
    pool_E = torch.cat([proto_E[d] for d in [ACADEMY_DOMAIN] + ROOM_DOMAINS], dim=0)
    pool_L = torch.cat([proto_L[d] for d in [ACADEMY_DOMAIN] + ROOM_DOMAINS], dim=0)
    n_proto = pool_E.shape[0]
    # pass 0 is the naive final state (already recorded); score passes 1 and 6
    curve = [rec["arms"]["naive"]]
    curve_passes = [0]
    for k in range(1, RECOVERY_PASSES + 1):
        rng_k = np.random.default_rng(4000 + seed * 100 + k)
        kk = RECOVERY_PER_PERIOD * len(DOMAINS)
        idx = torch.from_numpy(rng_k.integers(0, n_proto, size=kk))
        train_hand(eye, hand, pool_E[idx], pool_L[idx], epochs=1, batch=BATCH, lr=LR,
                   seed=3000 + seed * 100 + k, device=device)
        if k in (1, RECOVERY_PASSES):
            curve.append(_record(eval_now()))
            curve_passes.append(k)
    rec["arms"]["recovery_prototypes"] = curve[-1]
    rec["recovery_curve"] = curve
    rec["recovery_passes"] = curve_passes
    rec["seconds"]["recovery_prototypes"] = time.time() - t0
    log(f"  [seed {seed}] recovery prototypes {rec['seconds']['recovery_prototypes']:.1f}s  "
        f"old=" + " ".join(f"p{p}:{c['old_mean']:.4f}" for p, c in zip(curve_passes, curve)))

    # ---- held-out completion at 256x256 (old domains) ------------------------
    t0 = time.time()
    hand.load_state_dict({k: v.to(device) for k, v in archive_hand_state.items()})
    hand.eval()
    arch_imgs = torch.cat([train[d] for d in DOMAINS], dim=0)
    E_arch = torch.cat([E_train[d] for d in DOMAINS], dim=0)
    with torch.no_grad():
        z_arch_flat = hand(E_arch.to(device)).flatten(1).cpu()
    mu = z_arch_flat.mean(0, keepdim=True).to(device)
    sd = (z_arch_flat.std(0, keepdim=True) + 1e-6).to(device)
    mlp = _train_completion256(eye, hand, arch_imgs, E_arch, mu, sd,
                               seed=6000 + seed, device=device)

    def mse(rec_img, x):
        return float(((rec_img - x) ** 2).flatten(1).mean(1).mean().item())

    intact = {}
    with torch.no_grad():
        for d in OLD:
            x = test[d]
            rec_img = render_canvas(ae, hand(eye(x.to(device))), device)
            intact[d] = mse(rec_img, x)

    held = {}
    with torch.no_grad():
        for cue in CUES:
            raw_v, mlp_v = {}, {}
            for d in OLD:
                x = test[d]
                cue_img = make_cue256(x, cue)
                z_cue = hand(eye(cue_img.to(device))).flatten(1)
                z_in = (z_cue - mu) / sd
                z_hat = mlp(z_in) * sd + mu
                raw_img = render_canvas(ae, z_cue.view(-1, 4, LATENT_HW, LATENT_HW), device)
                mlp_img = render_canvas(ae, z_hat.view(-1, 4, LATENT_HW, LATENT_HW), device)
                raw_v[d] = mse(raw_img, x)
                mlp_v[d] = mse(mlp_img, x)
            mean_old = lambda v: float(np.mean([v[d] for d in OLD]))
            held[cue] = {"raw_old": mean_old(raw_v), "mlp_old": mean_old(mlp_v),
                         "intact_old": mean_old(intact)}
    rec["held_out"] = held
    rec["seconds"]["completion"] = time.time() - t0
    log(f"  [seed {seed}] completion {rec['seconds']['completion']:.1f}s  " +
        " | ".join(f"{cue}: {held[cue]['mlp_old']:.4f} (raw {held[cue]['raw_old']:.4f}, "
                   f"intact {held[cue]['intact_old']:.4f})" for cue in CUES))

    rec["seconds"]["seed_total"] = time.time() - t_seed
    floor_old = rec["arms"]["when_learned"]["old_mean"]
    naive_old = rec["arms"]["naive"]["old_mean"]
    gap = naive_old - floor_old
    d = {"forgetting_factor_naive": naive_old / floor_old if floor_old > 0 else float("nan")}
    for arm in ("archive_raw", "reservoir_500"):
        d[f"{arm}_gap_avoided"] = (naive_old - rec["arms"][arm]["old_mean"]) / gap if gap > 0 else float("nan")
    d["recovery_pass1_gap_closed"] = (naive_old - curve[1]["old_mean"]) / gap if gap > 0 else float("nan")
    d["recovery_final_gap_closed"] = (naive_old - curve[-1]["old_mean"]) / gap if gap > 0 else float("nan")
    rec["derived"] = d
    rec["recovery_gap_curve"] = [
        (naive_old - c["old_mean"]) / gap if gap > 0 else float("nan") for c in curve
    ]
    log(f"  [seed {seed}] total {rec['seconds']['seed_total']:.1f}s")
    return rec


# --------------------------------------------------------------------------- #
# aggregation / output
# --------------------------------------------------------------------------- #
def aggregate(records: list[dict], param_counts: dict) -> dict:
    arms = {}
    for arm in ARMS:
        arms[arm] = {
            "old": _summ([r["arms"][arm]["old_mean"] for r in records]),
            "all": _summ([r["arms"][arm]["all_mean"] for r in records]),
            "per_domain": {d: _summ([r["arms"][arm]["per_domain"][d] for r in records])
                           for d in DOMAINS},
            "memory_bytes": MEMORY_BYTES[arm],
        }
    held = {cue: {k: _summ([r["held_out"][cue][k] for r in records])
                  for k in records[0]["held_out"][cue]} for cue in CUES}
    passes = records[0]["recovery_passes"]
    rec_curve = [{"pass": p,
                  "old": _summ([r["recovery_curve"][i]["old_mean"] for r in records]),
                  "all": _summ([r["recovery_curve"][i]["all_mean"] for r in records])}
                 for i, p in enumerate(passes)]
    gap_curve = [_summ([r["recovery_gap_curve"][i] for r in records])
                 for i in range(len(passes))]
    derived = {k: _summ([r["derived"][k] for r in records])
               for k in sorted(records[0]["derived"])}
    return {
        "config": {"seeds": [r["seed"] for r in records], "domains": DOMAINS,
                   "academy_domain": ACADEMY_DOMAIN, "rooms": ROOM_DOMAINS,
                   "image_size": SIZE, "latent": [4, LATENT_HW, LATENT_HW],
                   "param_counts": param_counts, "pair_bytes": PAIR_BYTES,
                   "raw_plate_bytes": RAW_PLATE_BYTES, "archive_bytes": ARCHIVE_BYTES,
                   "reservoir_ks": RESERVOIR_KS, "prototype_k": PROTOTYPE_K,
                   "academy_epochs": ACADEMY_EPOCHS, "stream_epochs": STREAM_EPOCHS,
                   "oracle_epochs": ORACLE_EPOCHS, "mlp_steps": MLP_STEPS,
                   "cues": CUES},
        "arms": arms, "held_out": held, "recovery_curve": rec_curve,
        "recovery_gap_curve": gap_curve, "derived": derived, "old_domains": OLD,
    }


def write_csv(path: Path, agg: dict) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["section", "arm_or_cue", "sub", "memory_mb", "old_mean", "old_std",
                    "all_mean", "all_std"])
        for arm, a in agg["arms"].items():
            w.writerow(["arm", arm, "old_domains", f"{a['memory_bytes']/1e6:.3f}",
                        f"{a['old']['mean']:.6f}", f"{a['old']['std']:.6f}",
                        f"{a['all']['mean']:.6f}", f"{a['all']['std']:.6f}"])
        for cue, h in agg["held_out"].items():
            w.writerow(["held_out_mse", cue, "raw_old", "", f"{h['raw_old']['mean']:.6f}",
                        f"{h['raw_old']['std']:.6f}", "", ""])
            w.writerow(["held_out_mse", cue, "mlp_old", "", f"{h['mlp_old']['mean']:.6f}",
                        f"{h['mlp_old']['std']:.6f}", "", ""])
            w.writerow(["held_out_mse", cue, "intact_old", "", f"{h['intact_old']['mean']:.6f}",
                        f"{h['intact_old']['std']:.6f}", "", ""])
        for c in agg["recovery_curve"]:
            w.writerow(["recovery_curve", f"pass_{c['pass']}", "old_mean", "",
                        f"{c['old']['mean']:.6f}", f"{c['old']['std']:.6f}", "", ""])
        for k, s in agg["derived"].items():
            w.writerow(["derived", k, "", "", f"{s['mean']:.6f}", f"{s['std']:.6f}", "", ""])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="ATELIER step 14 - the Full Plate (v2.1, 256x256)")
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"])
    ap.add_argument("--data", default="data/pacs")
    ap.add_argument("--results", default="results/fullplate")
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
    print(f"[fullplate] device={device} seeds={args.seeds}", flush=True)

    t0 = time.time()
    pacs = load_pacs(root / args.data, size=SIZE)
    print(f"[fullplate] plates loaded in {time.time() - t0:.1f}s", flush=True)
    ae = load_canvas(device)
    param_counts = {
        "canvas_taesd_total": sum(p.numel() for p in ae.parameters()),
        "canvas_decoder": sum(p.numel() for p in ae.decoder.parameters()),
        "eye": sum(p.numel() for p in EyeCanvas().parameters()),
        "hand": sum(p.numel() for p in HandAdapter().parameters()),
        "completion_mlp": sum(p.numel() for p in CompletionHand64(
            d=4 * LATENT_HW * LATENT_HW, hidden=MLP_HIDDEN).parameters()),
    }
    print(f"[fullplate] params: {param_counts}", flush=True)
    t0 = time.time()
    L_train = {d: native_latents(ae, pacs["train"][d], device) for d in DOMAINS}
    print(f"[fullplate] teacher latents 256x256 in {time.time() - t0:.1f}s", flush=True)

    t0 = time.time()
    records = []
    for i, seed in enumerate(args.seeds, 1):
        print(f"[fullplate] seed {seed} ({i}/{len(args.seeds)})", flush=True)
        records.append(run_seed(seed, pacs, L_train, ae, device))
    total = time.time() - t0

    agg = aggregate(records, param_counts)
    report = {
        "project": "ATELIER", "stage": "step 14 - the Full Plate (v2.1, 256x256 RGB)",
        "device": str(device), "total_seconds": total, **agg, "per_seed": records,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=float) + "\n")
    write_csv(out_dir / "summary.csv", agg)
    if not args.no_fig:
        try:
            fig_fullplate(out_dir, report)
            docs_assets = root / "docs" / "assets"
            if docs_assets.is_dir():
                shutil.copy2(out_dir / "fig_fullplate.png", docs_assets / "fig_fullplate.png")
        except Exception as exc:  # pragma: no cover
            print(f"[fullplate] figure failed: {exc!r}", flush=True)

    print(f"\n================ ATELIER Step 14 — The Full Plate (v2.1, 256x256 RGB) "
          f"(mean ± std over {len(records)} seeds) ================")
    for arm in ["when_learned", "joint_oracle", "archive_raw", "reservoir_500",
                "recovery_prototypes", "naive"]:
        a = agg["arms"][arm]
        print(f"  {arm:<22}{a['old']['mean']:.4f} ± {a['old']['std']:.4f}   "
              f"all {a['all']['mean']:.4f} ± {a['all']['std']:.4f}")
    for cue in CUES:
        h = agg["held_out"][cue]
        print(f"  {cue:<9} raw {h['raw_old']['mean']:.4f}  mlp {h['mlp_old']['mean']:.4f}  "
              f"intact {h['intact_old']['mean']:.4f}")
    for k, s in agg["derived"].items():
        print(f"  {k:<38}{s['mean']:.4f} ± {s['std']:.4f}")
    print(f"\ntotal {total:.1f}s   results: {out_dir}")


if __name__ == "__main__":
    main()
