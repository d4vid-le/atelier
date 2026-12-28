"""Step 6 - the Frozen Canvas (v1.3): a pretrained decoder as the Renderer.

Step 5's bottleneck was rendering capacity. v1.3 freezes a pretrained canvas
(TAESD, madebyollin/taesd: a 2.45M-param tiny autoencoder trained on images)
and divides the rest of the studio:

  The canvas (frozen)   TAESD decoder - pretrained, never updated
  The Eye (learned)     a small conv encoder (170,212 params) trained in the
                        Academy on photographs, then frozen
  The Hand (plastic)    a residual adapter (74,436 params) that writes Eye
                        latents into the canvas's latent space - the only thing
                        that learns during the stream

Training uses latent distillation: the frozen TAESD encoder is the teacher, and
Eye + Hand learn to predict its latent for the image. Rooms are the same PACS
visual cultures (photo -> art_painting -> cartoon -> sketch) at 64x64 RGB.

  Arms      : naive, reservoir_2000 (interleaved, compute-matched),
              archive (all seen, interleaved), joint_oracle, recovery
  v1.1 test : completion Hand on held-out plates from 64x64 cues

Usage:
    python -m atelier.canvas              # 5 seeds, ~2 min after TAESD download
Outputs: results/canvas/{report.json, summary.csv, fig_canvas.png}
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
import torch.nn as nn
import torch.nn.functional as F

from .figures import fig_canvas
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
from .real import _masked_pixel_nn64
from .validate import _seed_all, _summ

TAESD_ID = "madebyollin/taesd"
DEFAULT_SEEDS = [0, 1, 2, 3, 4]
ACADEMY_EPOCHS = 20
STREAM_EPOCHS = 15
ORACLE_EPOCHS = 15
BATCH = 128
LR = 1e-3
RESERVOIR = 2000
RECOVERY_PASSES = 6
RECOVERY_PER_PERIOD = 300
MLP_STEPS = 3000
MLP_BATCH = 256
MLP_HIDDEN = 512

OLD = [ACADEMY_DOMAIN, ROOM_DOMAINS[0], ROOM_DOMAINS[1]]
ARMS = ["when_learned", "joint_oracle", "archive", "reservoir_2000", "naive",
        "recovery_random"]


# --------------------------------------------------------------------------- #
# studio parts
# --------------------------------------------------------------------------- #
class EyeCanvas(nn.Module):
    """Learned encoder: 64x64 RGB -> 4x8x8 canvas latent (170,212 params)."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1), nn.GELU(),     # 64 -> 32
            nn.Conv2d(32, 64, 4, 2, 1), nn.GELU(),    # 32 -> 16
            nn.Conv2d(64, 128, 4, 2, 1), nn.GELU(),   # 16 -> 8
            nn.Conv2d(128, 4, 3, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x * 2.0 - 1.0)


class HandAdapter(nn.Module):
    """Plastic Hand: residual 1x1-3x3-3x3-1x1 adapter on the canvas latent (74,436 params)."""

    def __init__(self, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(4, hidden, 1), nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, 1, 1), nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, 1, 1), nn.GELU(),
            nn.Conv2d(hidden, 4, 1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return z + self.net(z)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


# --------------------------------------------------------------------------- #
# the frozen canvas (TAESD via diffusers)
# --------------------------------------------------------------------------- #
def load_canvas(device):
    from diffusers import AutoencoderTiny
    ae = AutoencoderTiny.from_pretrained(TAESD_ID).to(device).eval()
    for p in ae.parameters():
        p.requires_grad_(False)
    return ae


@torch.no_grad()
def native_latents(ae, x: torch.Tensor, device, batch: int = 256) -> torch.Tensor:
    """Frozen TAESD encoder as teacher: canonical canvas latents for images in [0,1]."""
    out = []
    for i in range(0, x.shape[0], batch):
        out.append(ae.encode(x[i:i + batch].to(device) * 2.0 - 1.0).latents.cpu())
    return torch.cat(out)


@torch.no_grad()
def render_canvas(ae, z: torch.Tensor, device, batch: int = 256) -> torch.Tensor:
    """Frozen TAESD decoder: canvas-input latents (N,4,8,8) -> images in [0,1] (CPU)."""
    out = []
    for i in range(0, z.shape[0], batch):
        o = ae.decode(z[i:i + batch].to(device)).sample
        out.append((o * 0.5 + 0.5).clamp(0.0, 1.0).cpu())
    return torch.cat(out)


# --------------------------------------------------------------------------- #
# training (latent distillation - no decoder in the loop)
# --------------------------------------------------------------------------- #
def train_eye_hand(eye, hand, x, L, *, epochs, batch, lr, seed, device):
    opt = torch.optim.Adam(list(eye.parameters()) + list(hand.parameters()), lr=lr)
    gen = torch.Generator().manual_seed(seed)
    n = x.shape[0]
    eye.train(); hand.train()
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]                     # CPU indices into CPU tensors
            z = hand(eye(x[idx].to(device)))
            loss = F.mse_loss(z, L[idx].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    eye.eval(); hand.eval()


def train_hand(eye, hand, E, L, *, epochs, batch, lr, seed, device,
               replay_E=None, replay_L=None):
    """Train only the Hand on cached Eye latents E and canvas targets L."""
    eye.eval()
    for p in eye.parameters():
        p.requires_grad_(False)
    opt = torch.optim.Adam(hand.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed)
    n = E.shape[0]
    hand.train()
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, batch):
            ic = perm[i:i + batch]                      # CPU indices into CPU tensors
            eb = E[ic].to(device)
            lb = L[ic].to(device)
            if replay_E is not None:
                m = eb.shape[0]
                ri = torch.randint(0, replay_E.shape[0], (m,), generator=gen)
                eb = torch.cat([eb, replay_E[ri].to(device)], dim=0)
                lb = torch.cat([lb, replay_L[ri].to(device)], dim=0)
            loss = F.mse_loss(hand(eb), lb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    hand.eval()


@torch.no_grad()
def eval_domains(ae, hand, E_test: dict, test: dict, device) -> dict:
    hand.eval()
    out = {}
    for d in DOMAINS:
        z = hand(E_test[d].to(device))
        rec = render_canvas(ae, z, device)
        x = test[d]
        out[d] = float(((rec - x) ** 2).flatten(1).mean(1).mean().item())
    return out


def _record(errs: dict) -> dict:
    return {
        "old_mean": float(np.mean([errs[k] for k in OLD])),
        "all_mean": float(np.mean([errs[k] for k in DOMAINS])),
        "per_domain": {d: float(errs[d]) for d in DOMAINS},
    }


def _train_completion(eye, hand, arch: torch.Tensor, E_arch: torch.Tensor, L_native_arch: torch.Tensor,
                      mu: torch.Tensor, sd: torch.Tensor, *, seed: int, device) -> CompletionHand64:
    """Completion Hand in Hand-latent space: corrupted cue latent -> full plate latent."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = CompletionHand64(d=256, hidden=MLP_HIDDEN).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    mu_d = mu.to(device)
    sd_d = sd.to(device)
    n = arch.shape[0]
    # target full-plate Hand latents (frozen Hand from the archive arm)
    with torch.no_grad():
        z_full = hand(E_arch.to(device)).flatten(1)          # (N, 256)
        z_target = ((z_full - mu_d) / sd_d).detach()
    for _ in range(MLP_STEPS):
        idx = torch.randint(0, n, (MLP_BATCH,), generator=gen)
        xb = arch[idx]                                       # CPU images
        cb = corrupt_plates_64(xb, gen)
        with torch.no_grad():
            e_cue = eye(cb.to(device))
            z_cue = hand(e_cue).flatten(1)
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
def run_seed(seed: int, pacs: dict, L_train: dict, L_test: dict, ae, device, log=print) -> dict:
    t_seed = time.time()
    _seed_all(seed)
    train = pacs["train"]
    test = pacs["test"]
    rec: dict = {"seed": seed, "arms": {}, "seconds": {}}

    # ---- Academy: train Eye + Hand to write photographs into the canvas ----
    t0 = time.time()
    eye = EyeCanvas().to(device)
    hand = HandAdapter().to(device)
    train_eye_hand(eye, hand, train[ACADEMY_DOMAIN], L_train[ACADEMY_DOMAIN],
                   epochs=ACADEMY_EPOCHS, batch=BATCH, lr=LR, seed=100 + seed, device=device)
    for p in eye.parameters():
        p.requires_grad_(False)
    eye.eval()
    # cache frozen-Eye latents and evaluate (canvas decode)
    E_train = {d: eye(train[d].to(device)).cpu() for d in DOMAINS}
    E_test = {d: eye(test[d].to(device)).cpu() for d in DOMAINS}
    init_eval = eval_domains(ae, hand, E_test, test, device)
    rec["seconds"]["academy"] = time.time() - t0
    log(f"  [seed {seed}] academy {rec['seconds']['academy']:.1f}s  "
        f"photo test MSE={init_eval[ACADEMY_DOMAIN]:.4f}")

    # ---- naive: Hand only, 15 epochs per room ------------------------------
    t0 = time.time()
    base_hand_state = {k: v.detach().clone() for k, v in hand.state_dict().items()}
    hist = [init_eval]
    for i, dom in enumerate(ROOM_DOMAINS):
        train_hand(eye, hand, E_train[dom], L_train[dom], epochs=STREAM_EPOCHS,
                   batch=BATCH, lr=LR, seed=1000 + seed * 100 + i, device=device)
        hist.append(eval_domains(ae, hand, E_test, test, device))
        log(f"  [seed {seed}] naive room {dom:<13}: own={hist[-1][dom]:.4f} "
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

    def reset_hand():
        hand.load_state_dict({k: v.to(device) for k, v in base_hand_state.items()})
        hand.eval()

    # ---- reservoir 2,000: interleaved, compute-matched ---------------------
    reset_hand()
    t0 = time.time()
    rng = np.random.default_rng(7100 + seed)
    seen_E = E_train[ACADEMY_DOMAIN].clone()
    seen_L = L_train[ACADEMY_DOMAIN].clone()
    for i, dom in enumerate(ROOM_DOMAINS):
        seen_E = torch.cat([seen_E, E_train[dom]], dim=0)
        seen_L = torch.cat([seen_L, L_train[dom]], dim=0)
        sel = np.sort(rng.choice(seen_E.shape[0], size=RESERVOIR, replace=False))
        train_hand(eye, hand, E_train[dom], L_train[dom], epochs=STREAM_EPOCHS,
                   batch=BATCH, lr=LR, seed=1000 + seed * 100 + i, device=device,
                   replay_E=seen_E[sel], replay_L=seen_L[sel])
    rec["arms"]["reservoir_2000"] = _record(eval_domains(ae, hand, E_test, test, device))
    rec["seconds"]["reservoir_2000"] = time.time() - t0
    log(f"  [seed {seed}] reservoir_2000 {rec['seconds']['reservoir_2000']:.1f}s  "
        f"old={rec['arms']['reservoir_2000']['old_mean']:.4f}")

    # ---- archive: all seen, interleaved ------------------------------------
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
    archive_eval = eval_domains(ae, hand, E_test, test, device)
    rec["arms"]["archive"] = _record(archive_eval)
    rec["seconds"]["archive"] = time.time() - t0
    log(f"  [seed {seed}] archive {rec['seconds']['archive']:.1f}s  "
        f"old={rec['arms']['archive']['old_mean']:.4f}")
    archive_hand_state = {k: v.detach().clone() for k, v in hand.state_dict().items()}

    # ---- joint oracle: Hand sees all four cultures at once -----------------
    reset_hand()
    t0 = time.time()
    all_E = torch.cat([E_train[d] for d in DOMAINS], dim=0)
    all_L = torch.cat([L_train[d] for d in DOMAINS], dim=0)
    train_hand(eye, hand, all_E, all_L, epochs=ORACLE_EPOCHS, batch=BATCH, lr=LR,
               seed=5000 + seed, device=device)
    rec["arms"]["joint_oracle"] = _record(eval_domains(ae, hand, E_test, test, device))
    rec["seconds"]["joint_oracle"] = time.time() - t0
    log(f"  [seed {seed}] joint_oracle {rec['seconds']['joint_oracle']:.1f}s  "
        f"old={rec['arms']['joint_oracle']['old_mean']:.4f}")

    # ---- recovery from the naive final Hand --------------------------------
    reset_hand()
    hand.load_state_dict({k: v.to(device) for k, v in naive_state.items()})
    hand.eval()
    t0 = time.time()
    curve = [_record(eval_domains(ae, hand, E_test, test, device))]
    n_pool = all_E.shape[0]
    for k in range(RECOVERY_PASSES):
        rng_k = np.random.default_rng(4000 + seed * 100 + k)
        kk = RECOVERY_PER_PERIOD * len(DOMAINS)
        idx = np.sort(rng_k.choice(n_pool, size=kk, replace=False))
        train_hand(eye, hand, all_E[idx], all_L[idx], epochs=1, batch=BATCH, lr=LR,
                   seed=3000 + seed * 100 + k, device=device)
        curve.append(_record(eval_domains(ae, hand, E_test, test, device)))
    rec["arms"]["recovery_random"] = curve[-1]
    rec["recovery_curve"] = curve
    rec["seconds"]["recovery"] = time.time() - t0
    log(f"  [seed {seed}] recovery {rec['seconds']['recovery']:.1f}s  old=" +
        " ".join(f"{c['old_mean']:.4f}" for c in curve))

    # ---- v1.1 completion on held-out plates, in Hand-latent space ----------
    t0 = time.time()
    hand.load_state_dict({k: v.to(device) for k, v in archive_hand_state.items()})
    hand.eval()
    arch_imgs = torch.cat([train[d] for d in DOMAINS], dim=0)
    E_arch = torch.cat([E_train[d] for d in DOMAINS], dim=0)
    with torch.no_grad():
        z_arch_flat = hand(E_arch.to(device)).flatten(1).cpu()
    mu = z_arch_flat.mean(0, keepdim=True).to(device)
    sd = (z_arch_flat.std(0, keepdim=True) + 1e-6).to(device)
    L_arch_all = torch.cat([L_train[d] for d in DOMAINS], dim=0)
    mlp = _train_completion(eye, hand, arch_imgs, E_arch, L_arch_all, mu, sd,
                            seed=6000 + seed, device=device)

    intact = {}
    with torch.no_grad():
        for d in DOMAINS:
            z = hand(E_test[d].to(device))
            rec_img = render_canvas(ae, z, device)
            x = test[d]
            intact[d] = float(((rec_img - x) ** 2).flatten(1).mean(1).mean().item())

    def _eval_cue(cue: str, use_mlp: bool) -> dict:
        vals = {}
        with torch.no_grad():
            for d in DOMAINS:
                x = test[d]
                cue_img = make_cue(x, cue)
                e_cue = eye(cue_img.to(device))
                z_cue = hand(e_cue).flatten(1)
                if use_mlp:
                    z_in = (z_cue - mu) / sd
                    z_hat = mlp(z_in) * sd + mu
                else:
                    z_hat = z_cue
                rec_img = render_canvas(ae, z_hat.view(-1, 4, 8, 8), device)
                vals[d] = float(((rec_img - x) ** 2).flatten(1).mean(1).mean().item())
        return vals

    held: dict[str, dict] = {}
    for cue in CUE_NAMES:
        raw = _eval_cue(cue, use_mlp=False)
        mlp_v = _eval_cue(cue, use_mlp=True)
        near = {}
        for d in DOMAINS:
            x = test[d]
            mask = cue_mask(x, cue)
            cue_img = x * mask
            idx = _masked_pixel_nn64(cue_img, arch_imgs, mask, device)
            near_plates = arch_imgs[idx]
            near[d] = float(((near_plates - x.cpu()) ** 2).flatten(1).mean(1).mean().item())
        m = lambda v: float(np.mean([v[k] for k in OLD]))
        a = lambda v: float(np.mean([v[k] for k in DOMAINS]))
        held[cue] = {
            "raw_old": m(raw), "raw_all": a(raw),
            "mlp_old": m(mlp_v), "mlp_all": a(mlp_v),
            "intact_old": m(intact), "intact_all": a(intact),
            "open_near_old": m(near), "open_near_all": a(near),
        }
    rec["held_out"] = held
    rec["seconds"]["completion"] = time.time() - t0
    log(f"  [seed {seed}] held-out completion {rec['seconds']['completion']:.1f}s  " +
        " | ".join(f"{cue}: {held[cue]['mlp_old']:.4f} (raw {held[cue]['raw_old']:.4f}, "
                   f"intact {held[cue]['intact_old']:.4f})" for cue in CUE_NAMES))

    rec["seconds"]["seed_total"] = time.time() - t_seed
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
        }
    held = {}
    for cue in CUE_NAMES:
        held[cue] = {k: _summ([r["held_out"][cue][k] for r in records])
                     for k in records[0]["held_out"][cue]}
    rec_curve = [
        {"old": _summ([r["recovery_curve"][k]["old_mean"] for r in records]),
         "all": _summ([r["recovery_curve"][k]["all_mean"] for r in records])}
        for k in range(RECOVERY_PASSES + 1)
    ]
    derived = {k: _summ([r["derived"][k] for r in records])
               for k in sorted(records[0]["derived"])}
    return {
        "config": {"seeds": [r["seed"] for r in records], "domains": DOMAINS,
                   "academy_domain": ACADEMY_DOMAIN, "rooms": ROOM_DOMAINS,
                   "image_size": 64, "canvas": TAESD_ID, "param_counts": param_counts,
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
            w.writerow(["arm_old_mean", arm, "old(photo,art,cartoon)",
                        f"{a['old']['mean']:.6f}", f"{a['old']['std']:.6f}"])
            w.writerow(["arm_all_mean", arm, "all(4 domains)",
                        f"{a['all']['mean']:.6f}", f"{a['all']['std']:.6f}"])
        for cue, h in agg["held_out"].items():
            for k, s in h.items():
                w.writerow(["held_out_mse", cue, k, f"{s['mean']:.6f}", f"{s['std']:.6f}"])
        for i, c in enumerate(agg["recovery_curve"]):
            w.writerow(["recovery_curve", f"pass_{i}", "old_mean",
                        f"{c['old']['mean']:.6f}", f"{c['old']['std']:.6f}"])
        for k, s in agg["derived"].items():
            w.writerow(["derived", k, "", f"{s['mean']:.6f}", f"{s['std']:.6f}"])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="ATELIER step 6 - the Frozen Canvas (v1.3)")
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"])
    ap.add_argument("--data", default="data/pacs")
    ap.add_argument("--results", default="results/canvas")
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
    print(f"[canvas] device={device} seeds={args.seeds}", flush=True)

    pacs = load_pacs(root / args.data)
    ae = load_canvas(device)

    # parameter counts (canvas frozen, Eye learned in Academy, Hand plastic)
    eye_probe = EyeCanvas()
    hand_probe = HandAdapter()
    param_counts = {
        "canvas_taesd_total": sum(p.numel() for p in ae.parameters()),
        "canvas_decoder": sum(p.numel() for p in ae.decoder.parameters()),
        "eye": count_params(eye_probe),
        "hand": count_params(hand_probe),
    }
    print(f"[canvas] params: {param_counts}", flush=True)

    # teacher latents for train and test plates (frozen TAESD encoder)
    t0 = time.time()
    L_train = {d: native_latents(ae, pacs["train"][d], device) for d in DOMAINS}
    L_test = {d: native_latents(ae, pacs["test"][d], device) for d in DOMAINS}
    print(f"[canvas] teacher latents for 9,992 plates in {time.time() - t0:.1f}s", flush=True)

    t0 = time.time()
    records = []
    for i, seed in enumerate(args.seeds, 1):
        print(f"[canvas] seed {seed} ({i}/{len(args.seeds)})", flush=True)
        records.append(run_seed(seed, pacs, L_train, L_test, ae, device))
    total = time.time() - t0

    agg = aggregate(records, param_counts)
    report = {
        "project": "ATELIER", "stage": "step 6 - the Frozen Canvas (v1.3)",
        "device": str(device), "total_seconds": total, **agg, "per_seed": records,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=float) + "\n")
    write_csv(out_dir / "summary.csv", agg)
    if not args.no_fig:
        try:
            fig_canvas(out_dir, report)
            docs_assets = root / "docs" / "assets"
            if docs_assets.is_dir():
                shutil.copy2(out_dir / "fig_canvas.png", docs_assets / "fig_canvas.png")
        except Exception as exc:  # pragma: no cover
            print(f"[canvas] figure failed: {exc!r}", flush=True)

    print(f"\n================ ATELIER Step 6 — the Frozen Canvas (v1.3) "
          f"(mean ± std over {len(records)} seeds) ================")
    print(f"params: {param_counts}")
    print("A. Closed-book MSE, old domains (photo, art_painting, cartoon)")
    for arm in ARMS:
        a = agg["arms"][arm]["old"]
        print(f"  {arm:<18}{a['mean']:>10.4f} ± {a['std']:<7.4f}")
    print("\nB. Held-out plates — completion MSE, old domains")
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
