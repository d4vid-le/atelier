"""Step 16 - The Learned Open Book (v2.3): distilling the Archive's residual trim
into a parametric corrector that needs no Archive at test time.

Step 9 showed that the 98.2 MB raw Archive helps held-out cue completion only as
a residual: z_open = z_mlp + sum_j w_j (z_full_j - z_mlp_j) over the 16 nearest
archived plates (by masked pixel distance), trimming MSE by 1-5%. Step 12 showed
that 0.14-0.59 MB of prototype latents cannot replace that raw-plate memory at
test time.

v2.3 asks the next question: can the trim be *learned* from the Archive and
distilled into a small parametric corrector, so that at test time no Archive is
needed at all?

  Per seed (64x64 frozen-canvas studio, archive-interleaved stream, 5 seeds):
    1. Train EyeCanvas (frozen after Academy), HandAdapter (archive stream),
       and the closed-book CompletionHand64 MLP exactly as in Step 9.
    2. Split the 7,993 archived plates into a memory split M (80%, 6,394) and a
       query split Q (20%, 1,599; itself 90% train / 10% validation).
    3. For each cue (hole16, hole32, half): compute the Step-9 nearest-16
       residual target for every Q plate using only M (so no self-leakage),
       from latent deltas delta_j = z_full_j - z_mlp_j.
    4. Train a ResidualCorrector MLP([z_cue, z_mlp]) -> residual (512 -> 512 ->
       512 -> 256, 656,640 params, zero-initialised last layer) on the Q-train
       targets, select on Q-val.
    5. Test on the held-out PACS test plates (old domains, never in the
       Archive) with NO Archive present:
         closed_mlp        CompletionHand64 alone
         learned_openbook  CompletionHand64 + ResidualCorrector([z_cue, z_mlp])
         archive_openbook  CompletionHand64 + Step-9 residual from all 7,993
                           raw Archive plates (the 98.2 MB reference)

Seeds: 5 (0-4).
Usage:
    python -m atelier.learnedbook           # ~6-8 min on MPS after TAESD/PACS cached
Outputs: results/learnedbook/{report.json, summary.csv, fig_learnedbook.png}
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
import torch.nn as nn
import torch.nn.functional as F

from .canvas import (
    EyeCanvas,
    HandAdapter,
    eval_domains,
    load_canvas,
    native_latents,
    render_canvas,
    train_eye_hand,
)
from .figures import fig_learnedbook
from .lean import KNN_K, MLP_HIDDEN, train_completion_mlp, train_with_replay, uniform_fn
from .pacs import (
    ACADEMY_DOMAIN,
    CUE_NAMES,
    DOMAINS,
    ROOM_DOMAINS,
    load_pacs,
    make_cue,
)
from .validate import _seed_all, _summ

DEFAULT_SEEDS = [0, 1, 2, 3, 4]
ACADEMY_EPOCHS = 20
STREAM_EPOCHS = 15
BATCH = 128
LR = 1e-3
OLD = [ACADEMY_DOMAIN, ROOM_DOMAINS[0], ROOM_DOMAINS[1]]
MEM_FRAC = 0.8                     # archive memory split M (rest is query split Q)
VAL_FRAC = 0.1                     # validation fraction inside Q
CORR_HIDDEN = 512
CORR_STEPS = 1500
CORR_BATCH = 256
CORR_EVAL_EVERY = 150


class ResidualCorrector(nn.Module):
    """Parametric open book: ([z_cue, z_mlp] 512 -> 512 -> 512 -> 256 residual)."""

    def __init__(self, d_in: int = 512, hidden: int = CORR_HIDDEN, d_out: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, d_out),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# --------------------------------------------------------------------------- #
# feature / residual helpers
# --------------------------------------------------------------------------- #
@torch.no_grad()
def encode_cue_latents(eye, hand, mlp, mu, sd, imgs, cue: str, device,
                       chunk: int = 256) -> tuple[torch.Tensor, torch.Tensor]:
    """For every plate, return the Hand latent of its cued image and the MLP completion latent."""
    z_cues, z_mlps = [], []
    for i in range(0, imgs.shape[0], chunk):
        cb = make_cue(imgs[i:i + chunk], cue).to(device)
        zc = hand(eye(cb)).flatten(1).cpu()
        zm = (mlp((zc.to(device) - mu) / sd) * sd + mu).cpu()
        z_cues.append(zc)
        z_mlps.append(zm)
    return torch.cat(z_cues, dim=0), torch.cat(z_mlps, dim=0)


@torch.no_grad()
def knn_residual(query_imgs: torch.Tensor, mem_imgs: torch.Tensor,
                 mem_delta: np.ndarray, cue: str, device,
                 k: int = KNN_K, chunk: int = 256) -> np.ndarray:
    """Step-9 residual: weighted mean of memory latents' deltas for k nearest raw plates."""
    m = len(mem_imgs)
    mm = mem_imgs if m <= 1024 else mem_imgs[:1]      # mask only needs the shape
    from .pacs import cue_mask
    mask = cue_mask(mm, cue)
    vis = (mask[0].reshape(-1) > 0)
    A = mem_imgs.reshape(mem_imgs.shape[0], -1)[:, vis].to(device).float()
    An = (A * A).sum(1).unsqueeze(0)
    q_imgs = make_cue(query_imgs, cue) if query_imgs.shape[0] else query_imgs
    q_cue = q_imgs
    out = []
    for i in range(0, q_cue.shape[0], chunk):
        f = q_cue[i:i + chunk]
        q = f.reshape(f.shape[0], -1)[:, vis].to(device).float()
        D = (q * q).sum(1, keepdim=True) + An - 2.0 * (q @ A.T)
        negd, idx = torch.topk(-D, min(k, m), dim=1)
        topd = (-negd).clamp_min(0.0).cpu().numpy()
        w = 1.0 / (topd + 1e-6)
        w = w / w.sum(1, keepdims=True)
        corr = (mem_delta[idx.cpu().numpy()] * w[:, :, None]).sum(1)
        out.append(corr.astype(np.float32))
    return np.concatenate(out, axis=0)


def _mse_rendered(ae, z: np.ndarray, x: torch.Tensor, device) -> float:
    with torch.no_grad():
        rec = render_canvas(ae, torch.from_numpy(z).float().view(-1, 4, 8, 8), device)
        return float(((rec - x) ** 2).flatten(1).mean(1).mean().item())


# --------------------------------------------------------------------------- #
# one seed
# --------------------------------------------------------------------------- #
def run_seed(seed: int, pacs: dict, L_train: dict, ae, device, log=print) -> dict:
    t_seed = time.time()
    _seed_all(seed)
    train, test = pacs["train"], pacs["test"]
    rec: dict = {"seed": seed, "held_out": {}, "seconds": {}}

    # ---- studio: Academy -> freeze Eye -> archive-interleaved stream -------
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
    seen_E = E_train[ACADEMY_DOMAIN].clone()
    seen_L = L_train[ACADEMY_DOMAIN].clone()
    for i, dom in enumerate(ROOM_DOMAINS):
        seen_E = torch.cat([seen_E, E_train[dom]], dim=0)
        seen_L = torch.cat([seen_L, L_train[dom]], dim=0)
        train_with_replay(eye, hand, E_train[dom], L_train[dom],
                          uniform_fn(seen_E, seen_L), epochs=STREAM_EPOCHS,
                          batch=BATCH, lr=LR, seed=1000 + seed * 100 + i, device=device)
    hand.eval()
    old_eval = eval_domains(ae, hand, E_test, test, device)
    rec["archive_hand_old_mse"] = float(np.mean([old_eval[d] for d in OLD]))
    rec["seconds"]["studio"] = time.time() - t0

    # ---- closed-book completion MLP (same as Step 9) ------------------------
    t0 = time.time()
    arch_imgs = torch.cat([train[d] for d in DOMAINS], dim=0)
    E_arch = torch.cat([E_train[d] for d in DOMAINS], dim=0)
    with torch.no_grad():
        z_full_arch = hand(E_arch.to(device)).flatten(1).cpu().numpy().astype(np.float32)
    zf_t = torch.from_numpy(z_full_arch)
    mu = zf_t.mean(0, keepdim=True)
    sd = zf_t.std(0, keepdim=True) + 1e-6
    mu_d, sd_d = mu.to(device), sd.to(device)
    mlp = train_completion_mlp(eye, hand, arch_imgs, E_arch, mu, sd,
                               seed=6000 + seed, device=device)
    rec["seconds"]["mlp"] = time.time() - t0
    n_arch = arch_imgs.shape[0]

    # ---- archive split: memory M (80%) vs query Q (20%: 90% train / 10% val) --
    rng = np.random.default_rng(1616 + seed)
    perm = rng.permutation(n_arch)
    n_q = int(round((1.0 - MEM_FRAC) * n_arch))
    q_idx = np.sort(perm[:n_q])
    m_idx = np.sort(perm[n_q:])
    q_perm = rng.permutation(n_q)
    n_val = max(1, int(round(VAL_FRAC * n_q)))
    q_val_idx = np.sort(q_idx[q_perm[:n_val]])
    q_tr_idx = np.sort(q_idx[q_perm[n_val:]])

    # ---- build training data & test features cue by cue -----------------------
    t0 = time.time()
    X_tr, Y_tr, X_va, Y_va = [], [], [], []
    test_feats, test_zmlp = {}, {}
    for cue in CUE_NAMES:
        z_cue_all, z_mlp_all = encode_cue_latents(eye, hand, mlp, mu_d, sd_d,
                                                  arch_imgs, cue, device)
        delta_all = (z_full_arch - z_mlp_all.numpy().astype(np.float32))   # (N, 256)
        feats_all = torch.cat([z_cue_all, z_mlp_all], dim=1)               # (N, 512)
        # targets for Q using memory split M only (no self-leakage)
        mem_imgs = arch_imgs[m_idx]
        corr_q = knn_residual(arch_imgs[q_idx], mem_imgs, delta_all[m_idx], cue, device)
        corr_by_plate = {int(p): corr_q[k] for k, p in enumerate(q_idx)}
        y_tr = np.stack([corr_by_plate[int(p)] for p in q_tr_idx])
        y_va = np.stack([corr_by_plate[int(p)] for p in q_val_idx])
        X_tr.append(feats_all[q_tr_idx]); Y_tr.append(torch.from_numpy(y_tr))
        X_va.append(feats_all[q_val_idx]); Y_va.append(torch.from_numpy(y_va))

        # held-out test features + Step-9 archive reference residual (all 7,993)
        zc_t, zm_t = encode_cue_latents(eye, hand, mlp, mu_d, sd_d,
                                        torch.cat([test[d] for d in OLD], dim=0), cue, device)
        test_feats[cue] = torch.cat([zc_t, zm_t], dim=1)
        test_zmlp[cue] = zm_t.numpy().astype(np.float32)
        ob_corr = knn_residual(torch.cat([test[d] for d in OLD], dim=0),
                               arch_imgs, delta_all, cue, device)
        test_feats[cue + "__ob_corr"] = torch.from_numpy(ob_corr)
    X_tr = torch.cat(X_tr, dim=0); Y_tr = torch.cat(Y_tr, dim=0)
    X_va = torch.cat(X_va, dim=0); Y_va = torch.cat(Y_va, dim=0)
    rec["seconds"]["data"] = time.time() - t0

    # ---- train the ResidualCorrector -----------------------------------------
    t0 = time.time()
    corrector = ResidualCorrector().to(device)
    opt = torch.optim.Adam(corrector.parameters(), lr=LR)
    gen = torch.Generator().manual_seed(7000 + seed)
    Xtr_d, Ytr_d = X_tr.to(device), Y_tr.to(device)
    Xva_d, Yva_d = X_va.to(device), Y_va.to(device)
    best_val, best_step, best_state = float("inf"), 0, None
    for step in range(1, CORR_STEPS + 1):
        idx = torch.randint(0, Xtr_d.shape[0], (CORR_BATCH,), generator=gen)
        pred = corrector(Xtr_d[idx])
        loss = F.mse_loss(pred, Ytr_d[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % CORR_EVAL_EVERY == 0 or step == CORR_STEPS:
            with torch.no_grad():
                v = float(F.mse_loss(corrector(Xva_d), Yva_d).item())
            if v < best_val:
                best_val, best_step = v, step
                best_state = {k: t.clone() for k, t in corrector.state_dict().items()}
    corrector.load_state_dict(best_state)
    corrector.eval()
    rec["corrector"] = {
        "params": sum(p.numel() for p in corrector.parameters()),
        "best_val_mse": best_val, "best_step": best_step, "steps": CORR_STEPS,
        "n_train": int(X_tr.shape[0]), "n_val": int(X_va.shape[0]),
    }
    rec["seconds"]["corrector"] = time.time() - t0

    # ---- evaluate on held-out test plates (old domains) -----------------------
    t0 = time.time()
    n_old_each = [test[d].shape[0] for d in OLD]
    offsets = np.cumsum([0] + n_old_each)
    with torch.no_grad():
        for cue in CUE_NAMES:
            corr_hat = corrector(test_feats[cue].to(device)).cpu().numpy().astype(np.float32)
            z_mlp = test_zmlp[cue]
            z_corr = z_mlp + corr_hat
            z_ob = z_mlp + test_feats[cue + "__ob_corr"].numpy().astype(np.float32)
            mse = {"closed_mlp": {}, "learned_openbook": {}, "archive_openbook": {}}
            for j, d in enumerate(OLD):
                x = test[d]
                sl = slice(offsets[j], offsets[j + 1])
                mse["closed_mlp"][d] = _mse_rendered(ae, z_mlp[sl], x, device)
                mse["learned_openbook"][d] = _mse_rendered(ae, z_corr[sl], x, device)
                mse["archive_openbook"][d] = _mse_rendered(ae, z_ob[sl], x, device)
            row = {m: float(np.mean([mse[m][d] for d in OLD])) for m in mse}
            row["per_domain"] = mse
            base = row["closed_mlp"]
            row["learned_gain_pct"] = 100.0 * (base - row["learned_openbook"]) / base
            row["archive_gain_pct"] = 100.0 * (base - row["archive_openbook"]) / base
            # how much of the archive trim did the student capture?
            denom = base - row["archive_openbook"]
            row["trim_captured_pct"] = (
                100.0 * (base - row["learned_openbook"]) / denom if abs(denom) > 1e-9 else float("nan"))
            rec["held_out"][cue] = row
    rec["seconds"]["eval"] = time.time() - t0
    rec["seconds"]["seed_total"] = time.time() - t_seed
    log(f"  [seed {seed}] archive Hand old={rec['archive_hand_old_mse']:.4f} | "
        + " | ".join(f"{c}: closed {rec['held_out'][c]['closed_mlp']:.4f} "
                     f"learned {rec['held_out'][c]['learned_openbook']:.4f} "
                     f"archive {rec['held_out'][c]['archive_openbook']:.4f}"
                     for c in CUE_NAMES)
        + f" | corr params {rec['corrector']['params']:,} best_step {best_step} "
          f"({rec['seconds']['seed_total']:.1f}s)")
    return rec


# --------------------------------------------------------------------------- #
# aggregation / output
# --------------------------------------------------------------------------- #
METHODS = ["closed_mlp", "learned_openbook", "archive_openbook"]


def aggregate(records: list[dict]) -> dict:
    held = {}
    for cue in CUE_NAMES:
        row = {}
        for m in METHODS:
            row[m] = _summ([r["held_out"][cue][m] for r in records])
        for k in ("learned_gain_pct", "archive_gain_pct", "trim_captured_pct"):
            row[k] = _summ([r["held_out"][cue][k] for r in records])
        row["per_domain"] = {
            m: {d: _summ([r["held_out"][cue]["per_domain"][m][d] for r in records])
                for d in OLD} for m in METHODS}
        held[cue] = row
    return {
        "config": {"seeds": [r["seed"] for r in records], "cues": CUE_NAMES,
                   "knn_k": KNN_K, "mem_frac": MEM_FRAC, "val_frac": VAL_FRAC,
                   "corr_hidden": CORR_HIDDEN, "corr_steps": CORR_STEPS,
                   "corr_batch": CORR_BATCH, "archive_plates": 7993},
        "corrector": {
            "params": records[0]["corrector"]["params"],
            "best_step_mean": float(np.mean([r["corrector"]["best_step"] for r in records])),
        },
        "archive_hand_old_mse": _summ([r["archive_hand_old_mse"] for r in records]),
        "held_out": held,
    }


def write_csv(path: Path, agg: dict) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["section", "cue", "method", "mean", "std"])
        for cue in CUE_NAMES:
            row = agg["held_out"][cue]
            for m in METHODS:
                w.writerow(["held_out_mse", cue, m, f"{row[m]['mean']:.6f}", f"{row[m]['std']:.6f}"])
            for k in ("learned_gain_pct", "archive_gain_pct", "trim_captured_pct"):
                w.writerow(["derived", cue, k, f"{row[k]['mean']:.6f}", f"{row[k]['std']:.6f}"])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="ATELIER step 16 - The Learned Open Book (v2.3)")
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"])
    ap.add_argument("--data", default="data/pacs")
    ap.add_argument("--results", default="results/learnedbook")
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
    print(f"[learnedbook] device={device} seeds={args.seeds}", flush=True)

    pacs = load_pacs(root / args.data)
    ae = load_canvas(device)
    t0 = time.time()
    L_train = {d: native_latents(ae, pacs["train"][d], device) for d in DOMAINS}
    print(f"[learnedbook] teacher latents in {time.time() - t0:.1f}s", flush=True)

    t0 = time.time()
    records = []
    for i, seed in enumerate(args.seeds, 1):
        print(f"[learnedbook] seed {seed} ({i}/{len(args.seeds)})", flush=True)
        records.append(run_seed(seed, pacs, L_train, ae, device))
    total = time.time() - t0

    agg = aggregate(records)
    report = {
        "project": "ATELIER", "stage": "step 16 - the Learned Open Book (v2.3)",
        "device": str(device), "total_seconds": total, **agg, "per_seed": records,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=float) + "\n")
    write_csv(out_dir / "summary.csv", agg)
    if not args.no_fig:
        try:
            fig_learnedbook(out_dir, report)
            docs_assets = root / "docs" / "assets"
            if docs_assets.is_dir():
                shutil.copy2(out_dir / "fig_learnedbook.png", docs_assets / "fig_learnedbook.png")
        except Exception as exc:  # pragma: no cover
            print(f"[learnedbook] figure failed: {exc!r}", flush=True)

    print(f"\n================ ATELIER Step 16 — The Learned Open Book (v2.3) "
          f"(mean ± std over {len(records)} seeds) ================")
    print(f"corrector: {agg['corrector']['params']:,} params, best step {agg['corrector']['best_step_mean']:.0f}")
    print(f"archive Hand old MSE: {agg['archive_hand_old_mse']['mean']:.4f} ± "
          f"{agg['archive_hand_old_mse']['std']:.4f}")
    for cue in CUE_NAMES:
        r = agg["held_out"][cue]
        print(f"  {cue:<7} closed MLP {r['closed_mlp']['mean']:.4f} | learned open book "
              f"{r['learned_openbook']['mean']:.4f} ({r['learned_gain_pct']['mean']:+.2f}%) | "
              f"Archive {r['archive_openbook']['mean']:.4f} ({r['archive_gain_pct']['mean']:+.2f}%) | "
              f"trim captured {r['trim_captured_pct']['mean']:.0f}%")
    print(f"\ntotal {total:.1f}s   results: {out_dir}")


if __name__ == "__main__":
    main()
