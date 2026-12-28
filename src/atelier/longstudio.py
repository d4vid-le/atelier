"""Step 10 - The Long Studio (v1.7): one uninterrupted stream, no task boundaries.

Instead of rooms with declared boundaries, the frozen-canvas studio (TAESD
canvas, taught Eye 170k frozen, plastic Hand 74k, PACS 64x64 RGB) lives through
a single continuous stream of 200 steps x 128 plates = 25,600 presentations.
The stream wanders across the four visual cultures in 11 unequal chunks and
revisits them; no boundary is ever announced to the learner.

Every step, the Hand is corrected on the incoming batch. Three arms:

  online_naive         Hand trains on the 128 incoming plates only
  online_reservoir     Hand trains on 64 incoming + 64 replayed from a 500-pair
                       reservoir (reservoir sampling over unique plates)
  long_studio          Every new unique plate is appended to a hash-chained
                       Archive (raw 64x64 RGB, 12,288 bytes each). Every 5 steps
                       the Period Eye scans the whole Archive, measures how far
                       each plate has fallen (current error minus error when
                       learned) and queues the worst quarter; each step the Hand
                       trains on 64 incoming + 64 plates from that queue.

Retention is evaluated on all four held-out test sets every 20 steps. Archive
integrity is verified from disk at the end of every seed.

Seeds: 3 (0-2).
Usage:
    python -m atelier.longstudio           # ~3 min on MPS after TAESD/PACS cached
Outputs: results/longstudio/{report.json, summary.csv, fig_long.png}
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

from .archive import Archive
from .canvas import (
    EyeCanvas,
    HandAdapter,
    eval_domains,
    load_canvas,
    native_latents,
    train_eye_hand,
)
from .figures import fig_long
from .pacs import ACADEMY_DOMAIN, DOMAINS, ROOM_DOMAINS, load_pacs
from .validate import _seed_all, _summ

SIZE = 64
PLATE_BYTES = SIZE * SIZE * 3
DEFAULT_SEEDS = [0, 1, 2]
ACADEMY_EPOCHS = 20
LR = 1e-3
BATCH = 128                 # plates received per stream step
TRAIN_BATCH = 128           # gradient batch: naive = 128 current; replay arms = 64 current + 64 replay
STREAM_STEPS = 200
RESERVOIR_K = 500
SCAN_EVERY = 5
FALL_TOP_FRAC = 0.25
EVAL_EVERY = 20
CHUNKS = [
    ("photo", 15), ("art_painting", 20), ("cartoon", 18), ("sketch", 25),
    ("photo", 12), ("cartoon", 20), ("sketch", 22), ("art_painting", 18),
    ("photo", 14), ("sketch", 21), ("cartoon", 15),
]
assert sum(n for _, n in CHUNKS) == STREAM_STEPS, sum(n for _, n in CHUNKS)
ARMS = ["online_naive", "online_reservoir", "long_studio"]
ARM_LABELS = {
    "online_naive": "Online naive · no memory",
    "online_reservoir": "Online reservoir · 500 pairs",
    "long_studio": "Long Studio · Archive + Period Eye",
}


# --------------------------------------------------------------------------- #
# stream
# --------------------------------------------------------------------------- #
def make_stream(pacs: dict, seed: int):
    """Deterministic stream of 200 batches (128 plates each); returns [(domain, idx tensor)]."""
    rng = np.random.default_rng(5000 + seed)
    out = []
    for dom, n_steps in CHUNKS:
        n = pacs["train"][dom].shape[0]
        for _ in range(n_steps):
            idx = torch.from_numpy(rng.integers(0, n, size=BATCH).astype(np.int64))
            out.append((dom, idx))
    return out


def _to_u8(plate_float: torch.Tensor) -> np.ndarray:
    x = (plate_float.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
    return x.view(-1).numpy()


# --------------------------------------------------------------------------- #
# the three arms
# --------------------------------------------------------------------------- #
def _new_hand(base_state: dict, device) -> tuple[HandAdapter, torch.optim.Optimizer]:
    hand = HandAdapter().to(device)
    hand.load_state_dict({k: v.to(device) for k, v in base_state.items()})
    hand.train()
    opt = torch.optim.Adam(hand.parameters(), lr=LR)
    return hand, opt


def _step_train(hand, opt, eb, lb):
    loss = F.mse_loss(hand(eb), lb)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()


def run_arm(arm: str, seed: int, stream, E_train, L_train, test, E_test, ae,
            base_state, device, arch_root: Path, log):
    hand, opt = _new_hand(base_state, device)
    rng = np.random.default_rng(7700 + seed)
    curves = []
    half = TRAIN_BATCH // 2
    archive = None
    arch_stats = None

    # reservoir state (reservoir sampling over unique plates)
    res_E = torch.zeros(RESERVOIR_K, 4, 8, 8)
    res_L = torch.zeros(RESERVOIR_K, 4, 8, 8)
    res_count = 0
    n_unique = 0
    seen_keys: set = set()

    # long-studio state
    if arm == "long_studio":
        archive = Archive(arch_root, reset=True, plate_bytes=PLATE_BYTES)
        max_unique = sum(pacs_n for pacs_n in [len(E_train[d]) for d in DOMAINS])
        aE = torch.zeros(max_unique, 4, 8, 8)
        aL = torch.zeros(max_unique, 4, 8, 8)
        a_base = np.zeros(max_unique, dtype=np.float32)
        a_dom = np.zeros(max_unique, dtype=np.int64)
        a_count = 0
        revisit = np.arange(0, dtype=np.int64)

    dom_id = {d: i for i, d in enumerate(DOMAINS)}
    for step, (dom, idx) in enumerate(stream, start=1):
        ec = E_train[dom][idx]          # (128,4,8,8) CPU
        lc = L_train[dom][idx]

        if arm == "online_naive":
            _step_train(hand, opt, ec.to(device), lc.to(device))

        elif arm == "online_reservoir":
            # update reservoir with new unique plates in this batch
            for j in range(BATCH):
                key = (dom, int(idx[j]))
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                n_unique += 1
                if n_unique <= RESERVOIR_K:
                    res_E[res_count] = ec[j]
                    res_L[res_count] = lc[j]
                    res_count += 1
                else:
                    r = int(rng.integers(0, n_unique))
                    if r < RESERVOIR_K:
                        res_E[r] = ec[j]
                        res_L[r] = lc[j]
            # 64 current + 64 reservoir replay
            cur_sel = torch.from_numpy(rng.choice(BATCH, size=half, replace=False))
            rep_sel = torch.from_numpy(rng.integers(0, res_count, size=TRAIN_BATCH - half)) if res_count > 0 else cur_sel
            eb = torch.cat([ec[cur_sel], res_E[rep_sel]], dim=0).to(device)
            lb = torch.cat([lc[cur_sel], res_L[rep_sel]], dim=0).to(device)
            _step_train(hand, opt, eb, lb)

        else:  # long_studio
            # 1. append new unique plates to the Archive and remember their latent + baseline
            new_pos = []
            new_raw = []
            new_meta = []
            for j in range(BATCH):
                key = (dom, int(idx[j]))
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                new_pos.append(j)
                new_raw.append(_to_u8(pacs_train[dom][int(idx[j])]))
                new_meta.append({"period": dom_id[dom], "label": -1, "source": "long-studio"})
            if new_raw:
                with torch.no_grad():
                    hand.eval()
                    en = ec[new_pos].to(device)
                    ln = lc[new_pos].to(device)
                    base_err = ((hand(en) - ln) ** 2).flatten(1).mean(1).cpu().numpy()
                    hand.train()
                k0 = a_count
                k1 = k0 + len(new_pos)
                aE[k0:k1] = ec[new_pos]
                aL[k0:k1] = lc[new_pos]
                a_base[k0:k1] = base_err
                a_dom[k0:k1] = dom_id[dom]
                a_count = k1
                archive.append_batch(np.stack(new_raw), new_meta)

            # 2. Period Eye scan: how far has each archived plate fallen?
            if step % SCAN_EVERY == 0 and a_count > 0:
                with torch.no_grad():
                    hand.eval()
                    cur_err = torch.empty(a_count)
                    for s in range(0, a_count, 1024):
                        end = min(s + 1024, a_count)
                        e_chunk = aE[s:end].to(device)
                        l_chunk = aL[s:end].to(device)
                        cur_err[s:end] = ((hand(e_chunk) - l_chunk) ** 2).flatten(1).mean(1).cpu()
                    hand.train()
                fall = cur_err.numpy() - a_base[:a_count]
                k_top = max(32, int(np.ceil(FALL_TOP_FRAC * a_count)))
                revisit = np.argpartition(-fall, k_top - 1)[:k_top]

            # 3. 64 current + 64 from the Period Eye's revisit queue (or uniform archive early on)
            cur_sel = torch.from_numpy(rng.choice(BATCH, size=half, replace=False))
            pool = revisit if len(revisit) > 0 else np.arange(a_count)
            rep_sel = torch.from_numpy(pool[rng.integers(0, len(pool), size=TRAIN_BATCH - half)])
            eb = torch.cat([ec[cur_sel], aE[rep_sel]], dim=0).to(device)
            lb = torch.cat([lc[cur_sel], aL[rep_sel]], dim=0).to(device)
            _step_train(hand, opt, eb, lb)

        if step % EVAL_EVERY == 0:
            hand.eval()
            ev = eval_domains(ae, hand, E_test, test, device)
            hand.train()
            curves.append({"step": step, "domains": {d: float(ev[d]) for d in DOMAINS},
                           "mean_all": float(np.mean([ev[d] for d in DOMAINS]))})
            log(f"    [{arm}] step {step:>3}  mean={curves[-1]['mean_all']:.4f}  "
                f"photo={ev[DOMAINS[0]]:.4f} art={ev[DOMAINS[1]]:.4f} "
                f"cartoon={ev[DOMAINS[2]]:.4f} sketch={ev[DOMAINS[3]]:.4f}")

    hand.eval()
    if arm == "long_studio":
        v = archive.verify()
        arch_stats = {"plates": len(archive), "plates_unique_streamed": int(a_count),
                      "bytes": len(archive) * PLATE_BYTES, "ok": v["ok"],
                      "head": v["head"], "error": v["error"]}
        log(f"    [long_studio] archive: {arch_stats['plates']} plates, "
            f"{arch_stats['bytes']/1e6:.1f} MB, hash-chain verified={arch_stats['ok']}")
    return curves, arch_stats


def run_seed(seed: int, pacs: dict, L_train: dict, ae, device, runs_dir: Path, log=print) -> dict:
    global pacs_train
    pacs_train = pacs["train"]
    t_seed = time.time()
    _seed_all(seed)
    train, test = pacs["train"], pacs["test"]

    eye = EyeCanvas().to(device)
    hand = HandAdapter().to(device)
    train_eye_hand(eye, hand, train[ACADEMY_DOMAIN], L_train[ACADEMY_DOMAIN],
                   epochs=ACADEMY_EPOCHS, batch=128, lr=LR, seed=100 + seed, device=device)
    for p in eye.parameters():
        p.requires_grad_(False)
    eye.eval()
    E_train = {d: eye(train[d].to(device)).cpu() for d in DOMAINS}
    E_test = {d: eye(test[d].to(device)).cpu() for d in DOMAINS}
    base_state = {k: v.cpu().clone() for k, v in hand.state_dict().items()}
    stream = make_stream(pacs, seed)

    rec: dict = {"seed": seed, "curves": {}, "archive": None, "seconds": {}}
    for arm in ARMS:
        t0 = time.time()
        log(f"  [seed {seed}] arm {arm}")
        curves, arch = run_arm(arm, seed, stream, E_train, L_train, test, E_test, ae,
                               base_state, device, runs_dir / f"longstudio_s{seed}", log)
        rec["curves"][arm] = curves
        if arch is not None:
            rec["archive"] = arch
        rec["seconds"][arm] = time.time() - t0
    rec["seconds"]["seed_total"] = time.time() - t_seed
    # remove the large raw archive after verification (kept only for the hash-chain check)
    shutil.rmtree(runs_dir / f"longstudio_s{seed}", ignore_errors=True)
    log(f"  [seed {seed}] total {rec['seconds']['seed_total']:.1f}s")
    return rec


# --------------------------------------------------------------------------- #
# aggregation / output
# --------------------------------------------------------------------------- #
CHECK_STEPS = list(range(EVAL_EVERY, STREAM_STEPS + 1, EVAL_EVERY))


def aggregate(records: list[dict]) -> dict:
    arms = {}
    for arm in ARMS:
        per_step = []
        for i, step in enumerate(CHECK_STEPS):
            doms = {d: _summ([r["curves"][arm][i]["domains"][d] for r in records]) for d in DOMAINS}
            per_step.append({"step": step, "domains": doms,
                             "mean_all": _summ([r["curves"][arm][i]["mean_all"] for r in records])})
        final = per_step[-1]
        arms[arm] = {"curve": per_step, "final": final,
                     "final_mean_all": final["mean_all"]}
    archives = [r["archive"] for r in records if r["archive"] is not None]
    archive_agg = {
        "plates_mean": float(np.mean([a["plates"] for a in archives])),
        "bytes_mean": float(np.mean([a["bytes"] for a in archives])),
        "all_verified": bool(all(a["ok"] for a in archives)),
    }
    return {
        "config": {"seeds": [r["seed"] for r in records], "stream_steps": STREAM_STEPS,
                   "batch": BATCH, "train_batch": TRAIN_BATCH, "reservoir_k": RESERVOIR_K,
                   "scan_every": SCAN_EVERY, "fall_top_frac": FALL_TOP_FRAC,
                   "eval_every": EVAL_EVERY, "chunks": CHUNKS, "cues_domains": DOMAINS},
        "arms": arms, "archive": archive_agg,
        "old_rooms": [ACADEMY_DOMAIN, ROOM_DOMAINS[0], ROOM_DOMAINS[1]],
    }


def write_csv(path: Path, agg: dict) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["section", "arm", "step_or_domain", "mean", "std"])
        for arm, a in agg["arms"].items():
            for c in a["curve"]:
                w.writerow(["curve_mean_all", arm, c["step"], f"{c['mean_all']['mean']:.6f}",
                            f"{c['mean_all']['std']:.6f}"])
                for d in DOMAINS:
                    w.writerow(["curve_domain", arm, f"{c['step']}:{d}",
                                f"{c['domains'][d]['mean']:.6f}", f"{c['domains'][d]['std']:.6f}"])
            for d in DOMAINS:
                s = a["final"]["domains"][d]
                w.writerow(["final_domain", arm, d, f"{s['mean']:.6f}", f"{s['std']:.6f}"])
    # keep flake happy about DOMAINS import


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="ATELIER step 10 - The Long Studio (v1.7)")
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"])
    ap.add_argument("--data", default="data/pacs")
    ap.add_argument("--results", default="results/longstudio")
    ap.add_argument("--runs", default="runs/longstudio")
    ap.add_argument("--no-fig", action="store_true")
    args = ap.parse_args(argv)

    root = Path(__file__).resolve().parents[2]
    out_dir = root / args.results
    runs_dir = root / args.runs
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)
    if args.device == "cpu":
        device = torch.device("cpu")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"[longstudio] device={device} seeds={args.seeds} steps={STREAM_STEPS}", flush=True)

    pacs = load_pacs(root / args.data)
    ae = load_canvas(device)
    t0 = time.time()
    L_train = {d: native_latents(ae, pacs["train"][d], device) for d in DOMAINS}
    print(f"[longstudio] teacher latents in {time.time() - t0:.1f}s", flush=True)

    t0 = time.time()
    records = []
    for i, seed in enumerate(args.seeds, 1):
        print(f"[longstudio] seed {seed} ({i}/{len(args.seeds)})", flush=True)
        records.append(run_seed(seed, pacs, L_train, ae, device, runs_dir))
    total = time.time() - t0

    agg = aggregate(records)
    report = {
        "project": "ATELIER", "stage": "step 10 - the Long Studio (v1.7)",
        "device": str(device), "total_seconds": total, **agg, "per_seed": records,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=float) + "\n")
    write_csv(out_dir / "summary.csv", agg)
    if not args.no_fig:
        try:
            fig_long(out_dir, report)
            docs_assets = root / "docs" / "assets"
            if docs_assets.is_dir():
                shutil.copy2(out_dir / "fig_long.png", docs_assets / "fig_long.png")
        except Exception as exc:  # pragma: no cover
            print(f"[longstudio] figure failed: {exc!r}", flush=True)

    print(f"\n================ ATELIER Step 10 — The Long Studio (v1.7) "
          f"(mean ± std over {len(records)} seeds) ================")
    print("Final closed-book MSE after 200 continuous steps (mean over 4 domains):")
    for arm in ARMS:
        a = agg["arms"][arm]["final_mean_all"]
        print(f"  {arm:<18}{a['mean']:.4f} ± {a['std']:.4f}")
    print("\nfinal per domain:")
    for arm in ARMS:
        d = agg["arms"][arm]["final"]["domains"]
        print(f"  {arm:<18}" + "  ".join(f"{dom}: {d[dom]['mean']:.4f}" for dom in DOMAINS))
    ar = agg["archive"]
    print(f"\narchive: {ar['plates_mean']:.0f} plates, {ar['bytes_mean']/1e6:.1f} MB, "
          f"hash-chain verified on all seeds={ar['all_verified']}")
    print(f"total {total:.1f}s   results: {out_dir}")


if __name__ == "__main__":
    main()
