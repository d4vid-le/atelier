"""Run the ATELIER prototype end to end.

    Academy (one static moment)  ->  Naive arm  ->  Atelier arm  ->  Recovery

Outputs go to ``results/`` (figures, samples, report.json) and ``runs/``
(downloaded data is in ``data/``; archive and checkpoints in ``runs/``).
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import config as C
from .archive import PLATE_BYTES, Archive
from .data import CLASS_NAMES, load_data
from .engine import (
    clone_hand,
    evaluate_periods,
    per_plate_errors,
    render_plates,
    train_academy,
    train_schema,
)
from .figures import make_all
from .models import Academy, count_parameters
from .salon import plates_to_tensor, select_period_eye, select_random


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def seed_all(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def pick_device(name: str = "auto") -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name in ("auto", "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def to_u8(plates: torch.Tensor) -> np.ndarray:
    """(N,1,28,28) float in [0,1] -> (N,784) uint8, for the archive."""
    x = plates.detach().cpu().clamp(0.0, 1.0) * 255.0
    return x.round().to(torch.uint8).view(x.shape[0], -1).numpy()


def correct_to_array(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().numpy()


def save_sample_png(arr: np.ndarray, path: Path, size: int = 420) -> None:
    img = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8), mode="L")
    img = img.resize((size, size), Image.LANCZOS)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def mean_on(errs: dict, periods) -> float:
    return float(np.mean([errs[p] for p in periods]))


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Run the ATELIER prototype end to end")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results")
    ap.add_argument("--runs", default="runs")
    args = ap.parse_args(argv)

    root = Path(__file__).resolve().parents[2]
    data_dir = root / args.data
    results_dir = root / args.results
    runs_dir = root / args.runs
    docs_assets = root / "docs" / "assets"
    samples_dir = results_dir / "samples"
    for d in (results_dir, runs_dir, samples_dir):
        d.mkdir(parents=True, exist_ok=True)

    timings: dict[str, float] = {}
    wall_start = time.time()
    device = pick_device(args.device)
    print(f"[atelier] device={device}", flush=True)
    seed_all(0)

    # ------------------------------------------------------------------ data
    t0 = time.time()
    data = load_data(data_dir, device)
    test_plates = data["test_plates"]
    stream_plates = data["stream_plates"]
    sample_pos = data["sample_pos"]
    sample_label = int(data["test_labels"][sample_pos])
    sample_plate = {p: test_plates[p][sample_pos:sample_pos + 1] for p in range(C.NUM_PERIODS)}
    y_stream = data["y_train"][data["stream_idx"]].numpy()
    timings["data"] = time.time() - t0
    print(f"[atelier] data ready: {C.STREAM_N} recurring garments in {C.NUM_PERIODS} conventions, "
          f"triptych object = {CLASS_NAMES[sample_label]}", flush=True)

    # --------------------------------------------------------------- academy
    t0 = time.time()
    print("[atelier] the Academy: training Eye + base Renderer once on upright plates", flush=True)
    academy = Academy().to(device)
    train_academy(
        academy, data["academy_plates"], epochs=C.ACADEMY_EPOCHS,
        batch_size=C.ACADEMY_BATCH, lr=C.ACADEMY_LR, seed=100, device=device,
    )
    eye = academy.eye.eval()
    eye.requires_grad_(False)
    base_hand = academy.hand.eval()
    torch.save({"eye": eye.state_dict(), "hand": base_hand.state_dict()}, runs_dir / "academy.pt")
    init_eval = evaluate_periods(eye, base_hand, test_plates)
    # Each plate's error on the day it is learned: the baseline the Period Eye
    # subtracts later to measure how far a plate has fallen.
    baseline0 = per_plate_errors(eye, base_hand, stream_plates[0].to(device)).cpu().numpy()
    timings["academy"] = time.time() - t0
    print(f"[atelier] academy done in {timings['academy']:.1f}s  "
          f"P0 error={init_eval[0]:.4f}  (P5 error={init_eval[5]:.4f})", flush=True)

    # ------------------------------------------------------------ naive arm
    t0 = time.time()
    print("[atelier] NAIVE arm: one shared hand, no archive — the rooms arrive one by one", flush=True)
    hand_naive = clone_hand(base_hand).to(device)
    naive_hist: list[dict[int, float]] = [dict(init_eval)]
    as_learned: dict[int, np.ndarray] = {
        0: correct_to_array(render_plates(eye, hand_naive, sample_plate[0])[0, 0])
    }
    for p in C.STREAM_PERIODS:
        train_schema(
            eye, hand_naive, stream_plates[p], epochs=C.STREAM_EPOCHS,
            batch_size=C.STREAM_BATCH, lr=C.STREAM_LR, seed=200 + p, device=device,
        )
        ev = evaluate_periods(eye, hand_naive, test_plates)
        naive_hist.append(ev)
        as_learned[p] = correct_to_array(render_plates(eye, hand_naive, sample_plate[p])[0, 0])
        print(f"  room {p} ({C.PERIODS[p]['name']:<17}) learned: "
              f"its own error={ev[p]:.4f}  room0 error={ev[0]:.4f}", flush=True)
    forgotten = {
        p: correct_to_array(render_plates(eye, hand_naive, sample_plate[p])[0, 0])
        for p in range(C.NUM_PERIODS)
    }
    naive_state = {k: v.detach().clone() for k, v in hand_naive.state_dict().items()}
    timings["naive"] = time.time() - t0
    print(f"[atelier] naive arm done in {timings['naive']:.1f}s  "
          f"mean old-room error={mean_on(naive_hist[-1], [0, 1, 2, 3, 4]):.4f}", flush=True)

    # ---------------------------------------------------------- atelier arm
    t0 = time.time()
    print("[atelier] ATELIER arm: archive every plate, run a Salon after each room", flush=True)
    hand_at = clone_hand(base_hand).to(device)
    archive = Archive(runs_dir / "archive", reset=True)

    def append_period(plates_cpu: torch.Tensor, period: int, source: str) -> None:
        metas = [
            {"period": period, "label": int(y_stream[i]), "source": source}
            for i in range(plates_cpu.shape[0])
        ]
        archive.append_batch(to_u8(plates_cpu), metas)

    append_period(stream_plates[0], 0, "academy")
    baseline_parts: list[np.ndarray] = [baseline0]
    atelier_hist: list[dict[int, float]] = [dict(init_eval)]
    salon_log: list[dict] = []
    for p in C.STREAM_PERIODS:
        append_period(stream_plates[p], p, "stream")
        train_schema(
            eye, hand_at, stream_plates[p], epochs=C.STREAM_EPOCHS,
            batch_size=C.STREAM_BATCH, lr=C.STREAM_LR, seed=200 + p, device=device,
        )
        # error on the day room p is learned, for every archived plate so far
        baseline_parts.append(
            per_plate_errors(eye, hand_at, stream_plates[p].to(device)).cpu().numpy()
        )
        baseline_errors = np.concatenate(baseline_parts)
        assert baseline_errors.shape[0] == len(archive), (baseline_errors.shape, len(archive))
        # ---- the Salon: the Period Eye pulls the plates that have fallen furthest
        idx, _ = select_period_eye(
            eye, hand_at, archive, per_period=C.SALON_PER_PERIOD,
            baseline_errors=baseline_errors, device=device,
        )
        imgs = plates_to_tensor(archive.plates(), idx, device)
        train_schema(
            eye, hand_at, imgs, epochs=C.SALON_EPOCHS, batch_size=C.SALON_BATCH,
            lr=C.SALON_LR, seed=500 + p, device=device,
        )
        ev = evaluate_periods(eye, hand_at, test_plates)
        atelier_hist.append(ev)
        salon_log.append({"after_period": p, "archive_size": len(archive), "plates_restudied": int(len(idx))})
        print(f"  room {p} + Salon ({len(idx)} plates re-studied): "
              f"room0 error={ev[0]:.4f}  own error={ev[p]:.4f}", flush=True)
    timings["atelier"] = time.time() - t0
    print(f"[atelier] atelier arm done in {timings['atelier']:.1f}s  "
          f"mean old-room error={mean_on(atelier_hist[-1], [0, 1, 2, 3, 4]):.4f}", flush=True)

    verdict = archive.verify()
    print(f"[atelier] archive verified={verdict['ok']}  plates={verdict['plates']}  head={verdict['head'][:16]}…", flush=True)

    # tamper self-test: flip one byte in a copy and prove the chain notices
    tamper_dir = runs_dir / "archive_tampered"
    if tamper_dir.exists():
        shutil.rmtree(tamper_dir)
    shutil.copytree(archive.root, tamper_dir)
    raw = bytearray((tamper_dir / "plates.bin").read_bytes())
    raw[1234] ^= 0xFF
    (tamper_dir / "plates.bin").write_bytes(bytes(raw))
    tamper_verdict = Archive(tamper_dir).verify()
    shutil.rmtree(tamper_dir)
    tamper_check = {"detected": not tamper_verdict["ok"], "error": tamper_verdict["error"]}
    print(f"[atelier] tamper self-test: detected={tamper_check['detected']}  ({tamper_check['error']})", flush=True)

    # -------------------------------------------------------- recovery arms
    t0 = time.time()
    print("[atelier] RECOVERY: start from the fully forgotten naive state and hold a Salon", flush=True)
    recovery: dict[str, list[dict[int, float]]] = {}
    restored: dict[int, np.ndarray] | None = None
    for selector in ("period_eye", "random"):
        hand = clone_hand(base_hand).to(device)
        hand.load_state_dict({k: v.to(device) for k, v in naive_state.items()})
        hand.eval()
        curve = [evaluate_periods(eye, hand, test_plates)]
        for k in range(C.RECOVERY_PASSES):
            if selector == "period_eye":
                idx, _ = select_period_eye(
                    eye, hand, archive, per_period=C.RECOVERY_PER_PERIOD,
                    baseline_errors=baseline_errors, device=device,
                )
            else:
                idx = select_random(
                    archive, C.RECOVERY_PER_PERIOD * C.NUM_PERIODS,
                    seed=C.RANDOM_SELECTOR_SEED + k,
                )
            imgs = plates_to_tensor(archive.plates(), idx, device)
            train_schema(
                eye, hand, imgs, epochs=1, batch_size=C.SALON_BATCH,
                lr=C.SALON_LR, seed=700 + k, device=device,
            )
            curve.append(evaluate_periods(eye, hand, test_plates))
        recovery[selector] = curve
        old_mean = [mean_on(c, [0, 1, 2, 3, 4]) for c in curve]
        print(f"  {selector:<10} old-room mean error per pass: "
              + "  ".join(f"{v:.4f}" for v in old_mean), flush=True)
        if selector == "period_eye":
            restored = {
                p: correct_to_array(render_plates(eye, hand, sample_plate[p])[0, 0])
                for p in range(C.NUM_PERIODS)
            }
    timings["recovery"] = time.time() - t0
    assert restored is not None

    # ------------------------------------------------------------- summary
    old = [0, 1, 2, 3, 4]
    allp = list(range(C.NUM_PERIODS))
    when_learned = {p: (init_eval[p] if p == 0 else naive_hist[p][p]) for p in allp}

    summary = {
        "when_learned_mean_old": mean_on(when_learned, old),
        "when_learned_mean_all": mean_on(when_learned, allp),
        "naive_final_mean_old": mean_on(naive_hist[-1], old),
        "naive_final_mean_all": mean_on(naive_hist[-1], allp),
        "atelier_stream_mean_old": mean_on(atelier_hist[-1], old),
        "atelier_stream_mean_all": mean_on(atelier_hist[-1], allp),
        "recovery_period_eye_pass1_old": mean_on(recovery["period_eye"][1], old),
        "recovery_period_eye_final_old": mean_on(recovery["period_eye"][-1], old),
        "recovery_period_eye_final_all": mean_on(recovery["period_eye"][-1], allp),
        "recovery_random_pass1_old": mean_on(recovery["random"][1], old),
        "recovery_random_final_old": mean_on(recovery["random"][-1], old),
        "recovery_random_final_all": mean_on(recovery["random"][-1], allp),
    }
    gap = summary["naive_final_mean_old"] - summary["when_learned_mean_old"]
    summary["forgetting_factor_old"] = (
        summary["naive_final_mean_old"] / summary["when_learned_mean_old"]
        if summary["when_learned_mean_old"] > 0 else float("nan")
    )
    summary["recovery_ratio_period_eye_old"] = (
        1.0 - (summary["recovery_period_eye_final_old"] - summary["when_learned_mean_old"]) / gap
        if gap > 0 else float("nan")
    )

    per_period = {}
    for p in allp:
        per_period[str(p)] = {
            "name": C.PERIODS[p]["name"],
            "when_learned": when_learned[p],
            "naive_final": naive_hist[-1][p],
            "atelier_final": atelier_hist[-1][p],
            "recovered": recovery["period_eye"][-1][p],
            "sample_restored_error": float(
                ((restored[p] - sample_plate[p][0, 0].detach().cpu().numpy()) ** 2).mean()
            ),
        }

    # samples for the HTML 3D canvas: pick the period with the biggest
    # forgotten -> restored improvement among the five stream rooms
    gains = {}
    for p in C.STREAM_PERIODS:
        plate = sample_plate[p][0, 0].detach().cpu().numpy()
        gains[p] = (float(((forgotten[p] - plate) ** 2).mean())
                    - float(((restored[p] - plate) ** 2).mean()))
    p_star = max(C.STREAM_PERIODS, key=lambda p: gains[p])
    sample_arrays = {
        "plate": sample_plate[p_star][0, 0].detach().cpu().numpy(),
        "as_learned": as_learned[p_star],
        "forgotten": forgotten[p_star],
        "restored": restored[p_star],
    }
    for name, arr in sample_arrays.items():
        save_sample_png(arr, samples_dir / f"sample_{name}.png")
    sample_info = {
        "period": p_star,
        "period_name": C.PERIODS[p_star]["name"],
        "object": CLASS_NAMES[sample_label],
        "error_forgotten": float(((sample_arrays["forgotten"] - sample_arrays["plate"]) ** 2).mean()),
        "error_restored": float(((sample_arrays["restored"] - sample_arrays["plate"]) ** 2).mean()),
    }

    triptych = {
        "plate": {p: sample_plate[p][0, 0].detach().cpu().numpy() for p in allp},
        "as_learned": as_learned,
        "forgotten": forgotten,
        "restored": restored,
    }
    make_all(results_dir, C.PERIODS, naive_hist, atelier_hist, recovery, triptych, summary)

    # --------------------------------------------------------------- report
    report = {
        "project": "ATELIER",
        "version": "0.1.0",
        "device": str(device),
        "config": {
            "stream_n": C.STREAM_N,
            "test_per_class": C.TEST_PER_CLASS,
            "academy_n": C.ACADEMY_N,
            "latent_dim": C.LATENT_DIM,
            "academy_epochs": C.ACADEMY_EPOCHS,
            "stream_epochs": C.STREAM_EPOCHS,
            "salon_per_period": C.SALON_PER_PERIOD,
            "recovery_passes": C.RECOVERY_PASSES,
            "recovery_per_period": C.RECOVERY_PER_PERIOD,
            "periods": C.PERIODS,
        },
        "params": {"eye": count_parameters(eye), "hand": count_parameters(base_hand)},
        "periods": C.PERIODS,
        "class_names": CLASS_NAMES,
        "academy_initial_eval": {str(k): v for k, v in init_eval.items()},
        "naive_history": [{str(k): v for k, v in h.items()} for h in naive_hist],
        "atelier_history": [{str(k): v for k, v in h.items()} for h in atelier_hist],
        "salon_log": salon_log,
        "recovery": {
            sel: [{str(k): v for k, v in h.items()} for h in curve]
            for sel, curve in recovery.items()
        },
        "archive": {
            "dir": str(archive.root.relative_to(root)),
            "plates": len(archive),
            "plate_bytes": PLATE_BYTES,
            "bytes": len(archive) * PLATE_BYTES,
            "verdict": verdict,
            "tamper_check": tamper_check,
            "salon_log": salon_log,
        },
        "summary": summary,
        "per_period": per_period,
        "sample": sample_info,
        "timings_seconds": {**timings, "total": time.time() - wall_start},
    }
    (results_dir / "report.json").write_text(json.dumps(report, indent=2, default=float) + "\n")

    # copy figures + sample PNGs for the static site
    if docs_assets.is_dir():
        for f in results_dir.glob("fig_*.png"):
            shutil.copy2(f, docs_assets / f.name)
        for name in sample_arrays:
            shutil.copy2(samples_dir / f"sample_{name}.png", docs_assets / f"sample_{name}.png")

    # ------------------------------------------------------------- printout
    print("\n================ ATELIER report card ================")
    print(f"params: eye={count_parameters(eye):,} (frozen)   hand={count_parameters(base_hand):,} (plastic)")
    print(f"archive: {len(archive):,} plates, hash-chain verified={verdict['ok']}, tamper detected={tamper_check['detected']}")
    print(f"mean closed-book MSE on old rooms (0-4):")
    print(f"  when learned (floor) : {summary['when_learned_mean_old']:.4f}")
    print(f"  naive, after 5 rooms : {summary['naive_final_mean_old']:.4f}")
    print(f"  atelier, stream+salon: {summary['atelier_stream_mean_old']:.4f}")
    print(f"  recovery, 1st pass   : {summary['recovery_period_eye_pass1_old']:.4f}")
    print(f"  recovery, after {C.RECOVERY_PASSES}     : {summary['recovery_period_eye_final_old']:.4f}")
    print(f"  random revisit, after {C.RECOVERY_PASSES}: {summary['recovery_random_final_old']:.4f}")
    print(f"recovery ratio (Period Eye, old rooms): {summary['recovery_ratio_period_eye_old'] * 100:.1f}%")
    print(f"total time: {time.time() - wall_start:.1f}s")
    print(f"results: {results_dir}   report: {results_dir / 'report.json'}")
    print("=====================================================")


if __name__ == "__main__":
    main()
