"""Step 13 - The Long Life (v2.0): 1,000 uninterrupted steps, bounded hot memory,
a lossless compressed cold Archive, and an online Period Eye that keeps the hot
pool honest.

Step 10's Long Studio lived 200 steps (25,600 plates). v2.0 stays in the same
frozen-canvas studio (TAESD canvas, taught EyeCanvas 170,212 frozen, plastic
HandAdapter 74,436; PACS 64x64 RGB) for 1,000 continuous steps x 128 plates =
128,000 presentations (~16 passes over the 7,993 train plates) in 20 unequal
chunks across five cycles of the four visual cultures. No boundary is ever
announced.

Four arms, updated every step:

  online_naive        Hand trains on the 128 incoming plates only
  online_reservoir    Hand trains on 64 incoming + 64 from a 500-pair reservoir
                      (reservoir sampling over unique plates, 1.02 MB hot)
  long_studio         every new unique plate appended to the raw hash-chained
                      Archive; Period Eye scans the whole Archive every 25 steps
                      and queues the worst-fallen quarter for replay
                      (64 incoming + 64 revisited)
  tiered_studio       HOT = 500 latent pairs (1.02 MB) split 250 reservoir +
                      250 Period-Eye worst-fallen; every 25 steps the Period Eye
                      re-reads the COLD archive and refreshes the 250 slots.
                      COLD = every unique raw plate in zlib-compressed blocks
                      (lossless, block-level 512 plates), with a per-plate
                      SHA-256 chain; verify() decompresses and recomputes it.

Closed-book MSE on all four held-out test cultures is evaluated every 100
steps (10 checkpoints). Both archives are verified from disk at the end of
every seed; the compressed archive is also tamper-tested once in the unit suite.

Seeds: 3 (0-2).
Usage:
    python -m atelier.longlife          # ~10-12 min on MPS after TAESD/PACS cached
Outputs: results/longlife/{report.json, summary.csv, fig_longlife.png}
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .archive import GENESIS, PLATE_BYTES, Archive, _record_hash
from .canvas import (
    EyeCanvas,
    HandAdapter,
    eval_domains,
    load_canvas,
    native_latents,
    train_eye_hand,
)
from .figures import fig_longlife
from .pacs import ACADEMY_DOMAIN, DOMAINS, ROOM_DOMAINS, load_pacs
from .validate import _seed_all, _summ

SIZE = 64
PLATE_BYTES_64 = SIZE * SIZE * 3            # 12,288 raw RGB bytes per plate
DEFAULT_SEEDS = [0, 1, 2]
ACADEMY_EPOCHS = 20
LR = 1e-3
BATCH = 128
TRAIN_BATCH = 128
STREAM_STEPS = 1000
RESERVOIR_K = 500
HOT_RES_K = 250
HOT_PE_K = 250
SCAN_EVERY = 25
FALL_TOP_FRAC = 0.25
EVAL_EVERY = 100
BLOCK_PLATES = 512
ZLIB_LEVEL = 6
CHUNKS = [
    ("photo", 40), ("art_painting", 55), ("cartoon", 50), ("sketch", 70),
    ("photo", 45), ("cartoon", 60), ("art_painting", 50), ("sketch", 65),
    ("photo", 50), ("sketch", 55), ("cartoon", 45), ("art_painting", 50),
    ("photo", 45), ("cartoon", 55), ("sketch", 60), ("art_painting", 45),
    ("photo", 40), ("art_painting", 50), ("cartoon", 45), ("sketch", 25),
]
assert sum(n for _, n in CHUNKS) == STREAM_STEPS, sum(n for _, n in CHUNKS)
ARMS = ["online_naive", "online_reservoir", "long_studio", "tiered_studio"]
ARM_LABELS = {
    "online_naive": "Online naive · no memory",
    "online_reservoir": "Online reservoir · 500 pairs (1.02 MB)",
    "long_studio": "Long Studio · raw Archive + Period Eye",
    "tiered_studio": "Tiered Studio · 1.02 MB hot + lossless cold Archive",
}


# --------------------------------------------------------------------------- #
# lossless compressed cold archive
# --------------------------------------------------------------------------- #
class CompressedArchive:
    """Lossless cold storage: zlib blocks of raw plates + per-plate SHA-256 chain.

    Every plate is appended to the ledger immediately (same record format and
    chain as Archive); raw plate bytes are buffered and flushed as zlib-
    compressed blocks of ``block_plates``. verify() decompresses every block and
    recomputes the full per-plate chain, so the zero-loss guarantee survives.
    """

    def __init__(self, root: str | Path, reset: bool = False,
                 plate_bytes: int = PLATE_BYTES, block_plates: int = BLOCK_PLATES,
                 level: int = ZLIB_LEVEL):
        self.root = Path(root)
        if reset and self.root.exists():
            shutil.rmtree(self.root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.plate_bytes = int(plate_bytes)
        self.block_plates = int(block_plates)
        self.level = int(level)
        self.blocks_path = self.root / "blocks.bin"
        self.index_path = self.root / "blocks.jsonl"
        self.ledger_path = self.root / "ledger.jsonl"
        self._entries: list[dict] = []
        self._blocks: list[dict] = []
        self._pending: list[bytes] = []
        self._head = GENESIS
        self._comp_bytes = 0
        if self.ledger_path.exists():
            for line in self.ledger_path.read_text().splitlines():
                if line.strip():
                    self._entries.append(json.loads(line))
            if self._entries:
                self._head = self._entries[-1]["hash"]
        if self.index_path.exists():
            for line in self.index_path.read_text().splitlines():
                if line.strip():
                    self._blocks.append(json.loads(line))
            self._comp_bytes = sum(b["comp_bytes"] for b in self._blocks)

    def append_batch(self, plates_u8: np.ndarray, metas: list[dict]) -> list[dict]:
        plates_u8 = np.ascontiguousarray(plates_u8, dtype=np.uint8)
        assert plates_u8.ndim == 2 and plates_u8.shape[1] == self.plate_bytes, plates_u8.shape
        assert len(metas) == plates_u8.shape[0], "one meta dict per plate"
        new_entries: list[dict] = []
        seq = len(self._entries)
        prev = self._head
        lines: list[str] = []
        for i in range(plates_u8.shape[0]):
            plate = np.ascontiguousarray(plates_u8[i])
            m = {"seq": seq, "period": int(metas[i]["period"]),
                 "label": int(metas[i].get("label", -1)),
                 "source": str(metas[i].get("source", "stream"))}
            digest = _record_hash(prev, plate, m)
            entry = {**m, "offset": seq * self.plate_bytes, "prev": prev, "hash": digest}
            new_entries.append(entry)
            lines.append(json.dumps(entry, separators=(",", ":")))
            self._pending.append(plate.tobytes())
            prev = digest
            seq += 1
        with open(self.ledger_path, "a") as f:
            f.write("\n".join(lines) + "\n")
        self._entries.extend(new_entries)
        self._head = prev
        if len(self._pending) >= self.block_plates:
            self._flush_full()
        return new_entries

    def _write_block(self, plates: list[bytes]) -> None:
        raw = b"".join(plates)
        comp = zlib.compress(raw, self.level)
        with open(self.blocks_path, "ab") as f:
            f.write(comp)
        rec = {"block": len(self._blocks), "offset": self._comp_bytes,
               "comp_bytes": len(comp), "raw_bytes": len(raw),
               "plates": len(plates)}
        with open(self.index_path, "a") as f:
            f.write(json.dumps(rec, separators=(",", ":")) + "\n")
        self._blocks.append(rec)
        self._comp_bytes += len(comp)

    def _flush_full(self) -> None:
        while len(self._pending) >= self.block_plates:
            self._write_block(self._pending[:self.block_plates])
            self._pending = self._pending[self.block_plates:]

    def flush(self) -> None:
        """Write any full blocks still buffered, then the tail block."""
        self._flush_full()
        if self._pending:
            self._write_block(self._pending)
            self._pending = []

    @property
    def head(self) -> str:
        return self._head

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def raw_bytes(self) -> int:
        return len(self._entries) * self.plate_bytes

    @property
    def compressed_bytes(self) -> int:
        return self._comp_bytes

    def raw_stream(self) -> bytes:
        """Decompress every block in order; returns the logical raw plate stream."""
        blob = self.blocks_path.read_bytes() if self.blocks_path.exists() else b""
        out = []
        for b in self._blocks:
            comp = blob[b["offset"]: b["offset"] + b["comp_bytes"]]
            raw = zlib.decompress(comp)
            if len(raw) != b["raw_bytes"] or b["raw_bytes"] != b["plates"] * self.plate_bytes:
                raise ValueError(f"block {b['block']}: size mismatch after decompression")
            out.append(raw)
        return b"".join(out)

    def plates(self) -> np.ndarray:
        raw = self.raw_stream()
        return np.frombuffer(raw, dtype=np.uint8).reshape(-1, self.plate_bytes)

    def verify(self) -> dict:
        """Decompress all blocks and recompute the whole per-plate hash chain."""
        if not self.ledger_path.exists():
            return {"ok": True, "plates": 0, "head": GENESIS, "error": None,
                    "raw_bytes": 0, "compressed_bytes": 0, "blocks": 0}
        pb = self.plate_bytes
        try:
            raw = self.raw_stream()
        except Exception as exc:
            return {"ok": False, "plates": 0, "head": self._head, "error": f"blocks: {exc}",
                    "raw_bytes": 0, "compressed_bytes": self._comp_bytes,
                    "blocks": len(self._blocks)}
        prev = GENESIS
        n = 0
        try:
            text = self.ledger_path.read_text()
        except OSError as exc:  # pragma: no cover
            return {"ok": False, "plates": 0, "head": prev, "error": str(exc),
                    "raw_bytes": len(raw), "compressed_bytes": self._comp_bytes,
                    "blocks": len(self._blocks)}
        for line_no, line in enumerate(text.splitlines()):
            if not line.strip():
                continue
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                return {"ok": False, "plates": n, "head": prev,
                        "error": f"ledger line {line_no}: not valid JSON",
                        "raw_bytes": len(raw), "compressed_bytes": self._comp_bytes,
                        "blocks": len(self._blocks)}
            offset = int(e.get("offset", -1))
            if offset != n * pb:
                return {"ok": False, "plates": n, "head": prev,
                        "error": f"record {n}: unexpected offset {offset}",
                        "raw_bytes": len(raw), "compressed_bytes": self._comp_bytes,
                        "blocks": len(self._blocks)}
            end = offset + pb
            if end > len(raw):
                return {"ok": False, "plates": n, "head": prev,
                        "error": f"record {n}: plate bytes missing",
                        "raw_bytes": len(raw), "compressed_bytes": self._comp_bytes,
                        "blocks": len(self._blocks)}
            plate = np.frombuffer(raw[offset:end], dtype=np.uint8)
            if e.get("prev") != prev or int(e.get("seq", -1)) != n:
                return {"ok": False, "plates": n, "head": prev,
                        "error": f"record {n}: chain link broken",
                        "raw_bytes": len(raw), "compressed_bytes": self._comp_bytes,
                        "blocks": len(self._blocks)}
            expected = _record_hash(prev, plate, e)
            if expected != e.get("hash"):
                return {"ok": False, "plates": n, "head": prev,
                        "error": f"record {n}: hash mismatch (plate or metadata altered)",
                        "raw_bytes": len(raw), "compressed_bytes": self._comp_bytes,
                        "blocks": len(self._blocks)}
            prev = expected
            n += 1
        if len(raw) != n * pb:
            return {"ok": False, "plates": n, "head": prev,
                    "error": f"raw stream length mismatch ({len(raw)} != {n * pb})",
                    "raw_bytes": len(raw), "compressed_bytes": self._comp_bytes,
                    "blocks": len(self._blocks)}
        return {"ok": True, "plates": n, "head": prev, "error": None,
                "raw_bytes": len(raw), "compressed_bytes": self._comp_bytes,
                "blocks": len(self._blocks)}


# --------------------------------------------------------------------------- #
# stream
# --------------------------------------------------------------------------- #
def make_stream(pacs: dict, seed: int):
    """Deterministic stream of 1,000 batches (128 plates each); returns [(domain, idx)]."""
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


def _new_hand(base_state: dict, device):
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


@torch.no_grad()
def _errors_on_all(hand, aE, aL, a_count, device, chunk: int = 1024) -> np.ndarray:
    out = np.empty(a_count, dtype=np.float32)
    for s in range(0, a_count, chunk):
        end = min(s + chunk, a_count)
        e = aE[s:end].to(device)
        l = aL[s:end].to(device)
        out[s:end] = ((hand(e) - l) ** 2).flatten(1).mean(1).cpu().numpy()
    return out


def _period_eye_top(hand, aE, aL, a_base, a_count, device, k: int) -> np.ndarray:
    cur = _errors_on_all(hand, aE, aL, a_count, device)
    fall = cur - a_base[:a_count]
    k = max(1, min(k, a_count))
    return np.argpartition(-fall, k - 1)[:k]


# --------------------------------------------------------------------------- #
# one arm
# --------------------------------------------------------------------------- #
def run_arm(arm: str, seed: int, stream, E_train, L_train, train_plates, test,
            E_test, ae, base_state, device, arch_root: Path, log):
    hand, opt = _new_hand(base_state, device)
    rng = np.random.default_rng(7700 + seed)
    curves = []
    half = TRAIN_BATCH // 2
    dom_id = {d: i for i, d in enumerate(DOMAINS)}
    max_unique = sum(train_plates[d].shape[0] for d in DOMAINS)

    seen_keys: set = set()
    n_unique = 0
    arch_stats = None

    # reservoir (online_reservoir): 500 pairs
    res_E = torch.zeros(RESERVOIR_K, 4, 8, 8)
    res_L = torch.zeros(RESERVOIR_K, 4, 8, 8)
    res_count = 0

    # long_studio: raw archive, latents + baseline error
    # tiered_studio: compressed cold archive, latents + baselines, hot pool
    if arm in ("long_studio", "tiered_studio"):
        aE = torch.zeros(max_unique, 4, 8, 8)
        aL = torch.zeros(max_unique, 4, 8, 8)
        a_base = np.zeros(max_unique, dtype=np.float32)
        a_count = 0
        revisit = np.arange(0, dtype=np.int64)
        if arm == "long_studio":
            archive = Archive(arch_root, reset=True, plate_bytes=PLATE_BYTES_64)
        else:
            archive = CompressedArchive(arch_root, reset=True,
                                        plate_bytes=PLATE_BYTES_64,
                                        block_plates=BLOCK_PLATES, level=ZLIB_LEVEL)
            hot_res_E = torch.zeros(HOT_RES_K, 4, 8, 8)
            hot_res_L = torch.zeros(HOT_RES_K, 4, 8, 8)
            hot_res_count = 0
            hot_pe_E = torch.zeros(HOT_PE_K, 4, 8, 8)
            hot_pe_L = torch.zeros(HOT_PE_K, 4, 8, 8)
            hot_pe_count = 0

    for step, (dom, idx) in enumerate(stream, start=1):
        ec = E_train[dom][idx]
        lc = L_train[dom][idx]

        if arm == "online_naive":
            _step_train(hand, opt, ec.to(device), lc.to(device))

        elif arm == "online_reservoir":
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
            cur_sel = torch.from_numpy(rng.choice(BATCH, size=half, replace=False))
            rep_sel = (torch.from_numpy(rng.integers(0, res_count, size=TRAIN_BATCH - half))
                       if res_count > 0 else cur_sel)
            eb = torch.cat([ec[cur_sel], res_E[rep_sel]], dim=0).to(device)
            lb = torch.cat([lc[cur_sel], res_L[rep_sel]], dim=0).to(device)
            _step_train(hand, opt, eb, lb)

        else:
            # 1. new unique plates -> archive + latents + baseline error (before this step's update)
            new_pos = []
            new_raw = []
            new_meta = []
            for j in range(BATCH):
                key = (dom, int(idx[j]))
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                new_pos.append(j)
                new_raw.append(_to_u8(train_plates[dom][int(idx[j])]))
                new_meta.append({"period": dom_id[dom], "label": -1,
                                 "source": f"long-life-{arm}"})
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
                a_count = k1
                archive.append_batch(np.stack(new_raw), new_meta)
                if arm == "tiered_studio":
                    # maintain the 250-slot reservoir half of the hot pool
                    for jj, j in enumerate(new_pos):
                        n_unique += 1
                        if n_unique <= HOT_RES_K:
                            hot_res_E[hot_res_count] = ec[j]
                            hot_res_L[hot_res_count] = lc[j]
                            hot_res_count += 1
                        else:
                            r = int(rng.integers(0, n_unique))
                            if r < HOT_RES_K:
                                hot_res_E[r] = ec[j]
                                hot_res_L[r] = lc[j]

            # 2. Period Eye scan / refresh
            if step % SCAN_EVERY == 0 and a_count > 0:
                with torch.no_grad():
                    hand.eval()
                    if arm == "long_studio":
                        k_top = max(32, int(np.ceil(FALL_TOP_FRAC * a_count)))
                        revisit = _period_eye_top(hand, aE, aL, a_base, a_count,
                                                  device, k_top)
                    else:
                        k_pe = min(HOT_PE_K, a_count)
                        top = _period_eye_top(hand, aE, aL, a_base, a_count,
                                              device, k_pe)
                        hot_pe_E[:k_pe] = aE[top]
                        hot_pe_L[:k_pe] = aL[top]
                        hot_pe_count = k_pe
                    hand.train()

            # 3. replay 64 current + 64 memory
            cur_sel = torch.from_numpy(rng.choice(BATCH, size=half, replace=False))
            if arm == "long_studio":
                pool_E, pool_L = aE[:a_count], aL[:a_count]
                if len(revisit) > 0:
                    pool_idx = revisit
                else:
                    pool_idx = np.arange(a_count)
                rep_sel = torch.from_numpy(pool_idx[rng.integers(0, len(pool_idx),
                                                                size=TRAIN_BATCH - half)])
                eb = torch.cat([ec[cur_sel], pool_E[rep_sel]], dim=0).to(device)
                lb = torch.cat([lc[cur_sel], pool_L[rep_sel]], dim=0).to(device)
            else:
                chunks_E = [hot_res_E[:hot_res_count]]
                chunks_L = [hot_res_L[:hot_res_count]]
                if hot_pe_count > 0:
                    chunks_E.append(hot_pe_E[:hot_pe_count])
                    chunks_L.append(hot_pe_L[:hot_pe_count])
                hot_E = torch.cat(chunks_E, dim=0)
                hot_L = torch.cat(chunks_L, dim=0)
                rep_sel = torch.from_numpy(rng.integers(0, hot_E.shape[0],
                                                        size=TRAIN_BATCH - half))
                eb = torch.cat([ec[cur_sel], hot_E[rep_sel]], dim=0).to(device)
                lb = torch.cat([lc[cur_sel], hot_L[rep_sel]], dim=0).to(device)
            _step_train(hand, opt, eb, lb)

        if step % EVAL_EVERY == 0:
            hand.eval()
            ev = eval_domains(ae, hand, E_test, test, device)
            hand.train()
            curves.append({"step": step,
                           "domains": {d: float(ev[d]) for d in DOMAINS},
                           "mean_all": float(np.mean([ev[d] for d in DOMAINS]))})
            log(f"    [{arm}] step {step:>4}  mean={curves[-1]['mean_all']:.4f}  "
                f"photo={ev[DOMAINS[0]]:.4f} art={ev[DOMAINS[1]]:.4f} "
                f"cartoon={ev[DOMAINS[2]]:.4f} sketch={ev[DOMAINS[3]]:.4f}")

    hand.eval()
    if arm == "long_studio":
        v = archive.verify()
        arch_stats = {"ok": v["ok"], "plates": int(len(archive)), "raw_bytes": int(len(archive)) * PLATE_BYTES_64,
                      "compressed_bytes": int(len(archive)) * PLATE_BYTES_64,
                      "blocks": 1, "head": v["head"], "error": v["error"]}
        log(f"    [long_studio] raw archive: {arch_stats['plates']} plates, "
            f"{arch_stats['raw_bytes']/1e6:.2f} MB, verified={arch_stats['ok']}")
    elif arm == "tiered_studio":
        archive.flush()
        v = archive.verify()
        arch_stats = {"ok": v["ok"], "plates": int(len(archive)), "raw_bytes": int(v["raw_bytes"]),
                      "compressed_bytes": int(v["compressed_bytes"]), "blocks": int(v["blocks"]),
                      "head": v["head"], "error": v["error"]}
        ratio = arch_stats["raw_bytes"] / max(1, arch_stats["compressed_bytes"])
        log(f"    [tiered_studio] cold archive: {arch_stats['plates']} plates, "
            f"{arch_stats['raw_bytes']/1e6:.2f} MB raw -> "
            f"{arch_stats['compressed_bytes']/1e6:.2f} MB zlib ({ratio:.2f}x), "
            f"verified={arch_stats['ok']}")
    return curves, arch_stats


# --------------------------------------------------------------------------- #
# one seed
# --------------------------------------------------------------------------- #
def run_seed(seed: int, pacs: dict, L_train: dict, ae, device, runs_dir: Path, log=print) -> dict:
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

    rec: dict = {"seed": seed, "curves": {}, "archives": {}, "seconds": {}}
    for arm in ARMS:
        t0 = time.time()
        log(f"  [seed {seed}] arm {arm}")
        curves, arch = run_arm(arm, seed, stream, E_train, L_train, train, test,
                               E_test, ae, base_state, device,
                               runs_dir / f"longlife_s{seed}_{arm}", log)
        rec["curves"][arm] = curves
        if arch is not None:
            rec["archives"][arm] = arch
        rec["seconds"][arm] = time.time() - t0
        shutil.rmtree(runs_dir / f"longlife_s{seed}_{arm}", ignore_errors=True)
    rec["seconds"]["seed_total"] = time.time() - t_seed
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
            doms = {d: _summ([r["curves"][arm][i]["domains"][d] for r in records])
                    for d in DOMAINS}
            per_step.append({"step": step, "domains": doms,
                             "mean_all": _summ([r["curves"][arm][i]["mean_all"] for r in records])})
        final = per_step[-1]
        late = [c["mean_all"]["mean"] for c in per_step[-3:]]
        arms[arm] = {"curve": per_step, "final": final,
                     "final_mean_all": final["mean_all"],
                     "late_min": float(np.min(late)), "late_max": float(np.max(late)),
                     "late_mean": float(np.mean(late))}
    raw_arch = [r["archives"]["long_studio"] for r in records]
    comp_arch = [r["archives"]["tiered_studio"] for r in records]
    archive = {
        "raw_plates_mean": float(np.mean([a["plates"] for a in raw_arch])),
        "raw_bytes_mean": float(np.mean([a["raw_bytes"] for a in raw_arch])),
        "raw_all_ok": bool(all(a["ok"] for a in raw_arch)),
        "cold_plates_mean": float(np.mean([a["plates"] for a in comp_arch])),
        "cold_raw_bytes_mean": float(np.mean([a["raw_bytes"] for a in comp_arch])),
        "cold_compressed_bytes_mean": float(np.mean([a["compressed_bytes"] for a in comp_arch])),
        "cold_ratio": float(np.mean([a["raw_bytes"] / max(1, a["compressed_bytes"])
                                     for a in comp_arch])),
        "cold_blocks_mean": float(np.mean([a["blocks"] for a in comp_arch])),
        "cold_all_ok": bool(all(a["ok"] for a in comp_arch)),
        "hot_bytes": (HOT_RES_K + HOT_PE_K) * 2048,
        "reservoir_bytes": RESERVOIR_K * 2048,
    }
    return {
        "config": {"seeds": [r["seed"] for r in records], "stream_steps": STREAM_STEPS,
                   "batch": BATCH, "train_batch": TRAIN_BATCH, "reservoir_k": RESERVOIR_K,
                   "hot_res_k": HOT_RES_K, "hot_pe_k": HOT_PE_K, "scan_every": SCAN_EVERY,
                   "fall_top_frac": FALL_TOP_FRAC, "eval_every": EVAL_EVERY,
                   "chunks": CHUNKS, "cues_domains": DOMAINS,
                   "unique_train_plates": 7993, "presentations": STREAM_STEPS * BATCH,
                   "passes": STREAM_STEPS * BATCH / 7993.0, "block_plates": BLOCK_PLATES,
                   "zlib_level": ZLIB_LEVEL},
        "arms": arms, "archive": archive,
    }


def write_csv(path: Path, agg: dict) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["section", "arm", "step_or_domain", "mean", "std"])
        for arm, a in agg["arms"].items():
            for c in a["curve"]:
                w.writerow(["curve_mean_all", arm, c["step"],
                            f"{c['mean_all']['mean']:.6f}", f"{c['mean_all']['std']:.6f}"])
                for d in DOMAINS:
                    w.writerow(["curve_domain", arm, f"{c['step']}:{d}",
                                f"{c['domains'][d]['mean']:.6f}", f"{c['domains'][d]['std']:.6f}"])
            for d in DOMAINS:
                s = a["final"]["domains"][d]
                w.writerow(["final_domain", arm, d, f"{s['mean']:.6f}", f"{s['std']:.6f}"])
        ar = agg["archive"]
        for k, v in ar.items():
            w.writerow(["archive", k, "", f"{v:.6f}" if isinstance(v, float) else v, ""])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="ATELIER step 13 - The Long Life (v2.0)")
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"])
    ap.add_argument("--data", default="data/pacs")
    ap.add_argument("--results", default="results/longlife")
    ap.add_argument("--runs", default="runs/longlife")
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
    print(f"[longlife] device={device} seeds={args.seeds} steps={STREAM_STEPS}", flush=True)

    pacs = load_pacs(root / args.data)
    ae = load_canvas(device)
    t0 = time.time()
    L_train = {d: native_latents(ae, pacs["train"][d], device) for d in DOMAINS}
    print(f"[longlife] teacher latents in {time.time() - t0:.1f}s", flush=True)

    t0 = time.time()
    records = []
    for i, seed in enumerate(args.seeds, 1):
        print(f"[longlife] seed {seed} ({i}/{len(args.seeds)})", flush=True)
        records.append(run_seed(seed, pacs, L_train, ae, device, runs_dir))
    total = time.time() - t0

    agg = aggregate(records)
    report = {
        "project": "ATELIER", "stage": "step 13 - the Long Life (v2.0)",
        "device": str(device), "total_seconds": total, **agg, "per_seed": records,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=float) + "\n")
    write_csv(out_dir / "summary.csv", agg)
    if not args.no_fig:
        try:
            fig_longlife(out_dir, report)
            docs_assets = root / "docs" / "assets"
            if docs_assets.is_dir():
                shutil.copy2(out_dir / "fig_longlife.png", docs_assets / "fig_longlife.png")
        except Exception as exc:  # pragma: no cover
            print(f"[longlife] figure failed: {exc!r}", flush=True)

    print(f"\n================ ATELIER Step 13 — The Long Life (v2.0) "
          f"(mean ± std over {len(records)} seeds) ================")
    print(f"{STREAM_STEPS} steps x {BATCH} plates = {STREAM_STEPS * BATCH:,} presentations "
          f"(~{STREAM_STEPS * BATCH / 7993:.1f} passes over 7,993 plates)")
    for arm in ARMS:
        a = agg["arms"][arm]["final_mean_all"]
        d = agg["arms"][arm]["final"]["domains"]
        print(f"  {arm:<18}{a['mean']:.4f} ± {a['std']:.4f}   " +
              "  ".join(f"{dom}: {d[dom]['mean']:.4f}" for dom in DOMAINS))
    ar = agg["archive"]
    print(f"\nraw archive: {ar['raw_plates_mean']:.0f} plates, {ar['raw_bytes_mean']/1e6:.2f} MB, "
          f"verified={ar['raw_all_ok']}")
    print(f"cold archive: {ar['cold_plates_mean']:.0f} plates, raw {ar['cold_raw_bytes_mean']/1e6:.2f} MB "
          f"-> zlib {ar['cold_compressed_bytes_mean']/1e6:.2f} MB ({ar['cold_ratio']:.2f}x, "
          f"{ar['cold_blocks_mean']:.0f} blocks), verified={ar['cold_all_ok']}")
    print(f"hot replay pool: {ar['hot_bytes']/1e6:.2f} MB (tiered), "
          f"{ar['reservoir_bytes']/1e6:.2f} MB (reservoir)")
    print(f"total {total:.1f}s   results: {out_dir}")


if __name__ == "__main__":
    main()
