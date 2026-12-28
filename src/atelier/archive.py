"""Mnemosyne: an append-only, hash-chained archive of plates.

The Archive is the memory. It is never edited and never deleted from: every
plate the learner ever sees is appended as raw bytes, linked to the previous
record by SHA-256. Tampering with any byte anywhere in the chain is detected
by :meth:`Archive.verify`.

Plates default to 28x28 grayscale (784 bytes) but the archive can hold any
fixed plate size via ``plate_bytes`` (e.g. 128x128 RGB = 49,152 bytes).
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

PLATE_BYTES = 28 * 28
GENESIS = "0" * 64


def _record_hash(prev: str, plate: np.ndarray, meta: dict) -> str:
    payload = json.dumps(
        {
            "seq": int(meta["seq"]),
            "period": int(meta["period"]),
            "label": int(meta["label"]),
            "source": str(meta["source"]),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    h = hashlib.sha256()
    h.update(prev.encode("ascii"))
    h.update(b"|")
    h.update(plate.tobytes())
    h.update(b"|")
    h.update(payload)
    return h.hexdigest()


class Archive:
    """Append-only store of fixed-size plates with a hash-chained ledger."""

    def __init__(self, root: str | Path, reset: bool = False,
                 plate_bytes: int = PLATE_BYTES):
        self.root = Path(root)
        if reset and self.root.exists():
            shutil.rmtree(self.root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.plate_bytes = int(plate_bytes)
        self.bin_path = self.root / "plates.bin"
        self.ledger_path = self.root / "ledger.jsonl"
        self._entries: list[dict] = []
        self._head: str = GENESIS
        if self.ledger_path.exists():
            for line in self.ledger_path.read_text().splitlines():
                if line.strip():
                    self._entries.append(json.loads(line))
            if self._entries:
                self._head = self._entries[-1]["hash"]

    # ------------------------------------------------------------------ write
    def append_batch(self, plates_u8: np.ndarray, metas: list[dict]) -> list[dict]:
        """Append a batch of uint8 plates (N, plate_bytes) with metadata dicts."""
        plates_u8 = np.ascontiguousarray(plates_u8, dtype=np.uint8)
        assert plates_u8.ndim == 2 and plates_u8.shape[1] == self.plate_bytes, plates_u8.shape
        assert len(metas) == plates_u8.shape[0], "one meta dict per plate"

        new_entries: list[dict] = []
        seq = len(self._entries)
        prev = self._head
        chunks: list[bytes] = []
        lines: list[str] = []

        for i in range(plates_u8.shape[0]):
            plate = np.ascontiguousarray(plates_u8[i])
            m = {
                "seq": seq,
                "period": int(metas[i]["period"]),
                "label": int(metas[i].get("label", -1)),
                "source": str(metas[i].get("source", "stream")),
            }
            digest = _record_hash(prev, plate, m)
            entry = {**m, "offset": seq * self.plate_bytes, "prev": prev, "hash": digest}
            new_entries.append(entry)
            lines.append(json.dumps(entry, separators=(",", ":")))
            chunks.append(plate.tobytes())
            prev = digest
            seq += 1

        with open(self.bin_path, "ab") as f:
            f.write(b"".join(chunks))
        with open(self.ledger_path, "a") as f:
            f.write("\n".join(lines) + "\n")

        self._entries.extend(new_entries)
        self._head = prev
        return new_entries

    # ------------------------------------------------------------------- read
    @property
    def entries(self) -> list[dict]:
        return self._entries

    @property
    def head(self) -> str:
        return self._head

    def __len__(self) -> int:
        return len(self._entries)

    def plates(self) -> np.ndarray:
        """All archived plates as a (N, plate_bytes) uint8 array, in archive order."""
        data = np.fromfile(self.bin_path, dtype=np.uint8)
        return data.reshape(-1, self.plate_bytes)

    def periods(self) -> np.ndarray:
        return np.array([e["period"] for e in self._entries], dtype=np.int64)

    # ----------------------------------------------------------------- verify
    def verify(self) -> dict:
        """Recompute the whole chain from disk. Returns a verdict dict."""
        if not self.ledger_path.exists():
            return {"ok": True, "plates": 0, "head": GENESIS, "error": None}

        pb = self.plate_bytes
        raw = np.fromfile(self.bin_path, dtype=np.uint8) if self.bin_path.exists() else np.array([], dtype=np.uint8)
        prev = GENESIS
        n = 0
        try:
            text = self.ledger_path.read_text()
        except OSError as exc:  # pragma: no cover
            return {"ok": False, "plates": 0, "head": prev, "error": str(exc)}

        for line_no, line in enumerate(text.splitlines()):
            if not line.strip():
                continue
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                return {"ok": False, "plates": n, "head": prev,
                        "error": f"ledger line {line_no}: not valid JSON"}
            offset = int(e.get("offset", -1))
            if offset != n * pb:
                return {"ok": False, "plates": n, "head": prev,
                        "error": f"record {n}: unexpected offset {offset}"}
            end = offset + pb
            if end > raw.size:
                return {"ok": False, "plates": n, "head": prev,
                        "error": f"record {n}: plate bytes missing"}
            plate = raw[offset:end]
            if e.get("prev") != prev or int(e.get("seq", -1)) != n:
                return {"ok": False, "plates": n, "head": prev,
                        "error": f"record {n}: chain link broken"}
            expected = _record_hash(prev, plate, e)
            if expected != e.get("hash"):
                return {"ok": False, "plates": n, "head": prev,
                        "error": f"record {n}: hash mismatch (plate or metadata altered)"}
            prev = expected
            n += 1

        if raw.size != n * pb:
            return {"ok": False, "plates": n, "head": prev,
                    "error": f"trailing bytes in plates.bin ({raw.size} != {n * pb})"}
        return {"ok": True, "plates": n, "head": prev, "error": None}
