"""Step 15 - Draw from a Fragment (v2.2): the studio in a small local web demo.

Wraps the 64x64 frozen-canvas studio (EyeCanvas 170,212 frozen after Academy,
HandAdapter 74,436 plastic, frozen TAESD decoder, CompletionHand64 525,568)
plus the 98.2 MB raw Archive (when data/pacs is present) into one page:

  - paint a fragment in the browser (or load a held-out PACS plate);
  - hide a hole (16x16, 32x32) or the lower half (or erase with the brush);
  - the Hand guesses blind from the fragment;
  - CompletionHand64 completes it;
  - optionally, the Period Eye pulls the 16 nearest Archive plates and the
    weighted residual (Step 9's open book) trims the completion.

The shipped weights (demo/demo_state.npz, ~1.7 MB float16) are trained by
`python -m atelier.demo --train` with seed 0 and the exact Step 9 protocol
(Academy 20 epochs, archive-interleaved stream 15 epochs/room, MLP 2,000 steps).

Usage:
    python -m atelier.demo --train      # train + export weights + results/demo/report.json (~1 min)
    python -m atelier.demo              # serve http://127.0.0.1:8000
    python -m atelier.demo --port 8123  # custom port
The demo runs on CPU if MPS is unavailable. Without data/pacs it still runs
draw-from-scratch completion; sample plates and the Archive open book need the
PACS parquet (auto-downloaded by the other steps).
"""

from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .canvas import (
    EyeCanvas,
    HandAdapter,
    eval_domains,
    load_canvas,
    native_latents,
    render_canvas,
    train_eye_hand,
)
from .compressed import eval_cue_base
from .lean import (
    MLP_HIDDEN,
    MLP_STEPS,
    KNN_K,
    mixup_fn,
    openbook_eval,
    train_completion_mlp,
    train_with_replay,
    uniform_fn,
)
from .pacs import (
    ACADEMY_DOMAIN,
    CUE_BOXES,
    CUE_NAMES,
    DOMAINS,
    ROOM_DOMAINS,
    CompletionHand64,
    cue_mask,
    load_pacs,
    make_cue,
)
from .validate import _seed_all

SIZE = 64
DEFAULT_SEEDS = [0]
ACADEMY_EPOCHS = 20
STREAM_EPOCHS = 15
BATCH = 128
LR = 1e-3
OLD = [ACADEMY_DOMAIN, ROOM_DOMAINS[0], ROOM_DOMAINS[1]]
WEIGHTS_REL = Path("demo") / "demo_state.npz"
RESULTS_REL = Path("results") / "demo"


# --------------------------------------------------------------------------- #
# weights
# --------------------------------------------------------------------------- #
def _select_device(name: str = "auto") -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "mps" or (name == "auto" and torch.backends.mps.is_available()):
        return torch.device("mps")
    return torch.device("cpu")


def save_state(path: Path, eye, hand, mlp, mu, sd, meta: dict) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {"mu": mu.cpu().float().numpy(), "sd": sd.cpu().float().numpy(),
              "meta": np.array(json.dumps(meta))}
    for prefix, mod in (("eye", eye), ("hand", hand), ("mlp", mlp)):
        for k, v in mod.state_dict().items():
            arrays[f"{prefix}|{k}"] = v.detach().cpu().half().numpy()
    np.savez_compressed(path, **arrays)
    return path.stat().st_size


def load_state(path: Path, device):
    z = np.load(path, allow_pickle=False)
    with torch.no_grad():
        eye = EyeCanvas().to(device)
        hand = HandAdapter().to(device)
        d_lat = 4 * 8 * 8
        mlp = CompletionHand64(d=d_lat, hidden=MLP_HIDDEN).to(device)
        for prefix, mod in (("eye", eye), ("hand", hand), ("mlp", mlp)):
            sd = {k.split("|", 1)[1]: torch.from_numpy(z[k].astype(np.float32)).to(device)
                  for k in z.files if k.startswith(prefix + "|")}
            mod.load_state_dict(sd)
            mod.eval()
            for p in mod.parameters():
                p.requires_grad_(False)
    mu = torch.from_numpy(z["mu"]).float()
    sd = torch.from_numpy(z["sd"]).float()
    meta = json.loads(str(z["meta"]))
    return eye, hand, mlp, mu, sd, meta


# --------------------------------------------------------------------------- #
# training / export
# --------------------------------------------------------------------------- #
def train_demo(root: Path, seed: int = 0, device=None, weights_rel: Path = WEIGHTS_REL,
               results_rel: Path = RESULTS_REL, log=print) -> dict:
    device = device or _select_device("auto")
    weights_path = root / weights_rel
    out_dir = root / results_rel
    out_dir.mkdir(parents=True, exist_ok=True)
    log(f"[demo] training seed {seed} on {device}")
    t0 = time.time()
    pacs = load_pacs(root / "data/pacs")
    ae = load_canvas(device)
    _seed_all(seed)
    train, test = pacs["train"], pacs["test"]
    L_train = {d: native_latents(ae, train[d], device) for d in DOMAINS}

    eye = EyeCanvas().to(device)
    hand = HandAdapter().to(device)
    train_eye_hand(eye, hand, train[ACADEMY_DOMAIN], L_train[ACADEMY_DOMAIN],
                   epochs=ACADEMY_EPOCHS, batch=BATCH, lr=LR, seed=100 + seed, device=device)
    for p in eye.parameters():
        p.requires_grad_(False)
    eye.eval()
    E_train = {d: eye(train[d].to(device)).cpu() for d in DOMAINS}
    E_test = {d: eye(test[d].to(device)).cpu() for d in DOMAINS}
    # archive-interleaved stream, the Step 9 protocol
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
    old_mse = float(np.mean([old_eval[d] for d in OLD]))

    arch_imgs = torch.cat([train[d] for d in DOMAINS], dim=0)
    E_arch = torch.cat([E_train[d] for d in DOMAINS], dim=0)
    with torch.no_grad():
        z_full_arch = hand(E_arch.to(device)).flatten(1).cpu()
    mu = z_full_arch.mean(0, keepdim=True)
    sd = z_full_arch.std(0, keepdim=True) + 1e-6
    mlp = train_completion_mlp(eye, hand, arch_imgs, E_arch, mu, sd,
                               seed=6000 + seed, device=device)
    meta = {"seed": seed, "protocol": "Step 9 frozen-canvas studio, archive stream, MLP",
            "image_size": SIZE, "old_mse": old_mse}
    wbytes = save_state(weights_path, eye, hand, mlp, mu, sd, meta)
    log(f"[demo] saved {weights_path} ({wbytes/1e6:.2f} MB)")
    log(f"[demo] archive-streamed Hand old MSE = {old_mse:.4f}")

    # held-out report (same functions as Steps 9 & 12)
    hand.load_state_dict({k: v.to(device) for k, v in hand.state_dict().items()})
    cue_base = eval_cue_base(eye, hand, mlp, ae, test, mu, sd, device)
    ob = openbook_eval(eye, hand, ae, mlp, arch_imgs, E_arch, test, mu, sd, device)
    report = {
        "project": "ATELIER", "stage": "step 15 - draw from a fragment demo (v2.2)",
        "seed": seed, "device": str(device), "weights_bytes": wbytes,
        "weights_file": str(weights_rel),
        "params": {
            "eye": sum(p.numel() for p in eye.parameters()),
            "hand": sum(p.numel() for p in hand.parameters()),
            "completion_mlp": sum(p.numel() for p in mlp.parameters()),
            "canvas_total": sum(p.numel() for p in ae.parameters()),
        },
        "old_mse_archive_hand": old_mse,
        "per_domain_old": old_eval,
        "held_out_cues": {
            cue: {**{k: float(v) for k, v in cue_base[cue].items()},
                  "archive_knn_mean16": float(ob[cue]["knn_mean16"]),
                  "archive_mlp_resid16": float(ob[cue]["mlp_resid16"]),
                  "archive_resid_gain_pct": 100.0 * (cue_base[cue]["closed_mlp"] - ob[cue]["mlp_resid16"])
                  / cue_base[cue]["closed_mlp"]}
            for cue in CUE_NAMES
        },
        "seconds": time.time() - t0,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    with open(out_dir / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["section", "key", "value"])
        w.writerow(["weights_bytes", "", wbytes])
        w.writerow(["old_mse_archive_hand", "", f"{old_mse:.6f}"])
        for cue, h in report["held_out_cues"].items():
            for k, v in h.items():
                w.writerow(["held_out_" + k, cue, f"{v:.6f}"])
    log(f"[demo] report -> {out_dir / 'report.json'}  ({report['seconds']:.1f}s)")
    for cue in CUE_NAMES:
        h = report["held_out_cues"][cue]
        log(f"  {cue:<7} raw {h['raw']:.4f} | mlp {h['closed_mlp']:.4f} | "
            f"archive resid {h['archive_mlp_resid16']:.4f} (+{h['archive_resid_gain_pct']:.2f}%)")
    return report


# --------------------------------------------------------------------------- #
# browser export (docs/assets/demo)
# --------------------------------------------------------------------------- #
WEB_REL = Path("docs") / "assets" / "demo"


def export_web(root: Path, weights_rel: Path = WEIGHTS_REL, web_rel: Path = WEB_REL,
               n_per_domain: int = 8, log=print) -> dict:
    """Export float16 weights + held-out sample plates + precomputed open-book
    tiles for the static browser demo (docs/demo.html). No server needed."""
    web_dir = root / web_rel
    samples_dir = web_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    device = _select_device("auto")
    weights_path = root / weights_rel
    eye, hand, mlp, mu, sd, meta = load_state(weights_path, torch.device("cpu"))
    ae = load_canvas(torch.device("cpu"))

    tensors = {}
    blobs = []
    offset = 0
    for prefix, mod in (("eye.", eye), ("hand.", hand), ("mlp.", mlp)):
        for k, v in mod.state_dict().items():
            name = prefix + k
            arr = v.detach().cpu().half().numpy().tobytes()
            tensors[name] = {"shape": list(v.shape), "offset": offset, "nbytes": len(arr),
                             "dtype": "float16"}
            blobs.append(arr)
            offset += len(arr)
    for k, v in ae.decoder.state_dict().items():
        name = "dec." + k
        arr = v.detach().cpu().half().numpy().tobytes()
        tensors[name] = {"shape": list(v.shape), "offset": offset, "nbytes": len(arr),
                         "dtype": "float16"}
        blobs.append(arr)
        offset += len(arr)
    for name, arr in (("mu", mu.reshape(-1).float().numpy()), ("sd", sd.reshape(-1).float().numpy())):
        b = arr.astype(np.float32).tobytes()
        tensors[name] = {"shape": list(arr.shape), "offset": offset, "nbytes": len(b),
                         "dtype": "float32"}
        blobs.append(b)
        offset += len(b)
    (web_dir / "weights.bin").write_bytes(b"".join(blobs))
    manifest = {"version": 1, "weights_bytes": offset, "seed": int(meta.get("seed", 0)),
                "old_mse": float(meta.get("old_mse", 0.0)), "tensors": tensors}
    (web_dir / "weights.json").write_text(json.dumps(manifest, indent=1) + "\n")
    log(f"[web] weights: {offset/1e6:.2f} MB -> {web_dir / 'weights.bin'}")

    samples = []
    if (root / "data" / "pacs" / "train.parquet").exists():
        pacs = load_pacs(root / "data/pacs")
        engine = DemoEngine(root, weights_path, device, load_pacs_data=True, log=log)
        rng = np.random.default_rng(7)
        for dom in OLD:
            x = pacs["test"][dom]
            idxs = np.sort(rng.choice(x.shape[0], size=min(n_per_domain, x.shape[0]),
                                      replace=False))
            for idx in idxs:
                idx = int(idx)
                sid = f"{dom}_{idx}"
                orig = x[idx]
                arr = (orig.permute(1, 2, 0).clamp(0, 1).numpy() * 255.0).round().astype(np.uint8)
                Image.fromarray(arr).save(samples_dir / f"{sid}.png")
                entry = {"id": sid, "domain": dom, "index": idx, "file": f"samples/{sid}.png",
                         "openbook": {}}
                for cue in CUE_NAMES:
                    frag = make_cue(orig.unsqueeze(0), cue)[0]
                    out = engine.complete(frag, orig, cue, True)
                    ob_file = f"samples/ob_{sid}_{cue}.png"
                    (samples_dir / f"ob_{sid}_{cue}.png").write_bytes(
                        base64.b64decode(out["open_book"].split(",", 1)[1]))
                    entry["openbook"][cue] = {
                        "file": ob_file,
                        "mse_open_book": float(out["mse"]["open_book"]),
                        "mse_completion": float(out["mse"]["completion"]),
                        "mse_raw": float(out["mse"]["raw"]),
                    }
                samples.append(entry)
        (web_dir / "samples.json").write_text(json.dumps({"samples": samples}, indent=1) + "\n")
        log(f"[web] samples: {len(samples)} held-out plates + precomputed open-book tiles")
    else:
        (web_dir / "samples.json").write_text(json.dumps({"samples": []}) + "\n")
        log("[web] no data/pacs: samples.json left empty (draw-from-scratch only)")
    return {"weights_bytes": offset, "n_samples": len(samples)}


# --------------------------------------------------------------------------- #
# image helpers
# --------------------------------------------------------------------------- #
def to_data_url(img: torch.Tensor) -> str:
    """(3,H,W) float in [0,1] -> PNG data URL."""
    arr = (img.detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def from_data_url(url: str) -> torch.Tensor:
    raw = base64.b64decode(url.split(",", 1)[1])
    im = Image.open(io.BytesIO(raw)).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


# --------------------------------------------------------------------------- #
# inference engine
# --------------------------------------------------------------------------- #
class DemoEngine:
    def __init__(self, root: Path, weights_path: Path, device, load_pacs_data: bool = True,
                 log=print):
        self.root = root
        self.device = device
        self.log = log
        self.eye, self.hand, self.mlp, self.mu, self.sd, self.meta = load_state(weights_path, device)
        self.ae = load_canvas(device)
        self.mu_d = self.mu.to(device)
        self.sd_d = self.sd.to(device)
        self.lock = threading.Lock()
        self.rng = np.random.default_rng()
        self.pacs = None
        self.arch = None
        if load_pacs_data and (root / "data" / "pacs" / "train.parquet").exists():
            try:
                self.pacs = load_pacs(root / "data/pacs", verbose=False)
                self.log("[demo] PACS loaded: sample plates + Archive open book enabled")
            except Exception as exc:  # pragma: no cover
                self.log(f"[demo] PACS unavailable ({exc!r}); sample/open book disabled")
        self._archive_base = None
        self._delta = {}

    # ---- samples -----------------------------------------------------------
    def sample_plate(self, domain: str = "any") -> dict:
        if self.pacs is None:
            raise RuntimeError("PACS data not available")
        dom = domain if domain in OLD else str(self.rng.choice(OLD))
        x = self.pacs["test"][dom]
        idx = int(self.rng.integers(0, x.shape[0]))
        return {"plate": to_data_url(x[idx]), "domain": dom, "index": idx}

    # ---- archive open book (Step 9 protocol) --------------------------------
    def _ensure_archive_base(self) -> None:
        if self._archive_base is not None:
            return
        if self.pacs is None:
            raise RuntimeError("Archive needs data/pacs")
        t0 = time.time()
        train = self.pacs["train"]
        imgs = torch.cat([train[d] for d in DOMAINS], dim=0)
        with torch.no_grad():
            es = []
            for i in range(0, imgs.shape[0], 256):
                es.append(self.eye(imgs[i:i + 256].to(self.device)).cpu())
            E = torch.cat(es, dim=0)
            z_full = self.hand(E.to(self.device)).flatten(1).cpu()
        self._archive_base = (imgs, z_full)
        self.log(f"[demo] archive base ready ({imgs.shape[0]} plates) in {time.time() - t0:.1f}s")

    def _ensure_delta(self, cue: str) -> None:
        if cue in self._delta:
            return
        self._ensure_archive_base()
        imgs, z_full = self._archive_base
        t0 = time.time()
        cue_arch = make_cue(imgs, cue)
        with torch.no_grad():
            es = []
            for i in range(0, cue_arch.shape[0], 256):
                es.append(self.eye(cue_arch[i:i + 256].to(self.device)).cpu())
            E_cue = torch.cat(es, dim=0)
            z_cue = self.hand(E_cue.to(self.device)).flatten(1)
            z_mlp = (self.mlp((z_cue - self.mu_d) / self.sd_d) * self.sd_d + self.mu_d).cpu()
        self._delta[cue] = (z_full - z_mlp).numpy().astype(np.float32)
        self.log(f"[demo] archive deltas for {cue} in {time.time() - t0:.1f}s")

    # ---- the loop ----------------------------------------------------------
    @torch.no_grad()
    def complete(self, fragment: torch.Tensor, original: torch.Tensor | None,
                 cue: str | None, open_book: bool) -> dict:
        t0 = time.time()
        x = fragment.unsqueeze(0).to(self.device)
        z_cue = self.hand(self.eye(x))                      # (1,4,8,8)
        raw = render_canvas(self.ae, z_cue, self.device)[0]
        z_mlp = (self.mlp(((z_cue.flatten(1)) - self.mu_d) / self.sd_d) * self.sd_d
                 + self.mu_d).view(1, 4, 8, 8)
        completion = render_canvas(self.ae, z_mlp, self.device)[0]

        ob_img = None
        mse = {"raw": None, "completion": None, "open_book": None}
        if original is not None:
            mse["raw"] = float(((raw - original) ** 2).mean())
            mse["completion"] = float(((completion - original) ** 2).mean())

        if open_book:
            if self.pacs is None:
                raise RuntimeError("Archive open book needs data/pacs")
            if cue not in CUE_NAMES:
                raise RuntimeError("open book needs a standard cue (hole16 / hole32 / half)")
            self._ensure_delta(cue)
            imgs, z_full = self._archive_base
            delta = self._delta[cue]
            mask = cue_mask(fragment.unsqueeze(0), cue)[0]
            vis = (mask.reshape(-1) > 0).cpu()
            A = imgs.reshape(imgs.shape[0], -1)[:, vis].to(self.device).float()
            q = fragment.reshape(-1)[vis].to(self.device).float()
            An = (A * A).sum(1).unsqueeze(0)
            D = (q * q).sum().unsqueeze(0) + An - 2.0 * (q @ A.T)
            negd, idx = torch.topk(-D, KNN_K, dim=1)
            topd = (-negd).clamp_min(0).cpu().numpy()[0]
            w = 1.0 / (topd + 1e-6)
            w = w / w.sum()
            corr = (delta[idx.cpu().numpy()[0]] * w[:, None]).sum(0)
            z_ob = (z_mlp.flatten(1).cpu().numpy()[0] + corr).astype(np.float32)
            ob_img = render_canvas(self.ae, torch.from_numpy(z_ob).view(1, 4, 8, 8),
                                   self.device)[0]
            if original is not None:
                mse["open_book"] = float(((ob_img - original) ** 2).mean())

        out = {
            "fragment": to_data_url(fragment),
            "raw": to_data_url(raw),
            "completion": to_data_url(completion),
            "open_book": to_data_url(ob_img) if ob_img is not None else None,
            "mse": mse,
            "seconds": time.time() - t0,
        }
        return out


# --------------------------------------------------------------------------- #
# HTML page
# --------------------------------------------------------------------------- #
PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ATELIER — draw from a fragment</title>
<style>
  :root { --bg:#080a0f; --panel:#111621; --line:#263041; --ink:#ece6da; --muted:#8b94a6;
          --cyan:#6ee7ff; --amber:#ffb454; --green:#8ef0aa; --violet:#b58cff; --coral:#ff6b7a; }
  * { box-sizing: border-box; }
  body { margin:0; background:radial-gradient(1200px 600px at 60% -10%, #16202f 0%, var(--bg) 60%);
         color:var(--ink); font-family:ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif; }
  header { max-width:1180px; margin:0 auto; padding:30px 22px 10px; }
  .eyebrow { color:var(--muted); font-family:ui-monospace,SFMono-Regular,Menlo,monospace;
             font-size:11px; letter-spacing:.2em; text-transform:uppercase; }
  h1 { margin:8px 0 6px; font-size:34px; letter-spacing:-.02em; font-weight:650; }
  .sub { color:#b8b0a0; max-width:860px; line-height:1.55; font-size:14.5px; margin:0; }
  .badges { display:flex; gap:8px; flex-wrap:wrap; margin-top:14px; }
  .badge { font-family:ui-monospace,Menlo,monospace; font-size:11px; color:#cdd6e6;
           border:1px solid var(--line); background:#0d121b; padding:5px 9px; border-radius:999px; }
  .badge b { color:var(--cyan); font-weight:600; }
  main { max-width:1180px; margin:0 auto; padding:18px 22px 40px; display:grid;
         grid-template-columns: minmax(320px, 1.05fr) minmax(320px, 1fr); gap:22px; align-items:start; }
  @media (max-width: 900px) { main { grid-template-columns: 1fr; } }
  .card { background:linear-gradient(180deg,#111621 0%,#0d1119 100%); border:1px solid var(--line);
          border-radius:16px; padding:16px; box-shadow:0 20px 50px rgba(0,0,0,.35); }
  .card h2 { margin:0 0 10px; font-size:13px; letter-spacing:.14em; text-transform:uppercase;
             color:var(--muted); font-family:ui-monospace,Menlo,monospace; font-weight:500; }
  .padwrap { position:relative; width:100%; aspect-ratio:1/1; max-width:460px; margin:0 auto 12px;
             border-radius:12px; overflow:hidden; border:1px solid #2a3547; background:#000; }
  #pad { width:100%; height:100%; display:block; image-rendering:pixelated; cursor:crosshair;
         touch-action:none; }
  .padwrap .tag { position:absolute; left:10px; top:10px; font-family:ui-monospace,Menlo,monospace;
                  font-size:10px; letter-spacing:.12em; text-transform:uppercase; color:#dfe7f5;
                  background:rgba(5,8,13,.72); padding:4px 8px; border-radius:999px;
                  border:1px solid rgba(255,255,255,.12); pointer-events:none; }
  .row { display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin-bottom:10px; }
  button, select { font:inherit; font-size:12.5px; color:var(--ink); background:#162031;
                   border:1px solid #2b3850; border-radius:9px; padding:7px 11px; cursor:pointer; }
  button:hover { border-color:#51688f; }
  button.primary { background:linear-gradient(180deg,#ffc56b,#f3a43a); color:#1b1304; border-color:#f3a43a;
                   font-weight:650; }
  button.active { border-color:var(--cyan); box-shadow:0 0 0 1px var(--cyan) inset; color:var(--cyan); }
  button:disabled { opacity:.4; cursor:not-allowed; }
  .seg { display:inline-flex; border:1px solid #2b3850; border-radius:9px; overflow:hidden; }
  .seg button { border:0; border-radius:0; padding:7px 10px; background:#121a28; }
  .seg button + button { border-left:1px solid #2b3850; }
  .swatch { width:22px; height:22px; padding:0; border-radius:50%; border:2px solid #2b3850; }
  .swatch.active { border-color:var(--cyan); }
  input[type="color"] { width:26px; height:26px; padding:0; border:2px solid #2b3850; border-radius:50%;
                        background:none; cursor:pointer; -webkit-appearance:none; appearance:none; }
  input[type="color"]::-webkit-color-swatch-wrapper { padding:0; }
  input[type="color"]::-webkit-color-swatch { border:none; border-radius:50%; }
  input[type="color"]::-moz-color-swatch { border:none; border-radius:50%; }
  input[type="color"].active { border-color:var(--cyan); box-shadow:0 0 0 2px rgba(110,231,255,.28); }
  .picker { display:inline-flex; align-items:center; gap:5px; font-size:11.5px; color:var(--muted); cursor:pointer; }
  label.chk { display:inline-flex; align-items:center; gap:6px; font-size:12.5px; color:#cdd3df; }
  .hint { color:var(--muted); font-size:12px; line-height:1.5; margin:6px 0 0; }
  .ref { display:flex; align-items:center; gap:12px; margin-top:10px; }
  #ref { width:84px; height:84px; image-rendering:pixelated; border-radius:8px; border:1px solid #2a3547;
         background:#000; }
  .reftext { font-size:12px; color:var(--muted); line-height:1.45; }
  .results { display:grid; grid-template-columns:1fr 1fr; gap:12px; }
  @media (max-width: 520px) { .results { grid-template-columns:1fr; } }
  .tile { background:#0b1018; border:1px solid #222d3e; border-radius:12px; padding:10px; }
  .tile.hidden { display:none; }
  .tile img { width:100%; aspect-ratio:1/1; image-rendering:pixelated; border-radius:8px;
              background:#000; display:block; border:1px solid #1d2737; }
  .tile .cap { display:flex; justify-content:space-between; align-items:baseline; margin-top:8px;
               font-family:ui-monospace,Menlo,monospace; font-size:10.5px; letter-spacing:.08em;
               text-transform:uppercase; color:#aab4c7; gap:6px; }
  .tile .mse { color:var(--amber); font-size:11px; white-space:nowrap; }
  .tile.best .cap { color:var(--green); }
  .status { font-family:ui-monospace,Menlo,monospace; font-size:11.5px; color:var(--muted);
            margin-top:10px; min-height:18px; }
  .status.busy { color:var(--cyan); }
  footer { max-width:1180px; margin:0 auto; padding:0 22px 34px; color:#6f7a8e; font-size:12px;
           line-height:1.6; }
  code { font-family:ui-monospace,Menlo,monospace; color:#c9d4e8; }
</style>
</head>
<body>
<header>
  <div class="eyebrow">ATELIER · Step 15 · the studio in a page</div>
  <h1>Draw from a fragment.</h1>
  <p class="sub">Paint a fragment — or load a held-out PACS plate and hide part of it. The <b>Hand</b> guesses blind from what it sees; <b>CompletionHand64</b> completes the missing part; and, with PACS present, the <b>Archive</b> pulls the 16 nearest plates and trims the completion open-book. 64×64 RGB, frozen TAESD canvas, EyeCanvas 170,212 frozen, HandAdapter 74,436 plastic.</p>
  <div class="badges">
    <span class="badge" id="b-weights"><b>weights</b> loading…</span>
    <span class="badge" id="b-archive"><b>archive</b> …</span>
    <span class="badge"><b>open book</b> k = 16 nearest · Step 9 residual</span>
  </div>
</header>
<main>
  <section class="card">
    <h2>The fragment</h2>
    <div class="padwrap"><canvas id="pad" width="64" height="64"></canvas><div class="tag" id="pad-tag">blank canvas</div></div>
    <div class="row">
      <button id="btn-sample" type="button">Load held-out plate</button>
      <select id="domain" title="culture">
        <option value="any">any old culture</option>
        <option value="photo">photo</option>
        <option value="art_painting">art painting</option>
        <option value="cartoon">cartoon</option>
      </select>
      <button id="btn-clear" type="button">Clear</button>
    </div>
    <div class="row" id="cue-row">
      <span class="hint" style="margin:0">Hide:</span>
      <button id="cue-hole16" type="button" data-cue="hole16">hole 16×16</button>
      <button id="cue-hole32" type="button" data-cue="hole32">hole 32×32</button>
      <button id="cue-half" type="button" data-cue="half">lower half</button>
    </div>
    <div class="row">
      <span class="seg">
        <button id="tool-brush" type="button" class="active">Brush</button>
        <button id="tool-eraser" type="button">Eraser</button>
      </span>
      <button class="swatch active" data-color="#d9c9a8" style="background:#d9c9a8" title="cream"></button>
      <button class="swatch" data-color="#8d99ae" style="background:#8d99ae" title="grey"></button>
      <button class="swatch" data-color="#6ee7ff" style="background:#6ee7ff" title="cyan"></button>
      <button class="swatch" data-color="#ffb454" style="background:#ffb454" title="amber"></button>
      <button class="swatch" data-color="#8ef0aa" style="background:#8ef0aa" title="green"></button>
      <label class="picker" title="Custom brush colour"><input id="colorpick" type="color" value="#d9c9a8" aria-label="Custom brush colour"><span>custom</span></label>
      <label style="display:inline-flex;align-items:center;gap:6px;font-size:11.5px;color:var(--muted)">size
        <input id="brush" type="range" min="2" max="16" value="6" style="width:74px">
      </label>
    </div>
    <div class="row">
      <label class="chk"><input id="openbook" type="checkbox" checked> Open book: Archive residual (needs a cue + PACS)</label>
    </div>
    <div class="ref" id="ref-wrap" style="display:none">
      <canvas id="ref" width="64" height="64"></canvas>
      <div class="reftext" id="ref-text">Reference plate</div>
    </div>
    <p class="hint">Tips: load a held-out plate, then hide a hole or the lower half — or paint a fragment from scratch and let the studio finish it. The eraser hides pixels too.</p>
  </section>
  <section class="card">
    <h2>What the studio draws</h2>
    <div class="results">
      <div class="tile" id="tile-fragment"><img id="img-fragment" alt="fragment"><div class="cap"><span>fragment</span><span class="mse"></span></div></div>
      <div class="tile" id="tile-raw"><img id="img-raw" alt="blind Hand"><div class="cap"><span>blind Hand</span><span class="mse" id="mse-raw"></span></div></div>
      <div class="tile" id="tile-completion"><img id="img-completion" alt="completion"><div class="cap"><span>CompletionHand64</span><span class="mse" id="mse-completion"></span></div></div>
      <div class="tile hidden" id="tile-openbook"><img id="img-openbook" alt="open book"><div class="cap"><span>open book · Archive</span><span class="mse" id="mse-openbook"></span></div></div>
    </div>
    <div class="status" id="status">ready.</div>
  </section>
</main>
<footer>
  The studio: <code>EyeCanvas</code> 170,212 (frozen after Academy) → <code>HandAdapter</code> 74,436 (plastic) → frozen <code>TAESD</code> decoder 1,222,531; <code>CompletionHand64</code> 525,568; raw Archive 7,993 PACS train plates = 98.2 MB (loaded only when <code>data/pacs</code> exists). Weights: <code>demo/demo_state.npz</code> · run <code>python -m atelier.demo</code> locally.
</footer>
<script>
const pad = document.getElementById('pad');
const ctx = pad.getContext('2d', { willReadFrequently: true });
const refCv = document.getElementById('ref');
const refCtx = refCv.getContext('2d');
const CUE_BOXES = { hole16:[24,40,24,40], hole32:[16,48,16,48], half:[32,64,0,64] };
const S = 64;
let status = null;
let original = null;        // ImageData (64x64) of the loaded held-out plate, or null
let cue = null;
let tool = 'brush';
let color = '#d9c9a8';
let brush = 6;
let drawing = false;
let busy = false, pending = false;
let reqSeq = 0;

const el = id => document.getElementById(id);
const setStatus = (t, isBusy=false) => { const s = el('status'); s.textContent = t; s.classList.toggle('busy', isBusy); };

function fillBlack() { ctx.fillStyle = '#000'; ctx.fillRect(0, 0, S, S); }
fillBlack();

function loadImage(url) {
  return new Promise((res, rej) => {
    const im = new Image();
    im.onload = () => res(im);
    im.onerror = rej;
    im.src = url;
  });
}
function drawUrlToCtx(c, url) {
  return loadImage(url).then(im => { c.clearRect(0,0,S,S); c.drawImage(im, 0, 0, S, S); });
}

async function refreshStatus() {
  try {
    const r = await fetch('/api/status');
    status = await r.json();
    el('b-weights').innerHTML = `<b>weights</b> ${(status.weights_bytes/1e6).toFixed(2)} MB · seed ${status.seed} · old MSE ${status.old_mse.toFixed(4)}`;
    el('b-archive').innerHTML = status.pacs
      ? `<b>archive</b> 7,993 plates · ready locally (98.2 MB)`
      : `<b>archive</b> unavailable — no data/pacs (draw from scratch works)`;
    el('btn-sample').disabled = !status.pacs;
    updateOpenBookState();
    setStatus(status.pacs ? 'ready — load a held-out plate, hide a part of it, or paint your own fragment.'
                          : 'ready — paint a fragment and let the studio complete it (PACS not found for sample plates / open book).');
  } catch (e) { setStatus('status error: ' + e); }
}

function syncCueButtons() {
  document.querySelectorAll('#cue-row button').forEach(b => b.classList.toggle('active', b.dataset.cue === cue));
}
function syncToolButtons() {
  el('tool-brush').classList.toggle('active', tool === 'brush');
  el('tool-eraser').classList.toggle('active', tool === 'eraser');
}

async function loadSample() {
  if (!status || !status.pacs) return;
  setStatus('loading a held-out plate…', true);
  try {
    const dom = el('domain').value;
    const r = await fetch('/api/sample?domain=' + encodeURIComponent(dom));
    const data = await r.json();
    if (!r.ok) throw new Error(data.error || 'sample failed');
    original = new ImageData(new Uint8ClampedArray(S * S * 4), S, S);
    await drawUrlToCtx(refCtx, data.plate);
    original = refCtx.getImageData(0, 0, S, S);
    ctx.putImageData(original, 0, 0);
    cue = null; syncCueButtons();
    el('ref-wrap').style.display = 'flex';
    el('ref-text').innerHTML = `Reference plate · held-out <b>${data.domain.replace('_',' ')}</b> test #${data.index}<br>loaded from PACS (never in the Archive)`;
    el('pad-tag').textContent = 'held-out plate';
    updateOpenBookState();
    requestComplete();
  } catch (e) { setStatus('sample error: ' + e.message); }
}

function applyCue(name) {
  if (!original) { setStatus('load a held-out plate first, or paint your own fragment.'); return; }
  ctx.putImageData(original, 0, 0);
  const [r0, r1, c0, c1] = CUE_BOXES[name];
  ctx.fillStyle = '#000';
  ctx.fillRect(c0, r0, c1 - c0, r1 - r0);
  cue = name; syncCueButtons();
  el('pad-tag').textContent = 'holding out ' + name.replace('hole', 'hole ');
  updateOpenBookState();
  requestComplete();
}

function evtPos(e) {
  const r = pad.getBoundingClientRect();
  return [Math.floor((e.clientX - r.left) / r.width * S), Math.floor((e.clientY - r.top) / r.height * S)];
}
function strokeTo(x, y) {
  ctx.fillStyle = tool === 'eraser' ? '#000' : color;
  ctx.beginPath();
  ctx.arc(x + 0.5, y + 0.5, brush / 2, 0, Math.PI * 2);
  ctx.fill();
}
pad.addEventListener('pointerdown', e => {
  pad.setPointerCapture(e.pointerId);
  drawing = true;
  cue = null; syncCueButtons();          // custom edits -> not a standard cue
  updateOpenBookState();
  const [x, y] = evtPos(e); strokeTo(x, y);
  el('pad-tag').textContent = original ? 'edited fragment' : 'your fragment';
});
pad.addEventListener('pointermove', e => {
  if (!drawing) return;
  const [x, y] = evtPos(e); strokeTo(x, y);
});
pad.addEventListener('pointerup', () => {
  if (!drawing) return;
  drawing = false;
  requestComplete();
});
pad.addEventListener('pointercancel', () => { drawing = false; });

function updateOpenBookState() {
  const ob = el('openbook');
  const can = !!(status && status.pacs && cue && CUE_NAMES.includes(cue));
  ob.disabled = !can;
}

function requestComplete() {
  if (busy) { pending = true; return; }
  runComplete();
}
async function runComplete() {
  busy = true; pending = false;
  const seq = ++reqSeq;
  setStatus('the studio is looking, guessing and completing…', true);
  try {
    const body = {
      fragment: pad.toDataURL('image/png'),
      original: original ? refCv.toDataURL('image/png') : null,
      cue: cue,
      open_book: el('openbook').checked && !!cue,
    };
    const r = await fetch('/api/complete', { method:'POST', headers:{'Content-Type':'application/json'},
                                             body: JSON.stringify(body) });
    const data = await r.json();
    if (!r.ok) throw new Error(data.error || 'complete failed');
    if (seq === reqSeq) {
      el('img-fragment').src = data.fragment;
      el('img-raw').src = data.raw;
      el('img-completion').src = data.completion;
      const fmt = v => v == null ? '' : 'MSE ' + v.toFixed(4);
      el('mse-raw').textContent = fmt(data.mse.raw);
      el('mse-completion').textContent = fmt(data.mse.completion);
      const hasOB = !!data.open_book;
      el('tile-openbook').classList.toggle('hidden', !hasOB);
      if (hasOB) {
        el('img-openbook').src = data.open_book;
        el('mse-openbook').textContent = fmt(data.mse.open_book);
      }
      // highlight the best closed-book/open-book result if we have a reference
      const tiles = ['raw','completion'].concat(hasOB ? ['open_book'] : []);
      let best = null, bestV = Infinity;
      for (const t of tiles) { const v = data.mse[t]; if (v != null && v < bestV) { bestV = v; best = t; } }
      el('tile-raw').classList.toggle('best', best === 'raw');
      el('tile-completion').classList.toggle('best', best === 'completion');
      el('tile-openbook').classList.toggle('best', best === 'open_book');
      const parts = [`done in ${(data.seconds*1000).toFixed(0)} ms`];
      if (hasOB) parts.push('open book: 16 nearest Archive plates, weighted residual');
      else if (el('openbook').disabled) parts.push('open book needs a standard cue + PACS');
      setStatus(parts.join(' · '));
    }
  } catch (e) {
    setStatus('error: ' + e.message);
  } finally {
    busy = false;
    if (pending) requestComplete();
  }
}
const CUE_NAMES = ['hole16', 'hole32', 'half'];

el('btn-sample').addEventListener('click', loadSample);
el('btn-clear').addEventListener('click', () => {
  fillBlack(); original = null; cue = null; syncCueButtons();
  el('ref-wrap').style.display = 'none'; el('pad-tag').textContent = 'blank canvas';
  updateOpenBookState(); requestComplete();
});
document.querySelectorAll('#cue-row button').forEach(b => b.addEventListener('click', () => applyCue(b.dataset.cue)));
el('tool-brush').addEventListener('click', () => { tool = 'brush'; syncToolButtons(); });
el('tool-eraser').addEventListener('click', () => { tool = 'eraser'; syncToolButtons(); });
document.querySelectorAll('.swatch').forEach(b => b.addEventListener('click', () => {
  color = b.dataset.color;
  const pick = document.getElementById('colorpick');
  pick.value = color; pick.classList.remove('active');
  document.querySelectorAll('.swatch').forEach(x => x.classList.toggle('active', x === b));
  tool = 'brush'; syncToolButtons();
}));
document.getElementById('colorpick').addEventListener('input', e => {
  color = e.target.value;
  document.querySelectorAll('.swatch').forEach(x => x.classList.remove('active'));
  e.target.classList.add('active');
  tool = 'brush'; syncToolButtons();
});
el('brush').addEventListener('input', e => { brush = parseInt(e.target.value, 10); });
el('openbook').addEventListener('change', () => { requestComplete(); });
el('domain').addEventListener('change', () => { if (original) loadSample(); });

refreshStatus();
</script>
</body>
</html>
"""


# --------------------------------------------------------------------------- #
# server
# --------------------------------------------------------------------------- #
def make_handler(engine: DemoEngine):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # quiet
            return

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj: dict):
            self._send(code, json.dumps(obj).encode("utf-8"), "application/json")

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
                return
            if parsed.path == "/api/status":
                self._json(200, {
                    "ok": True, "pacs": engine.pacs is not None,
                    "domains": OLD, "cues": CUE_NAMES,
                    "device": str(engine.device),
                    "seed": engine.meta.get("seed"),
                    "old_mse": float(engine.meta.get("old_mse", 0.0)),
                    "weights_bytes": int(engine.meta.get("weights_bytes", 0)),
                })
                return
            if parsed.path == "/api/sample":
                q = parse_qs(parsed.query)
                dom = q.get("domain", ["any"])[0]
                try:
                    with engine.lock:
                        out = engine.sample_plate(dom)
                    self._json(200, out)
                except Exception as exc:
                    self._json(400, {"error": str(exc)})
                return
            self._json(404, {"error": "not found"})

        def do_POST(self):
            parsed = urlparse(self.path)
            if parsed.path != "/api/complete":
                self._json(404, {"error": "not found"})
                return
            try:
                n = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(n).decode("utf-8"))
                frag = from_data_url(req["fragment"])
                orig = from_data_url(req["original"]) if req.get("original") else None
                cue = req.get("cue")
                if cue not in CUE_NAMES:
                    cue = None
                with engine.lock:
                    out = engine.complete(frag, orig, cue, bool(req.get("open_book")))
                self._json(200, out)
            except Exception as exc:
                self._json(400, {"error": str(exc)})

    return Handler


def serve(root: Path, weights_path: Path, host: str, port: int, device_name: str,
          load_pacs_data: bool = True, log=print):
    device = _select_device(device_name)
    engine = DemoEngine(root, weights_path, device, load_pacs_data=load_pacs_data, log=log)
    engine.meta["weights_bytes"] = weights_path.stat().st_size
    httpd = ThreadingHTTPServer((host, port), make_handler(engine))
    log(f"[demo] serving http://{host}:{port}  (device={device}, weights={weights_path})")
    log("[demo] Ctrl-C to stop")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:  # pragma: no cover
        log("\n[demo] stopped")
    finally:
        httpd.server_close()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="ATELIER step 15 - draw from a fragment (local demo)")
    ap.add_argument("--train", action="store_true", help="train + export weights and results/demo")
    ap.add_argument("--export-web", action="store_true",
                    help="export float16 weights + samples for the static browser demo")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--weights", default=str(WEIGHTS_REL))
    ap.add_argument("--no-pacs", action="store_true", help="serve without loading PACS samples/archive")
    args = ap.parse_args(argv)

    root = Path(__file__).resolve().parents[2]
    weights_path = Path(args.weights)
    if not weights_path.is_absolute():
        weights_path = root / weights_path

    if args.train:
        train_demo(root, seed=args.seed, device=_select_device(args.device))
        return
    if args.export_web:
        if not weights_path.exists():
            train_demo(root, seed=args.seed, device=_select_device(args.device))
        export_web(root, weights_rel=Path(args.weights))
        return
    if not weights_path.exists():
        print(f"[demo] {weights_path} not found — training it first (~1 min)", flush=True)
        train_demo(root, seed=args.seed, device=_select_device(args.device))
    serve(root, weights_path, args.host, args.port, args.device,
          load_pacs_data=not args.no_pacs)


if __name__ == "__main__":
    main()
