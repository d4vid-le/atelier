# ATELIER

**An art-history-first continual learner.**  
*The record is the memory. The schema is the learner. Seeing is rendering and correcting — and nothing is ever erased.*

<p align="center">
  <img src="docs/assets/fig_triptych.png" alt="One sneaker in six conventions: the plate, as learned, after five rooms (forgotten), after one night of Salon (restored)" width="620">
</p>

**The 3D architecture page:** [`docs/index.html`](docs/index.html) — open it locally, or see the live GitHub Pages site: <https://d4vid-le.github.io/atelier/>

<p align="center">
  <a href="docs/index.html"><img src="docs/assets/hero.png" alt="The ATELIER 3D studio: the Eye, the Hand, the Renderer, the Connoisseur, the Archive and the Period Eye around a glowing floor" width="900"></a>
  <br><sub><em>The 3D studio — click a node, run the loop, let the hand forget, give it one night of Salon.</em></sub>
</p>

---

## The thesis, in four beats

1. **The Dartmouth cut (1956).** *"Every aspect of learning or any other feature of intelligence can in principle be so precisely described that a machine can be made to simulate it."* The mistake is grammatical: it treats learning as an *aspect* that can be described alone. A whole subfield called "continual learning" inherited that cut and became *learning + a memory problem* — two things to be glued together.
2. **Memory and learning are one event.** Plastic change and persisted trace are the same thing seen at different moments. In the brain the thing that learns is the thing that remembers; "memory" is just learning that stuck.
3. **Seeing is the loop where you can watch them being one.** A prior (memory) predicts the plate; the mismatch (error) corrects the prior (learning); the fixation is perception. Feedforward CNNs sawed the loop off — a one-way, one-pass classifier — and so made forgetting an architectural property. A camera can't forget; we built vision like a camera.
4. **Art history already studies this loop.** Gombrich: *making and matching* — schema and correction, the same stroke. Wölfflin → Baxandall's "period eye" → Crary: seeing is trained and historical. Warburg's *Mnemosyne Atlas*: images are external memory that persists, recurs, is re-read. The archive remembers; the viewer learns. **The unit of intelligence is the tradition, not the model.**

**The inversion.** Gradient descent on dense shared weights *is* a destructive write. Art history's arrangement is the opposite: make the record external, public, permanent; make learning a repeated return to it. The weights don't have to hold the memory if the record can't be erased and the eye keeps coming back.

**The end in mind — "the Long Studio".** One continuous life with no resets: a camera, a learner, an archive that grows forever. It forgets closed-book and recovers open-book. Forgetting becomes a maintenance cost, not a loss. The triptych above is the thesis in one picture: *the plate · as learned · after five rooms · after one night of Salon*.

---

## What v0 is (and is not)

This repository is a **working prototype** of that thesis, small enough to run in ~17 seconds on a laptop.

- **What it is:** an autoencoder (frozen Eye + plastic Hand/Renderer) that lives through five visual "rooms" of Fashion-MNIST (the same 5,000 garments re-hung in five conventions), with an append-only hash-chained Archive holding every plate it ever saw and a nightly Salon that re-studies archived plates. Two comparison arms (naive sequential learning, random revisit) and a recovery experiment are run end-to-end.
- **What it is not (yet):** the schema is the Renderer's full 345k weights, not yet a separate fast-weight associative memory; conventions are deterministic transforms, not real art-historical styles; the archive is not consulted open-book at test time; there is no active gaze during the stream. See [Roadmap](#roadmap).

---

## Architecture — the five parts

```mermaid
flowchart LR
  X([a plate]) --> E["The Eye<br/>frozen encoder"]
  E --> H["The Hand<br/>plastic schema"]
  H --> R["The Renderer<br/>draws the guess"]
  R --> C{"The Connoisseur<br/>pixel error"}
  C -- correction --> H
  C -- append plate --> A[("The Archive<br/>append-only · SHA-256 chain")]
  A --> P["The Period Eye<br/>picks plates that fell furthest"]
  P --> S["The Salon<br/>re-study session"]
  S -- corrects --> H
```

| Part | In code | What it is |
|---|---|---|
| **The Eye** | `src/atelier/models.py` · `Eye` (371,456 params) | Conv encoder trained once in the Academy, then **frozen**. The visual vocabulary. |
| **The Hand / Schema** | `models.py` · `Renderer` (345,345 params) | The only plastic part (in v0, Hand and Renderer coincide). It is allowed to drift. |
| **The Renderer** | `models.py` · `Renderer.forward` | Draws a plate from the frozen Eye's latent. Making is mandatory: the loss is pixel error, never classification. |
| **The Connoisseur** | `engine.py` · `per_plate_errors` | The error signal: squared difference between plate and rendering. The correction signal. |
| **The Archive (Mnemosyne)** | `archive.py` · `Archive` | Append-only `plates.bin` (raw 28×28 uint8) + `ledger.jsonl`. Every record's SHA-256 includes the previous hash. Never edited, never deleted. `verify()` recomputes the whole chain. |
| **The Period Eye** | `salon.py` · `select_period_eye` | Measures each archived plate's *fall*: error now minus error on the day it was learned. Pulls the worst-fallen plates of every room. |
| **The Salon** | `engine.py` · `train_schema` | One correction pass over plates pulled from the archive. The same engine step as the stream — no separate training phase. |

The engine is one loop (`src/atelier/engine.py`):

```
observe x  →  z = Eye(x)  →  x̂ = Hand(z)  →  e = ‖x − x̂‖²
           →  Archive.append(x)             (non-destructive write)
           →  Hand.correct(e)               (bounded, plastic write)
```

---

## How it's taught — the exhibition

Fashion-MNIST, hung as **six visual conventions** of the same recurring 5,000 garments. Held-out set: 500 plates per convention (50 per class).

| # | Period | Convention |
|---|---|---|
| 0 | **The Academy** | upright, clean — studied once (30,000 plates, 5 epochs) by Eye + base Renderer |
| 1 | **Mannerism** | tilted +28° |
| 2 | **Counter-Mannerism** | tilted −28° |
| 3 | **The Close-Up** | centre 16×16 crop, enlarged 1.75× |
| 4 | **The Mosaic** | coarsened to 4×4 tiles |
| 5 | **The Negative** | tones inverted |

1. **Academy** — a single static moment: learn the Eye and the base Renderer on upright plates. The Eye is frozen forever after.
2. **The five rooms** — each room arrives as a stream; plates are appended to the Archive before they are studied; the Hand is corrected on the room for 8 epochs.
3. **Salon after each room** — the Period Eye looks at every archived plate, ranks by how far it has fallen (error now − error when learned), pulls the top 400 per room, and the Hand re-studies them for one pass.
4. **The recovery night** — starting from the *fully forgotten* naive state, hold six Salon passes (random revisit as the control arm) and watch closed-book error return.

Run it:

```bash
cd atelier
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e .
python -m atelier.run          # single run, ~17 s on Apple M5 Pro (MPS); downloads Fashion-MNIST (~30 MB) once
python -m atelier.validate     # step-1 validation: 5 seeds x 8 arms, ~3 min on MPS
python -m unittest discover -s tests -v
```

Outputs land in `results/` (`report.json`, figures, samples), `results/validation/` (`report.json`, `summary.csv`, `fig_validation.png`) and `runs/` (archive, checkpoints). Runtime data is git-ignored.

---

## The evidence — the first run

*The single-run numbers below are what motivated the design. Effect sizes to trust are the five-seed means in [Step-1 validation](#step-1-validation--five-seeds-fair-baselines) further down.*

<p align="center"><img src="docs/assets/fig_scorecard.png" alt="Report card bar chart" width="760"></p>

**Mean closed-book rendering MSE on the five older rooms (0–4)** — lower is better; *closed-book* means the Hand alone, no lookup:

| State | MSE | vs. floor |
|---|---:|---:|
| When learned (floor) | **0.0050** | 1× |
| Naive, after five rooms | **0.0297** | **5.9× worse** |
| Atelier, stream + Salons | **0.0115** | 2.3× |
| Recovery, first Salon pass | 0.0133 | 2.6× |
| Recovery, after six passes | **0.0079** | 1.6× |

- **Forgetting is real and large.** A single shared hand, trained room by room with no archive, ends up **5.9× worse** on the rooms it used to draw: room 0's error goes from 0.0091 (as learned) to 0.0417; room 1 from 0.0054 to 0.0336.
- **Archive + Salon during the stream cuts forgetting roughly in half relative to naive** (0.0115 vs 0.0297; 74% of the forgetting gap avoided).
- **One night of Salon recovers 88% of the gap** from the fully-forgotten state (0.0297 → 0.0079), with no access to the original training set — only to the archived plates.
- **The record cannot be altered.** The Archive holds **30,000 plates** (23.5 MB raw) in a SHA-256 hash chain; `verify()` returns `ok: true`; a one-byte tamper self-test is detected immediately (`record 1: hash mismatch`).

<p align="center">
  <img src="docs/assets/fig_forgetting.png" alt="Closed-book error through the five rooms: naive vs atelier" width="920">
</p>

<p align="center">
  <img src="docs/assets/fig_recovery.png" alt="One night of Salon: recovery curves" width="920">
</p>

### Per-room detail (closed-book MSE)

| Room | When learned | Naive after 5 rooms | Atelier (stream + Salons) | After recovery night |
|---|---:|---:|---:|---:|
| 0 The Academy | 0.0091 | 0.0417 | 0.0169 | 0.0123 |
| 1 Mannerism | 0.0054 | 0.0336 | 0.0124 | 0.0085 |
| 2 Counter-Mannerism | 0.0053 | 0.0361 | 0.0128 | 0.0084 |
| 3 The Close-Up | 0.0051 | 0.0251 | 0.0110 | 0.0084 |
| 4 The Mosaic | 0.0001 | 0.0121 | 0.0046 | 0.0021 |
| 5 The Negative | 0.0114 | 0.0114 | 0.0151 | 0.0164 |

*(The newest room, The Negative, is the one the naive hand remembers best and the Salon cares about least — its plates have not "fallen".)*

### An honest negative result: surprise is not enough

The Period Eye's surprise-ranked selection **did not beat uniform random revisit** in the recovery night: after pass 1, Period Eye 0.0133 vs. random 0.0105; after six passes, 0.0079 vs. 0.0073. Chasing the plates that fell furthest over-samples outliers; random revisit covers each room's distribution more evenly. A scratch sweep (softmax-weighted surprise, 50/50 mixes) closed the gap but never beat stratified random. **At this scale the Salon's power comes from the archive + revisit loop, not from clever selection.** Diversity-aware attention is the obvious next thing to build — and a useful reminder that in art history, too, the canon is not just the worst-drawn pictures. The five-seed validation below replicates this: random beats Period Eye on 5/5 seeds in recovery.

---

## Step-1 validation — five seeds, fair baselines

`python -m atelier.validate` reruns the exhibition over **5 seeds (0–4)** and adds the baselines that the single run lacked: a joint-training oracle, exact EWC, a compute-matched reservoir replay buffer, and a full-archive random re-study control. Everything below is closed-book rendering MSE on the five older rooms (0–4), **mean ± std across seeds** (n = 5).

<p align="center"><img src="results/validation/fig_validation.png" alt="Step-1 validation: stream arms with error bars, recovery curves with std bands" width="920"></p>

| Arm | Old rooms 0–4 MSE | All rooms 0–5 MSE | Extra memory | Plate-passes | What it is |
|---|---:|---:|---:|---:|---|
| When learned (floor) | **0.0052 ± 0.0002** | 0.0063 ± 0.0002 | — | — | reference, not a method |
| Joint oracle (upper bound) | **0.0055 ± 0.0002** | 0.0067 ± 0.0002 | — | 240,000 | one Hand trained on all six conventions at once |
| Atelier: archive + Salon | 0.0115 ± 0.0004 | 0.0121 ± 0.0004 | 23.5 MB | 208,000 | the v0 prototype |
| Full archive + random re-study | 0.0092 ± 0.0004 | 0.0101 ± 0.0003 | 23.5 MB | 208,000 | same archive & budget, uniform random plates |
| Reservoir replay (2k plates) | **0.0066 ± 0.0002** | 0.0076 ± 0.0002 | 1.6 MB | 199,680 | 2,000-plate buffer; half of every batch is replay (compute-matched) |
| EWC (λ = 10⁷) | 0.0106 ± 0.0004 | 0.0123 ± 0.0005 | 16.6 MB | 230,000 | exact EWC: per-task Fisher + anchor (6 snapshots) |
| Naive sequential | 0.0283 ± 0.0007 | 0.0256 ± 0.0006 | — | 200,000 | one shared Hand, no memory — the control |
| Recovery: Period Eye (6 passes) | 0.0083 ± 0.0004 | 0.0096 ± 0.0004 | 23.5 MB | 10,800 | from the naive final state, 1,800 plates/pass |
| Recovery: random revisit (6 passes) | 0.0074 ± 0.0002 | 0.0085 ± 0.0002 | 23.5 MB | 10,800 | same 6 passes, uniform random plates |

*EWC's λ was chosen from a pilot sweep on seed 0 over {30 … 3×10⁷}; it is given its best round (λ = 10⁷). Full per-seed records, paired tests, 95% CIs and recovery curves are in [`results/validation/report.json`](results/validation/report.json) and [`summary.csv`](results/validation/summary.csv). Total runtime: 173 s on Apple M5 Pro.*

### What the validation says

**Confirmed (5/5 seeds):**
- **Naive forgetting is large and reproducible:** 0.0283 vs 0.0052 floor — **5.48 ± 0.23× worse** on old rooms.
- **The archive works as an external memory.** From the fully forgotten state, 6 Salon passes close **86.7% ± 1.5%** of the gap with Period Eye (66.0% ± 2.6% in the first pass) and **90.2% ± 0.5%** with random revisit — using only archived plates, no training set, no labels.
- **Archive + Salon beats naive:** 0.0115 vs 0.0283, **5/5 seeds**, paired p < 0.0001; **72.6% ± 2.4%** of the forgetting gap avoided.
- **The single-run ordering is stable:** every arm lands within a few standard deviations of its first-run value.

**Refuted for v0 — the pre-registered falsifiers fired:**
- **A compute-matched reservoir replay dominates the Atelier on closed-book error.** 2,000 plates (**1.6 MB — 15× less memory than the archive**) mixed into every batch reaches **0.0066 ± 0.0002** (93.8% ± 0.4% of the gap avoided; 5/5 seeds, paired p < 0.0001) — within 0.0011 of the joint oracle. The archive's zero-loss guarantee is real; its closed-book retention *advantage* is not.
- **Surprise selection loses to random — twice.** With the same archive and budget, uniform random re-study beats Period-Eye Salon both in-stream (0.0092 vs 0.0115, Period Eye better in **0/5** seeds, p < 0.0001) and in recovery (0.0074 vs 0.0083, **0/5** seeds, p = 0.0015).
- **EWC is not the pushover.** With a generous λ = 10⁷ it edges the Atelier on old rooms (0.0106 vs 0.0115, 5/5 seeds, p = 0.024), paying for it in plasticity on the newest room (0.0207 vs 0.0153); its all-room mean (0.0123) is slightly worse than Atelier's (0.0121).

**Verdict.** Step 1 passed as a diagnostic and failed as a superiority claim. The thesis is not disproven — the archive still does what no regularizer or reservoir does: *nothing is ever lost, and any drift state can be recovered from the record* — but the v0 mechanism (a post-room Salon from the archive with surprise selection) is dominated by standard replay on the metric we care about. That is exactly the falsifier this validation was designed to catch. v1 has to earn the claim back: interleaved replay from the archive, diversity-aware selection, and a split Hand (fast-weight memory + adapters) measured against the same oracle and reservoir baselines.

---

## Repository map

```
atelier/
├── README.md                  ← you are here
├── docs/
│   ├── index.html             ← the 3D architecture page (three.js, vendored)
│   ├── assets/                ← figures + sample plates used by the page
│   └── vendor/                ← three.module.min.js r170 + OrbitControls
├── src/atelier/
│   ├── config.py              ← periods, budgets, hyper-parameters
│   ├── data.py                ← Fashion-MNIST + the six conventions
│   ├── models.py              ← Eye, Renderer (Hand), Academy, param count
│   ├── archive.py             ← append-only hash-chained archive
│   ├── engine.py              ← the loop: errors, training, academy
│   ├── salon.py               ← Period Eye selection + random control
│   ├── figures.py             ← catalogue figures (Agg/matplotlib)
│   ├── run.py                 ← end-to-end CLI (single run)
│   └── validate.py            ← step-1 validation CLI (5 seeds × 8 arms)
├── tests/test_atelier.py      ← unittest suite (archive tamper, periods, fisher, ...)
├── results/
│   ├── report.json, fig_*.png, samples/   ← the single run
│   └── validation/            ← report.json, summary.csv, fig_validation.png
├── pyproject.toml
├── LICENSE                    ← MIT
└── .gitignore                 ← .venv, data, runs (runtime artifacts)
```

## Roadmap

- **Earn back the retention claim (v1).** Validation showed compute-matched reservoir replay (1.6 MB) beating the v0 Salon (23.5 MB archive). Next: interleave replay from the archive *during* every step (matching how reservoir replay wins), replace surprise-ranking with diversity-aware coverage, and compare at matched compute and memory against the same oracle and reservoir baselines.
- **Schema ≠ renderer.** Split the Hand into a bounded fast-weight associative memory (one-shot binding) plus low-rank adapters on a frozen renderer, and test whether corrections stop interfering.
- **Real conventions.** Replace synthetic transforms with actual visual cultures: drawings, photographs, styles across historical periods; larger plates than 28×28.
- **Open-book protocol.** Consult the archive at test time (retrieval-augmented rendering) and report open-book vs closed-book side by side as originally specified.
- **Diversity-aware Period Eye.** Cluster/cover in latent space, then prioritize — test whether attention beats random revisit once it stops chasing outliers.
- **Active gaze.** Let the Period Eye choose what to look at *during* the stream, not only what to re-study.
- **The Long Studio.** One uninterrupted run over a real camera stream — weeks, not epochs — with the hash chain growing and the schema drifting.

## License

MIT © 2026 David Le. Three.js is MIT-licensed (vendored in `docs/vendor/`).
