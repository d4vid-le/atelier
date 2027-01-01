# ATELIER

**An art-history-first continual learner.**  
*The record is the memory. The schema is the learner. Seeing is rendering and correcting — and nothing is ever erased.*

<p align="center">
  <img src="docs/assets/fig_triptych.png" alt="One sneaker in six conventions: the plate, as learned, after five rooms (forgotten), after one night of Salon (restored)" width="620">
</p>

**The 3D architecture page:** [`docs/index.html`](docs/index.html) — open it locally, or see the live GitHub Pages site: <https://d4vid-le.github.io/atelier/>

**The live browser demo:** <https://d4vid-le.github.io/atelier/demo.html> — the 64×64 studio runs **100% client-side in pure JavaScript** (3.99 MB float16 weights, no server). Paint a fragment or load a held-out PACS plate, hide a hole or the lower half, and compare the blind Hand, CompletionHand64 and the Archive open-book trim (precomputed on 24 held-out samples; the local page adds the live Archive open book for any fragment).

<p align="center">
  <a href="docs/index.html"><img src="docs/assets/hero.png" alt="The Atelier Core v0.2 closed-loop 3D model: the Eye, Hand + zero-default Completion MLP, CompletionBank, Trigger, System 2, Connoisseur, frozen Canvas and Record around a glowing floor" width="900"></a>
  <br><sub><em>The 3D model now shows <b>Atelier Core v0.2, the closed loop</b> — click any node for code, parameters and Experiment 2 numbers. The strip at the bottom replays the <b>real seed-0 stream trace</b> (655 plates, 48 S2 calls, 3 compiles); the experts light up at stream steps 142 / 275 / 538, and System 2 deliberates and compiles back on a real offcentre56 plate (the easel shows cue → zero default → S2 commit → compiled reflex).</em></sub>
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

**Names and details in the current studio (Steps 6–15, frozen-canvas studio).** The table above is the v0 28×28 Fashion-MNIST prototype. The PACS experiments — and the node cards on the 3D page — use: **`EyeCanvas`** (170,212 params; 64×64 RGB → 4×8×8 latent; frozen after the Academy), **`HandAdapter`** (74,436 params; 1×1–3×3–3×3–1×1 residual adapter, hidden 64; the only plastic weights), the frozen **TAESD canvas** (`madebyollin/taesd`, 2,445,063 params: encoder 1,222,532 = teacher, decoder 1,222,531 = renderer), the latent-MSE **Connoisseur**, the raw-plate SHA-256 **`Archive(plate_bytes=12288)`** (7,993 PACS train plates = 98.2 MB), the **Period Eye** fall scheduler, and the **Salon as replay** (mixup prototypes, reservoirs, or archive). A **`CompletionHand64`** MLP (256→512→512→256, 525,568 params) handles partial-cue completion on held-out plates.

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
python -m atelier.validate     # step 1: 5 seeds × 8 arms vs oracle, EWC, reservoir replay (~3 min)
python -m atelier.curator      # step 2a: curated interleaved replay pools (~7 min)
python -m atelier.protocol     # step 2b: open-book vs closed-book + partial cues (~1 min)
python -m atelier.horizon      # step 2c: 14-room Long Exhibition + recovery by horizon (~2 min)
python -m atelier.assoc        # step 3: the Associative Hand on partial cues (~2 min)
python -m atelier.readout      # step 4: retrieval-aware readout + held-out completion (~2 min)
python -m atelier.real         # step 5: the Real Studio — PACS at 64x64 RGB (~5 min, downloads PACS ~191 MB once)
python -m atelier.canvas       # step 6: the Frozen Canvas — TAESD + Eye + Hand (~5 min; TAESD weights auto-download once)
python -m atelier.cost         # step 7: the Cost of Memory — retention per byte + prototype recovery (~4 min)
python -m atelier.big          # step 8: the Big Canvas — frozen-canvas studio at 128x128 RGB (~5.5 min, 3 seeds)
python -m atelier.lean         # step 9: mixup prototypes under 1 MB + matched open-book retrieval (~6 min)
python -m atelier.longstudio   # step 10: the Long Studio — one continuous stream, no task boundaries (~80 s, 3 seeds)
python -m atelier.gaze         # step 11: attention after coverage — prototype selectors at 0.14 MB (~3 min)
python -m atelier.compressed   # step 12: the Compressed Open Book — 0.14–0.59 MB prototype memory at test time (~6 min, 5 seeds)
python -m atelier.longlife     # step 13: the Long Life — 1,000 continuous steps, bounded hot memory, lossless cold Archive (~2 min, 3 seeds)
python -m atelier.fullplate    # step 14: the Full Plate — frozen TAESD studio at 256×256 RGB (~23 min, 3 seeds)
python -m atelier.demo --train # step 15: train + export the local demo weights (~50 s)
python -m atelier.demo --export-web  # step 15: export float16 weights + samples for the static browser demo (~11 s)
python -m atelier.demo         # step 15: serve "Draw from a Fragment" at http://127.0.0.1:8000
python -m atelier.learnedbook  # step 16: the Learned Open Book — distil the Archive residual into a 656k-param corrector (~2 min, 5 seeds)
python -m unittest discover -s tests -v   # 53 tests
```

Outputs land in `results/` (`report.json`, figures, samples), `results/{validation,curator,protocol,horizon,assoc,readout,real,canvas,cost,big,lean,longstudio,gaze,compressed,longlife,fullplate,demo,learnedbook}/` (each with `report.json`, `summary.csv`, and figures except the demo) and `runs/` (archive, checkpoints). The demo weights ship in `demo/demo_state.npz` (1.43 MB). Runtime data (`data/`, `runs/`, `.venv/`, Hugging Face cache) is git-ignored / external.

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

## Step 2 — three follow-up experiments

### Step 2a · The Curator — who gets replayed?

*Command:* `python -m atelier.curator` (5 seeds, ~7 min) → [`results/curator/`](results/curator/)

Step 1's falsifier said: the reservoir wins because it replays **during** every step. So here **every** replay arm interleaves replay (half of every batch = 64 current + 64 replay plates; compute-matched with naive). The only thing that changes is *who gets replayed*: uniform random samples of 300 / 600 / 2,000 seen plates; a Curator that selects per-room **k-center coverage** (extremes, the avant-garde) or per-room **k-means prototypes** (typical works, the academy); or **the whole archive**.

<p align="center"><img src="results/curator/fig_curator.png" alt="Step 2a: curated replay pools vs random pools" width="920"></p>

| Arm (all interleaved, compute-matched) | Old rooms 0–4 MSE | All rooms 0–5 MSE | Plate memory |
|---|---:|---:|---:|
| When learned (floor) | **0.0052 ± 0.0002** | 0.0063 ± 0.0002 | — |
| Naive sequential (no replay) | 0.0283 ± 0.0007 | 0.0256 ± 0.0006 | — |
| Reservoir · 300 | 0.0091 ± 0.0002 | 0.0097 ± 0.0002 | 0.24 MB |
| Reservoir · 600 | 0.0077 ± 0.0002 | 0.0085 ± 0.0002 | 0.47 MB |
| Reservoir · 2,000 | 0.0066 ± 0.0002 | 0.0076 ± 0.0002 | 1.57 MB |
| Curator k-center · 300 | 0.0109 ± 0.0002 | 0.0113 ± 0.0002 | 0.24 MB |
| Curator k-center · 600 | 0.0097 ± 0.0003 | 0.0103 ± 0.0003 | 0.47 MB |
| Curator k-center · 1,200 | 0.0083 ± 0.0002 | 0.0090 ± 0.0002 | 0.94 MB |
| Curator k-means · 300 | 0.0087 ± 0.0002 | 0.0094 ± 0.0002 | 0.24 MB |
| Curator k-means · 600 | 0.0076 ± 0.0002 | 0.0084 ± 0.0002 | 0.47 MB |
| **Archive · all seen (≤ 30,000)** | **0.0062 ± 0.0002** | 0.0072 ± 0.0002 | 23.52 MB |

*(Joint oracle for reference, from Step 1: 0.0055 ± 0.0002 on old rooms.)*

- **Interleaving earns the retention claim back.** The full archive replayed interleaved reaches **0.0062 ± 0.0002** — 95.4% of the forgetting gap avoided, **within 0.0007 of the joint oracle**, beating the 2,000-plate reservoir in **5/5 seeds** (p = 0.0001). Every replay arm beats naive 5/5 seeds.
- **Pool size is the lever; curation is not.** k-means prototypes edge random only at 300 (0.0087 vs 0.0091, 5/5 seeds, p = 0.0055) and tie at 600 (4/5 seeds, p = 0.107); neither comes near the 2,000-plate reservoir. **k-center coverage of the extremes is worse than random** at equal size (600: 0.0097 vs 0.0077, 0/5 seeds, p < 0.0001) — the same lesson as surprise selection: extremes are not coverage. *In art-history terms: the academy picks typical works, the avant-garde picks the extremes, and typical works replay better.*
- **What the 23.5 MB archive buys over a 1.6 MB reservoir is 0.0004 MSE** (5/5 seeds, p = 0.0001). The archive's case remains zero-loss + recoverability, not retention-per-byte.

### Step 2b · Protocol check — open-book vs closed-book, and partial cues

*Command:* `python -m atelier.protocol` (5 seeds, ~1 min) → [`results/protocol/`](results/protocol/)

600 archived probes (100 per room) — plates the learner has actually seen. **Closed-book** = the Hand alone. **Open-book** = retrieve the nearest archived plate by frozen-Eye latent. Cues: the probe with a centre hole (8×8 or 16×16) or its lower half missing.

<p align="center"><img src="results/protocol/fig_protocol.png" alt="Step 2b: open-book vs closed-book on archived probes and cues" width="920"></p>

| Protocol (old rooms 0–4) | MSE | Top-1 recall |
|---|---:|---:|
| Closed-book · naive (Hand alone after 5 rooms) | 0.0292 ± 0.0006 | — |
| Closed-book · after Salon | **0.0073 ± 0.0002** | — |
| **Open-book · exact plate** | **0.0000 ± 0.0000** | **100.0%** |
| Open-book · cue with centre hole 8×8 (8% missing) | 0.0232 ± 0.0035 | 37.3% ± 4.3 |
| Open-book · cue with centre hole 16×16 (33% missing) | 0.1183 ± 0.0054 | 3.5% ± 0.4 |
| Open-book · cue = lower half missing (50% missing) | 0.1717 ± 0.0091 | 0.2% ± 0.1 |
| Closed-book completion from half-plate cue (naive → after Salon) | 0.1465 → 0.1292 | — |

- **Open-book memory is exact.** Retrieve an archived plate from its own latent among 30,000: **top-1 100%, MSE 0.0000**. Closed-book on the same probes: 0.0292 naive → 0.0073 after Salon. The open-book / closed-book distinction is real and measurable.
- **Partial cues fail in v0.** The frozen Eye is a reconstruction encoder, not an associative memory: hiding 8% of the plate drops top-1 self-recall to 37%; hiding half gives 0.2%. The Hand cannot inpaint a half-plate cue either (0.13–0.15). **Cue-based recall is v0's clearest failure** — it needs a real associative readout (fast-weight Hand), not more selection tricks.

### Step 2c · Horizon scaling — the Long Exhibition (14 rooms, no resets)

*Command:* `python -m atelier.horizon` (3 seeds, ~2 min) → [`results/horizon/`](results/horizon/)

Fifteen conventions of the same garments: Academy, tilts ±18° / ±36°, zooms 1.25× / 1.5× / 1.75× and 0.72×, mosaics 7×7 and 4×4, negative, gamma wash, faded print, shift — **14 rooms in sequence, no resets**. Closed-book error is averaged over *all previous rooms* after each new room.

<p align="center"><img src="results/horizon/fig_horizon.png" alt="Step 2c: horizon scaling over 14 rooms and recovery by horizon" width="920"></p>

| Rooms learned | Naive, old-room MSE | Reservoir 2,000, old-room MSE | Joint oracle, old-room MSE |
|---:|---:|---:|---:|
| 1 | 0.0149 ± 0.0007 | 0.0097 ± 0.0002 | 0.0088 ± 0.0003 |
| 4 | 0.0128 ± 0.0004 | 0.0072 ± 0.0002 | 0.0066 ± 0.0002 |
| 8 | 0.0153 ± 0.0008 | 0.0066 ± 0.0003 | 0.0061 ± 0.0003 |
| 14 | 0.0161 ± 0.0008 | **0.0069 ± 0.0003** | 0.0059 ± 0.0003 |

- **Interleaved reservoir replay holds flat for 14 rooms** (0.0097 → 0.0069), tracking the joint oracle (0.0059) while naive stays noisy and worse (peaks 0.0284; 0.0161 at room 14).
- **Recovery keeps working as the horizon grows.** Starting from the forgotten state after **4 / 8 / 14** rooms, six Salon passes close **72.6% ± 0.8% / 85.2% ± 0.6% / 80.0% ± 0.4%** of the gap; the first pass alone closes 56% / 75% / 69% (fixed budget: 300 archived plates per room per pass). No collapse with horizon in this range.

### Step-2 verdict

| Question | Answer |
|---|---|
| Does interleaved archive replay match the oracle? | **Yes** — 0.0062, 95.4% of the gap avoided, 0.0007 above oracle, 5/5 seeds. |
| Does curation beat random? | **No** — k-means ≈ random (tiny edge at 300), k-center worse than random, surprise lost in Step 1. |
| Is open-book memory exact? | **Yes** — 100% top-1, MSE 0.0000 on archived plates. |
| Does cue-based recall work? | **No** — 37% top-1 with 8% missing, 0.2% with half missing. This is the v1 target. |
| Does it survive 14 rooms? | **Yes** — replay stays flat; recovery closes ~80% of the gap at H=14. |

---

## Step 3 — the Associative Hand (v1)

*Command:* `python -m atelier.assoc` (5 seeds, ~2 min) → [`results/assoc/`](results/assoc/)

Step 2b's clearest failure was partial cues. v1 gives the Hand a memory: a fast-weight association from corrupted-cue latents to full-plate latents, written from the archive without labels — compared against the v0 “use the cue latent as-is” baseline. The Renderer is the Step 2a winner (archive-interleaved replay; closed-book old rooms **0.0062 ± 0.0002**, intact probe MSE 0.0071 ± 0.0002). Probes and cues are the Step 2b ones: 600 archived plates, centre holes 8×8 / 16×16, lower half missing.

<p align="center"><img src="results/assoc/fig_assoc.png" alt="Step 3: top-1 cue recall and cue-completion MSE by memory type" width="920"></p>

**Top-1 self-recall from the cue** (600 probes, 30,000 candidates; mean ± std over 5 seeds)

| Memory | hole 8×8 (8% missing) | hole 16×16 (33% missing) | lower half (50% missing) |
|---|---:|---:|---:|
| v0 · cue latent as-is | 37.3% ± 4.3 | 3.5% ± 0.4 | 0.2% ± 0.1 |
| Linear W · one-shot fast weights (97×96 = 9,312 weights) | 49.6% ± 1.5 | 13.5% ± 1.1 | 2.5% ± 0.3 |
| Kernel W · one-shot fast weights (609×96 = 58,464 weights) | 71.4% ± 2.0 | 25.2% ± 2.3 | 6.2% ± 1.0 |
| **Completion MLP · learned Hand (≈222k params)** | **97.2% ± 0.3** | **58.9% ± 1.5** | **23.0% ± 2.7** |

**Cue-completion MSE** — `Renderer(output)` vs the full plate (lower is better; intact plate = 0.0071 ± 0.0002)

| Memory | hole 8×8 | hole 16×16 | lower half |
|---|---:|---:|---:|
| v0 · cue latent as-is | 0.0367 ± 0.0011 | 0.1222 ± 0.0016 | 0.1602 ± 0.0021 |
| Linear W · one-shot | 0.0163 ± 0.0003 | 0.0261 ± 0.0004 | 0.0430 ± 0.0006 |
| Kernel W · one-shot | 0.0134 ± 0.0002 | 0.0204 ± 0.0002 | 0.0309 ± 0.0005 |
| **Completion MLP · learned Hand** | **0.0084 ± 0.0002** | **0.0140 ± 0.0002** | **0.0224 ± 0.0006** |

- **The learned completion Hand breaks the wall.** Top-1 self-recall goes 37.3% → **97.2%** (hole 8×8), 3.5% → **58.9%** (hole 16×16), 0.2% → **23.0%** (half missing). Cue-completion MSE drops **4.4× / 8.7× / 7.2×**; for an 8×8 hole the drawing is nearly as good as an intact plate (0.0084 vs 0.0071).
- **Even one-shot fast weights help, with no gradient descent.** A single closed-form write (ridge on 90,000 archive cue pairs = 30,000 plates × 3 random corruptions) gives Linear W and Kernel W (random tanh features). Linear W cuts the half-cue completion MSE from 0.160 to 0.043; Kernel W reaches 71.4% top-1 on hole 8×8. Learning the association (residual MLP trained on fresh archive corruptions, 3,000 steps × batch 512) gets the rest.
- **Retention is untouched.** The Renderer is the same archive-interleaved Hand (0.0062 ± 0.0002 closed-book on old rooms); the memory only acts on cues.
- **Still open:** exact recall from a missing half is 23.0% — the memory completes the drawing well (MSE 0.0224) but cannot always name the exact plate among 30,000. Next: retrieval-aware or iterative (Hopfield-style) readout, larger latents, and open-book test-time retrieval for held-out plates.

---

## Step 4 — retrieval-aware readout & held-out completion (v1.1)

*Command:* `python -m atelier.readout` (5 seeds, ~2 min) → [`results/readout/`](results/readout/)

Step 3's wall was 23% exact recall from a missing half. Step 4 asks whether that is a limit of the memory or of the **readout** — and whether the completion Hand generalises to plates that are **not** in the archive. Same 600 archived probes and same cues; v1 Renderer 0.0062 ± 0.0002.

<p align="center"><img src="results/readout/fig_readout.png" alt="Step 4: readout rerank on archived probes and held-out completion MSE" width="920"></p>

**A · Archived probes — exact recall (top-1, 600 probes, 30,000 candidates)**

| Readout | hole 8×8 | hole 16×16 | lower half |
|---|---:|---:|---:|
| v1 · MLP completion → latent NN | 97.2% ± 0.3 | 58.9% ± 1.5 | 23.0% ± 2.7 |
| MLP top-32 → **Renderer** rerank (visible pixels) | 99.4% ± 0.1 | 89.5% ± 0.9 | 62.9% ± 2.0 |
| MLP top-32 → **archived-pixel** rerank | 99.5% ± 0.1 | 90.6% ± 0.7 | 64.1% ± 1.9 |
| **Masked pixel NN over the archive** (no learned memory) | **100.0%** | **100.0%** | **100.0%** |
| Hopfield softmax cleanup (3 steps, fixed temperature) | 97.2% ± 0.3 | 58.9% ± 1.5 | 23.0% ± 2.7 |

**B · Held-out plates (never in the archive) — completion MSE, old rooms 0–4**

| Cue | render cue latent (v0) | **completion MLP (v1)** | intact plate | nearest archived plate (look-up) |
|---|---:|---:|---:|---:|
| hole 8×8 | 0.0361 ± 0.0010 | **0.0077 ± 0.0002** | 0.0062 ± 0.0002 | 0.0150 |
| hole 16×16 | 0.1146 ± 0.0015 | **0.0124 ± 0.0002** | 0.0062 ± 0.0002 | 0.0185 |
| lower half | 0.1239 ± 0.0020 | **0.0205 ± 0.0005** | 0.0062 ± 0.0002 | 0.0254 |

- **The 23% wall was a readout problem, not a memory limit.** Reranking just 32 MLP candidates by visible pixels lifts exact recall to **99.4% / 89.5% / 62.9%** with Renderer verification and 99.5% / 90.6% / 64.1% with archived pixels — matching the MLP's recall@32 (99.5 / 90.6 / 64.1). The Renderer is as good as the raw archive as a verifier.
- **The honest baseline is blunter still:** direct **masked pixel NN** over the archive is 100% for every cue. If the plate is in the record and you can search it, a half-plate cue is enough. The learned memory was never needed for *archived* exact recall; it is needed for plates that are unseen.
- **Hopfield cleanup does not help.** Distance-based softmax cleanup (3 steps, fixed temperature) reproduces the hard nearest neighbour exactly (97.2 / 58.9 / 23.0) — no gain from iteration.
- **Held-out plates: the completion Hand generalises.** On plates never in the archive, MLP completion cuts MSE **4.7× / 9.2× / 6.0×** vs v0 and beats open-book nearest-archive look-up (which cannot return an unseen plate). An 8×8 hole completes to **0.0077** — only 0.0015 above the intact plate's rendering error.

### Step-4 verdict

| Question | Answer |
|---|---|
| Was 23% half-cue recall a memory limit? | **No — a readout limit.** Rerank top-32 → 63–91%; masked pixel NN over the archive → 100%. |
| Does iterative Hopfield cleanup help? | **No** — identical to hard NN (same 97.2 / 58.9 / 23.0). |
| Does the completion Hand work on unseen plates? | **Yes** — 0.0077 / 0.0124 / 0.0205 vs 0.036 / 0.115 / 0.124 for v0, and better than archive look-up. |
| Where does that leave the project? | Archived exact recall is a solved readout exercise (masked lookup = 100%). The open frontier is generalisation at scale: new plates in old styles, real visual cultures, larger plates. |

---

## Step 5 — the Real Studio (v1.2): real visual cultures at 64×64

*Command:* `python -m atelier.real` (5 seeds, ~5 min; downloads PACS, ~191 MB, once) → [`results/real/`](results/real/)

Leaves synthetic Fashion-MNIST conventions behind for **PACS**: real photographs, art paintings, cartoons and sketches (9,991 RGB images → 64×64; 7 classes; 80/20 stratified split). **Academy** = photo (1,337 plates); **rooms** = art_painting → cartoon → sketch. Model: `Studio64` — frozen `Eye64` (1.89M params) + plastic `Renderer64` (1.75M), latent 192.

<p align="center"><img src="results/real/fig_real.png" alt="Step 5: PACS 64x64 retention across real visual cultures and held-out completion" width="920"></p>

**A · Closed-book MSE, old domains (photo, art_painting, cartoon)**

| Arm | Old domains MSE | All 4 domains MSE | What it is |
|---|---:|---:|---|
| When learned (floor) | 0.0231 ± 0.0034 | 0.0200 ± 0.0027 | reference |
| Joint oracle | **0.0217 ± 0.0032** | 0.0191 ± 0.0026 | one Hand, all four cultures at once |
| Archive · all seen (interleaved) | **0.0225 ± 0.0033** | 0.0196 ± 0.0026 | every seen plate, 64+64 mixed batches |
| Reservoir · 2,000 (interleaved) | 0.0231 ± 0.0034 | 0.0201 ± 0.0027 | compute-matched baseline |
| Recovery from naive (6 Salon passes) | 0.0238 ± 0.0033 | 0.0209 ± 0.0027 | random revisit from the forgotten state |
| Naive sequential | 0.0689 ± 0.0188 | 0.0543 ± 0.0142 | the control |

**B · Held-out plates (never in the archive) — completion MSE, old domains**

| Cue (64×64) | render cue latent (v0) | **completion MLP (v1)** | intact plate | nearest archived plate |
|---|---:|---:|---:|---:|
| centre hole 16×16 (6% missing) | 0.0394 ± 0.0029 | **0.0244 ± 0.0033** | 0.0225 ± 0.0033 | 0.0476 |
| centre hole 32×32 (25% missing) | 0.0947 ± 0.0036 | **0.0290 ± 0.0027** | 0.0225 ± 0.0033 | 0.0506 |
| lower half missing (50%) | 0.1915 ± 0.0038 | **0.0389 ± 0.0020** | 0.0225 ± 0.0033 | 0.0614 |

- **It holds on real visual cultures.** Naive sequential learning forgets across photo → art → cartoon → sketch — **2.96× ± 0.54** worse on old domains (0.0689 vs 0.0231 when learned). Archive interleaved replay keeps old domains at **0.0225 ± 0.0033** (102% of the gap avoided, 0.0008 from the joint oracle); reservoir 2,000 matches the floor (0.0231). Recovery from the forgotten state closes **98.5% ± 1.1%** of the gap (82.9% in pass 1).
- **The completion Hand generalises to real unseen images.** From a 64×64 cue of a held-out plate, the completion MLP cuts MSE **1.6× / 3.3× / 4.9×** vs v0 and beats nearest-archive look-up on every cue; for a 16×16 hole it lands at 0.0244 — 0.0019 above intact (0.0225).
- **Caveat — the scale is honest but modest.** This is a 3.6M-param conv AE at 64×64; reconstructions are soft (intact MSE ≈ 0.022, PSNR ≈ 16.5 dB). The v0→v1 improvement is smaller than at 28×28 because intact reconstruction is now the bottleneck; the claims are about relative retention and completion, not photorealistic rendering.

### Step-5 verdict

| Question | Answer |
|---|---|
| Does archive + interleaved replay survive real visual cultures? | **Yes** — 0.0225 vs naive 0.0689, 0.0008 above the joint oracle, 5/5 seeds. |
| Does recovery still work? | **Yes** — 98.5% of the gap closed in 6 passes (82.9% in pass 1). |
| Does the completion Hand generalise to 64×64 real images? | **Yes** — 0.0244 / 0.0290 / 0.0389 vs 0.0394 / 0.0947 / 0.1915 for v0, beating archive look-up. |
| What is the new bottleneck? | **Rendering capacity** — the intact plate's own reconstruction error (0.0225) now dominates; next: a stronger Renderer and larger plates, plus retention-per-byte. |

---

## Step 6 — the Frozen Canvas (v1.3): a pretrained decoder as Renderer

*Command:* `python -m atelier.canvas` (5 seeds, ~5 min after the one-time TAESD download) → [`results/canvas/`](results/canvas/)

Step 5's bottleneck was rendering capacity. v1.3 freezes a pretrained canvas — **TAESD** (`madebyollin/taesd`, 2.45M params; the 1.22M-param decoder renders) — and divides the studio: the **Eye** (170,212 params) is trained in the Academy on photographs and then frozen; the **Hand** (74,436 params, a residual 1×1–3×3–3×3–1×1 adapter) is the only thing that learns in the rooms. Training is **latent distillation**: the frozen TAESD encoder is the teacher and Eye + Hand learn to predict its latent. Same PACS cultures at 64×64 RGB: photo (Academy) → art_painting → cartoon → sketch.

<p align="center"><img src="results/canvas/fig_canvas.png" alt="Step 6: the Frozen Canvas — retention and held-out completion on PACS 64x64" width="920"></p>

**A · Closed-book MSE, old domains (photo, art_painting, cartoon)**

| Arm | Old domains MSE | All 4 domains MSE |
|---|---:|---:|
| When learned (floor) | 0.0125 ± 0.0001 | 0.0113 ± 0.0001 |
| Joint oracle | **0.0122 ± 0.0001** | 0.0111 ± 0.0001 |
| Archive · all seen (interleaved) | **0.0124 ± 0.0001** | 0.0112 ± 0.0000 |
| Reservoir · 2,000 (interleaved) | 0.0125 ± 0.0001 | 0.0113 ± 0.0001 |
| Recovery from naive (6 passes) | 0.0126 ± 0.0001 | 0.0114 ± 0.0001 |
| Naive sequential | 0.0158 ± 0.0008 | 0.0138 ± 0.0006 |

**B · Held-out plates (never in the archive) — completion MSE, old domains**

| 64×64 cue | render cue latent (v0) | **completion MLP (v1)** | intact plate | nearest archived plate |
|---|---:|---:|---:|---:|
| centre hole 16×16 (6% missing) | 0.0319 ± 0.0010 | **0.0152 ± 0.0001** | 0.0124 ± 0.0001 | 0.0476 |
| centre hole 32×32 (25% missing) | 0.0994 ± 0.0018 | **0.0225 ± 0.0003** | 0.0124 ± 0.0001 | 0.0506 |
| lower half missing (50%) | 0.2152 ± 0.0011 | **0.0353 ± 0.0007** | 0.0124 ± 0.0001 | 0.0614 |

- **The canvas is fixed, the Hand is tiny — and forgetting nearly vanishes.** Intact old-domain MSE drops from 0.0225 (Step 5's 3.6M from-scratch conv AE, ~16.5 dB) to **0.0124 (~19.1 dB)**; naive forgetting falls from 2.96× to **1.27× ± 0.06** (old domains 0.0158 vs 0.0125 when learned) because the pretrained canvas and frozen Eye already generalise across cultures and only a 74k-param Hand adapts. Archive interleaved sits at **0.0124** (floor, 0.0002 above oracle); recovery closes **95.2% ± 4.3%** of the gap (80.0% in pass 1).
- **Completion improves where it matters.** Held-out 16×16 hole: 0.0152 vs 0.0244 in Step 5 (intact 0.0124); 32×32: 0.0225 vs 0.0290; half: 0.0353 vs 0.0389 — beating nearest-archive look-up on every cue. Raw v0 rendering actually gets worse for the half cue (0.215) because the frozen canvas was never trained on corrupted latents; the completion Hand is what makes partial cues usable.
- **What this shows:** freezing the Renderer to a pretrained canvas is a double win — quality up and forgetting down — but it changes the problem. With a 74k-param Hand the naive→archive gap is only 0.0033 MSE, so retention is no longer the hard part; representation, cost and generalisation are.

### Step-6 verdict

| Question | Answer |
|---|---|
| Does a frozen pretrained canvas raise rendering quality? | **Yes** — intact old-domain MSE 0.0225 → **0.0124** (~19.1 dB); photo 0.0095 vs TAESD-native 0.0079. |
| Does a 74k-param Hand adapt to real visual cultures? | **Yes** — archive 0.0124, oracle 0.0122; recovery closes 95.2% of the gap. |
| Does forgetting disappear? | **Mostly** — naive forgetting drops 2.96× → **1.27×**; the Hand is small and the canvas generalises. |
| Does the completion Hand still generalise on unseen plates? | **Yes** — 0.0152 / 0.0225 / 0.0353 vs v0 0.0319 / 0.0994 / 0.2152; beats look-up on all cues. |
| What's next? | **Adaptive studio & cost:** archive compression (motif prototypes) and retention-per-byte, growing the Hand vs the canvas, open-book test-time retrieval matched against closed-book, and the Long Studio on a real stream. |

---

## Step 7 — the Cost of Memory (v1.4): retention per byte

*Command:* `python -m atelier.cost` (5 seeds, ~4 min) → [`results/cost/`](results/cost/)

Step 6 made forgetting small and cheap; v1.4 asks how little memory is actually needed. Same frozen TAESD canvas, taught Eye, plastic Hand, PACS 64×64. Memory variants: a latent reservoir of K random seen plates (`(Eye latent, canvas target)` pairs, **2,048 bytes each**); K k-means prototype medoids per culture (same pair format); the raw archive (7,993 uint8 RGB plates, **98.2 MB**); and none.

<p align="center"><img src="results/cost/fig_cost.png" alt="Step 7: retention per byte and prototype recovery on the frozen canvas" width="920"></p>

| Arm | Memory | Old domains MSE | All 4 domains MSE |
|---|---:|---:|---:|
| When learned (floor) | — | 0.0125 ± 0.0001 | 0.0113 ± 0.0001 |
| Joint oracle | — | **0.0122 ± 0.0001** | 0.0111 ± 0.0001 |
| Naive sequential (no memory) | — | 0.0158 ± 0.0008 | 0.0138 ± 0.0006 |
| Reservoir · K = 50 | 0.10 MB | 0.0188 ± 0.0006 | 0.0162 ± 0.0005 |
| Reservoir · K = 150 | 0.31 MB | 0.0166 ± 0.0003 | 0.0145 ± 0.0002 |
| **Reservoir · K = 500** | **1.02 MB** | **0.0133 ± 0.0001** | 0.0120 ± 0.0001 |
| **Reservoir · K = 1,500** | **3.07 MB** | **0.0125 ± 0.0001** | 0.0113 ± 0.0001 |
| Prototypes · K = 32 | 0.07 MB | 0.0148 ± 0.0003 | 0.0132 ± 0.0002 |
| Prototypes · K = 100 | 0.20 MB | 0.0162 ± 0.0003 | 0.0143 ± 0.0002 |
| Prototypes · K = 320 | 0.66 MB | 0.0148 ± 0.0002 | 0.0131 ± 0.0002 |
| **Archive · all seen raw** | **98.22 MB** | **0.0124 ± 0.0001** | 0.0112 ± 0.0001 |
| **Recovery · prototypes 320** (0.66 MB) | 0.66 MB | **0.0127 ± 0.0001** | 0.0115 ± 0.0001 |

- **Too little memory can be worse than none.** Reservoirs of 50–150 pairs (0.10–0.31 MB) end up *worse* than naive (0.0188 / 0.0166 vs 0.0158) — repeatedly replaying a tiny pool distorts the Hand more than it protects. Online retention only kicks in around **1–3 MB** of latent pairs (K = 500 → 0.0133; K = 1,500 → 0.0125 = the floor; 98 MB raw archive → 0.0124).
- **Prototypes ≈ random at equal memory.** k-means medoids (0.07–0.66 MB) never beat the random reservoir trend; at 0.66 MB they give 0.0148 (26% of the gap) vs K = 500's 72% at 1 MB. Same lesson as Step 2a: bytes, not curation.
- **Recovery is far cheaper than online retention.** Starting from the forgotten naive Hand, 6 passes over just **320 prototypes (0.66 MB)** close **91.0% ± 3.9%** of the gap (84.4% in pass 1) — close to Step 6's 95.2% with the full 98 MB raw archive. In a Salon, the memory can be small; only online interleaved replay needs 1–3 MB.
- **What the archive is for.** The 98 MB raw archive buys no closed-book retention over a 3 MB latent reservoir (0.0124 vs 0.0125). Its unique value is the zero-loss record: raw plates, hash-chained, exact open-book recall. Retention lives in the latent reservoir; history lives in the archive.

### Step-7 verdict

| Question | Answer |
|---|---|
| How much memory does online retention need? | **~1–3 MB** of latent pairs (K = 500 → 0.0133; K = 1,500 → 0.0125 ≈ floor; archive 98 MB raw → 0.0124). Below ~0.3 MB, replay hurts. |
| Do prototypes beat random at equal bytes? | **No** — 0.66 MB prototypes → 0.0148; random K = 500 (1 MB) → 0.0133. Bytes, not curation. |
| How cheap can recovery be? | **0.66 MB** (320 prototypes) closes **91.0%** of the gap in 6 passes (vs 95.2% for the 98 MB raw archive). |
| Is the raw archive needed for retention? | **No** — a 3 MB latent reservoir matches it. The archive's job is zero-loss history and exact open-book recall. |

---

## Step 8 — the Big Canvas (v1.5): 128×128 RGB

*Command:* `python -m atelier.big` (3 seeds, ~5.5 min after TAESD/PACS cached) → [`results/big/`](results/big/)

Step 6's frozen canvas was still soft at 64×64 (intact MSE 0.0124). v1.5 runs the same studio at **128×128 RGB**: frozen TAESD canvas (latent 4×16×16 = 1,024 dims), taught Eye (170,212 params, frozen after Academy), plastic Hand (74,436 params). Same PACS cultures: photo (Academy) → art_painting → cartoon → sketch; metrics on the old domains (photo, art, cartoon). Memory: 8,192 bytes per latent pair, 49,152 bytes per raw RGB plate.

<p align="center"><img src="results/big/fig_big.png" alt="Step 8: the Big Canvas — 128x128 RGB retention and held-out completion" width="920"></p>

**A · Closed-book MSE, old domains (photo, art_painting, cartoon)**

| Arm | Memory | Old domains MSE | All 4 domains MSE |
|---|---:|---:|---:|
| When learned (floor) | — | 0.0083 ± 0.0001 | 0.0082 ± 0.0001 |
| Joint oracle | — | **0.0079 ± 0.0001** | 0.0079 ± 0.0001 |
| Archive · raw | 392.87 MB | **0.0081 ± 0.0001** | 0.0081 ± 0.0001 |
| Reservoir · 1,500 pairs | 12.29 MB | **0.0082 ± 0.0000** | 0.0081 ± 0.0000 |
| Reservoir · 500 pairs | 4.10 MB | 0.0082 ± 0.0000 | 0.0081 ± 0.0000 |
| Recovery · prototypes 320 | 2.62 MB | 0.0083 ± 0.0002 | 0.0083 ± 0.0002 |
| Naive sequential | — | 0.0119 ± 0.0007 | 0.0108 ± 0.0005 |

**B · Held-out plates (never in the archive) — completion MSE, old domains**

| 128×128 cue | render cue latent (v0) | **completion MLP (v1)** | intact plate |
|---|---:|---:|---:|
| centre hole 32×32 (6% missing) | 0.0296 ± 0.0006 | **0.0118 ± 0.0001** | 0.0081 ± 0.0001 |
| centre hole 64×64 (25% missing) | 0.1007 ± 0.0005 | **0.0218 ± 0.0011** | 0.0081 ± 0.0001 |
| lower half missing (50%) | 0.2140 ± 0.0002 | **0.0380 ± 0.0016** | 0.0081 ± 0.0001 |

- **Bigger canvas, sharper memory.** Intact old-domain MSE drops from 0.0124 (64×64, ~19.1 dB) to **0.0081 (~20.9 dB)** — photo 0.0060, art 0.0088, cartoon 0.0096, sketch 0.0079. Naive forgetting is 1.43× ± 0.07 (vs 1.27× at 64×64). Archive interleaved sits 0.0002 above the oracle (~105% of the gap avoided); reservoir 500 pairs (4.1 MB) already matches the floor; recovery from naive with 2.6 MB of prototypes closes 99.0% in pass 1 and 100.6% after 6 passes.
- **Completion: better for small holes, flat for large ones.** 6% hole: 0.0118 vs 0.0152 at 64×64 (and vs v0 0.0296); 25% hole: 0.0218 ≈ 0.0225; half: 0.0380 slightly worse than 0.0353 (the 1,024-d completion MLP saw 1,200 steps instead of 3,000 and half a 128×128 plate is more to invent). v0 raw rendering is 5–6× worse than the completion Hand on every cue.
- **Cost scales with pixels.** At 128×128 one latent pair is 8 KB and a raw plate 49 KB → the full archive raw is 392.9 MB, while 320 prototypes are 2.6 MB and 500 latent pairs 4.1 MB. The Step-7 hierarchy holds: tiny prototypes recover, a few MB of pairs protect online, the raw archive is for history.
- **Still open (v1.6):** online retention under 1 MB. A pilot probe (seed 0) of noisy prototypes (σ 0.1–0.25: 0.0145 vs 0.0150 naive), prototypes + reservoir hybrids, and random reservoirs ≤ 0.5 MB found nothing that cleanly beats the ~1 MB frontier from Step 7.

### Step-8 verdict

| Question | Answer |
|---|---|
| Does the frozen-canvas studio scale to 128×128? | **Yes** — intact old-domain MSE 0.0081 (~20.9 dB vs 19.1 at 64×64); oracle 0.0079. |
| Does retention hold at 128? | **Yes** — archive 0.0081, reservoir 500 (4.1 MB) 0.0082, naive 0.0119 (1.43× forgetting); recovery with 2.6 MB prototypes closes 100.6% of the gap. |
| Does completion improve at 128? | **Partly** — 6% hole 0.0118 (vs 0.0152 at 64), 25% hole 0.0218 (≈0.0225), half 0.0380 (≈0.0353). |
| What's still on the roadmap? | Online retention under 1 MB (no recipe yet); matched open-book test-time retrieval; attention after coverage (settled negative so far); the Long Studio on a real stream. |

---

## Step 9 — Lean Memory & the Open Book (v1.6)

*Command:* `python -m atelier.lean` (5 seeds, ~6 min) → [`results/lean/`](results/lean/)

Two roadmap items on the 64×64 frozen-canvas studio (frozen TAESD canvas, taught Eye 170k frozen after Academy, plastic Hand 74k).

<p align="center"><img src="results/lean/fig_lean.png" alt="Step 9: mixup prototypes under 1 MB and matched open-book test-time retrieval" width="920"></p>

### A · Online retention under 1 MB — generative mixup prototypes

Replaying stored prototype pairs as they are gave only 25% of the gap (Step 7). **Mixup prototypes** draw two prototypes of the same culture and interpolate them in latent space (`E' = λEᵢ + (1−λ)Eⱼ`, `L' = λLᵢ + (1−λ)Lⱼ`) — memory stays K × 2,048 bytes.

| Arm | Memory | Old domains MSE | Gap avoided |
|---|---:|---:|---:|
| When learned (floor) | — | 0.0125 ± 0.0001 | — |
| Joint oracle | — | **0.0122 ± 0.0001** | — |
| Archive · raw | 98.22 MB | **0.0124 ± 0.0001** | 101.5% ± 0.4% |
| Reservoir · 500 pairs | 1.02 MB | 0.0133 ± 0.0001 | 72.0% ± 6.6% |
| **Mixup prototypes · K=320** | **0.59 MB** | **0.0133 ± 0.0001** | **74.2% ± 5.9%** |
| Mixup prototypes · K=160 | 0.28 MB | 0.0141 ± 0.0002 | 47.8% ± 13.6% |
| Mixup prototypes · K=80 | 0.14 MB | 0.0146 ± 0.0003 | 31.2% ± 20.9% |
| Prototypes · K=320 (plain) | 0.59 MB | 0.0148 ± 0.0002 | 25.0% ± 15.6% |
| Naive sequential | — | 0.0158 ± 0.0008 | — |
| Recovery · mixup 320 | 0.59 MB | 0.0128 ± 0.0001 | 90.4% ± 4.6% (pass 1: 79.9% ± 4.8%) |

- **Under 1 MB — matching the 1 MB reservoir.** Mixup prototypes at **0.59 MB** (≈290 prototypes after dedupe) reach **0.0133 ± 0.0001**, the same as reservoir 500 (1.02 MB) with 42% less memory, and beat plain prototypes at the same bytes (0.0148, 25% of the gap) by ~3×. Generating in-between latent motifs costs no extra bytes.
- **Interpolation fills the gaps for free.** K=160 (0.28 MB) still recovers 48% of the gap, K=80 (0.14 MB) 31%. Recovery from naive with the same 0.59 MB closes 90.4% of the gap (79.9% in pass 1) — as cheap as Step 7's plain-prototype recovery.

### B · Matched open-book at test time — held-out plates

Same completion MLP (trained on archive corruptions), same held-out plates (old domains). Retrieval = 16 nearest archived plates by masked pixel distance on visible pixels.

| 64×64 cue | render cue (v0) | closed-book MLP | open-book kNN mean16 | open-book MLP + kNN residual16 |
|---|---:|---:|---:|---:|
| centre hole 16×16 | 0.0319 | **0.0153** | 0.0394 | **0.0151** (−0.95% ± 0.21%) |
| centre hole 32×32 | 0.0994 | **0.0229** | 0.0411 | **0.0218** (−4.68% ± 2.57%) |
| lower half missing | 0.2152 | **0.0357** | 0.0455 | **0.0339** (−5.06% ± 1.12%) |

- **Retrieval alone is no substitute for the learned Hand on unseen plates:** averaging the 16 nearest archived plates' latents (open-book, 98 MB archive) is 1.3–2.6× worse than the closed-book completion MLP.
- **Retrieval helps only as a residual correction:** `MLP(z_cue) + weighted mean(z_full − MLP(z_cue))` over the same 16 neighbours cuts MSE by ~1% (16×16 hole), ~4.7% (32×32) and ~5.1% (half) — consistent across seeds (small std) — at the cost of scanning the archive and 16 extra Eye+MLP forwards. Open-book at test time is a small trim on top of parametric completion, not the main mechanism.

### Step-9 verdict

| Question | Answer |
|---|---|
| Online retention under 1 MB? | **Yes — 0.59 MB of mixup prototypes matches the 1.02 MB reservoir** (0.0133, 74.2% gap avoided) and beats plain prototypes at equal bytes (0.0148, 25%). |
| Does generative interpolation matter? | **Yes** — same bytes, ~3× the gap avoided vs plain prototypes; even 0.14 MB gets 31%. |
| Does open-book retrieval beat closed-book completion? | **No** — kNN latent averaging is 1.3–2.6× worse on unseen plates. As a residual correction it trims 1–5% MSE consistently. |
| What's left on the roadmap? | **The Long Studio** — one uninterrupted run with no task boundaries — plus coverage-aware / active-gaze selection below 0.14 MB. |

---

## Step 10 — The Long Studio (v1.7): one uninterrupted stream, no task boundaries

*Command:* `python -m atelier.longstudio` (3 seeds, ~80 s) → [`results/longstudio/`](results/longstudio/)

No rooms, no resets. The frozen-canvas studio (TAESD canvas, taught Eye 170k frozen, plastic Hand 74k, PACS 64×64 RGB) lives through **200 continuous steps × 128 plates = 25,600 presentations**, wandering across the four visual cultures in 11 unequal chunks (photo, art, cartoon, sketch, photo, …); no boundary is ever announced.

- **online_naive** — Hand trains on the 128 incoming plates only.
- **online_reservoir** — 64 incoming + 64 from a 500-pair reservoir (reservoir sampling over unique plates).
- **long_studio** — every new unique plate is appended to a hash-chained Archive (raw 64×64 RGB, 12,288 bytes); every 5 steps the **Period Eye** scans the whole Archive, measures how far each plate has fallen (current error − error when learned) and queues the worst quarter; each step the Hand trains on 64 incoming + 64 from that queue.

<p align="center"><img src="results/longstudio/fig_long.png" alt="Step 10: the Long Studio — closed-book MSE along one continuous stream" width="920"></p>

| Arm | Final closed-book MSE (mean of 4 domains) | photo | art | cartoon | sketch |
|---|---:|---:|---:|---:|---:|
| Online naive · no memory | 0.0122 ± 0.0002 | 0.0101 | 0.0137 | 0.0156 | 0.0093 |
| Online reservoir · 500 pairs | **0.0117 ± 0.0001** | 0.0098 | 0.0134 | 0.0152 | 0.0084 |
| Long Studio · Archive + Period Eye | 0.0118 ± 0.0002 | 0.0097 | 0.0133 | 0.0153 | 0.0089 |

- **A continuous life is gentler than rooms.** With 15–25-step chunks and cultures recurring, plain online learning tracks the mixture: final mean 0.0122, only 0.0004–0.0005 above the replay arms — no catastrophic collapse. Memory still helps a little: reservoir 0.0117, Long Studio 0.0118.
- **The Period Eye as an online scheduler ties the reservoir.** Scanning the whole Archive every 5 steps and replaying the worst-fallen quarter gives 0.0118 vs 0.0117 for uniform reservoir replay — parity, not a win (consistent with every earlier selector experiment).
- **The Archive grows and stays intact.** After 200 steps it held **7,647 unique plates** (94.0 MB raw), no edits, and `verify()` passed on all 3 seeds (SHA-256 chain). *History lives in the archive; online stability lives in a small replay buffer.*

### Step-10 verdict

| Question | Answer |
|---|---|
| Can the studio live without task boundaries? | **Yes** — 200 steps, 25,600 plates, no resets; the Period Eye schedules revisits from the growing Archive. |
| Does online naive collapse? | **No** — recurring chunks keep it within 0.0004–0.0005 of the memory arms (0.0122 vs 0.0117–0.0118). |
| Does the Period Eye scheduler beat a reservoir? | **Ties** — 0.0118 vs 0.0117. Scheduling the worst-fallen quarter works, not better than uniform replay. |
| Archive integrity? | **Verified on all seeds** — 7,647 plates, 94.0 MB raw, hash chain intact. |

---

## Step 11 — Attention after coverage (v1.8): who gets replayed at ~0.14 MB?

*Command:* `python -m atelier.gaze` (5 seeds, ~3 min) → [`results/gaze/`](results/gaze/)

Step 9 got 31% of the gap from 80 k-means prototypes + mixup (0.14 MB). Can a better *selector* — coverage or active gaze — push a 0.14 MB budget further, or is k-means the control to beat? Same studio, rooms photo (Academy) → art → cartoon → sketch, mixup replay 64+64 per batch, 15 epochs per room, ~20 prototype pairs per culture (0.14–0.16 MB).

<p align="center"><img src="results/gaze/fig_gaze.png" alt="Step 11: prototype selectors at the 0.14 MB budget" width="920"></p>

| Selector (K = 80, ~0.14–0.16 MB) | Old domains MSE | Gap avoided |
|---|---:|---:|
| When learned (floor) | 0.0125 ± 0.0001 | — |
| Joint oracle | **0.0122 ± 0.0001** | — |
| Naive · no replay | 0.0158 ± 0.0008 | — |
| Random plates + mixup | 0.0144 ± 0.0002 | 38.7% ± 14.5% |
| **k-center coverage + mixup** | **0.0140 ± 0.0002** | **50.8% ± 8.8%** |
| Linear herding + mixup | 0.0141 ± 0.0002 | 47.9% ± 15.9% |
| k-means medoids + mixup (Step 9) | 0.0146 ± 0.0003 | 31.2% ± 20.9% |
| k-means + active gaze + mixup | 0.0146 ± 0.0003 | 32.0% ± 22.5% |

- **Coverage finally wins — once mixup is in the mix.** At K = 80, **k-center farthest-point coverage** reaches 0.0140 (50.8% of the gap) and linear herding 0.0141 (47.9%), both beating k-means medoids (0.0146, 31%) and random plates (0.0144, 39%). Interpolating between *extremes* covers the latent space better than interpolating between cluster centres. (In Step 2a, without mixup, k-center extremes lost to random — the generator changes the answer.)
- **Active gaze does nothing here.** Weighting the replay culture by the Hand's current error on it gives 0.0146 — identical to uniform k-means mixup; the cultures' prototype errors are too similar for the weighting to matter.
- **Size still beats selection.** 0.14 MB of coverage-selected mixup prototypes (0.0140, 51%) doesn't reach 0.59 MB of k-means mixup (0.0133, 74%, Step 9), but it is the best 0.14 MB recipe so far — ~+20 points over plain k-means.

### Step-11 verdict

| Question | Answer |
|---|---|
| Does coverage-aware selection help at ~0.14 MB? | **Yes** — k-center coverage + mixup: 0.0140 (50.8% gap avoided) vs k-means 0.0146 (31%) and random 0.0144 (39%). Herding 0.0141 close behind. |
| Does active gaze help? | **No** — error-weighted culture replay is identical to uniform (0.0146). |
| Is the secondary thread closed? | **Yes** — at tiny budgets, interpolate between extremes (k-center) rather than centres; bytes still matter more (0.59 MB → 0.0133). |

---

## Step 12 — The Compressed Open Book (v1.9): 0.14–0.59 MB at test time

*Command:* `python -m atelier.compressed` (5 seeds, ~5.5 min) → [`results/compressed/`](results/compressed/)

Step 9 showed the 98.2 MB raw Archive helps held-out cue completion only as a residual correction (+1–5%) on top of the closed-book `CompletionHand64` MLP. Step 12 asks whether the compressed memory itself — K prototype pairs `(E, L)`, 2,048 bytes each, the same 0.14–0.59 MB that suffices for online replay — can be the open book at test time, with **no raw Archive**.

At test time only the prototype pairs are available: `Z_j = Hand(E_j)` and the Hand's drift residual `R_j = L_j − Hand(E_j)`. Retrieval is k = 16 nearest prototypes by squared L2 in the Hand's latent space (inverse-distance weighted, as in Step 9). Two headline memories: k-center coverage at K = 80 (~0.16 MB) and k-means medoids at K = 320 (~0.59 MB); the report and CSV also run k-means 80 (0.14 MB) and k-center 320 (0.66 MB). Same studio, seeds 0–4; the completion MLP protocol is unchanged from Step 9.

<p align="center"><img src="results/compressed/fig_compressed.png" alt="Step 12: the compressed open book — intact-plate correction and cued completion at 0.14–0.59 MB" width="920"></p>

**A · Intact held-out plates (old domains MSE)** — can prototype memory correct a drifted Hand with no re-study?

| Test-time memory | On naive Hand (0.0158) | On archive-streamed Hand (0.0124) |
|---|---:|---:|
| No lookup (closed Hand) | 0.0158 ± 0.0008 | 0.0124 ± 0.0001 |
| + residual · k-center 80 (0.16 MB) | 0.0153 ± 0.0004 | 0.0128 ± 0.0001 |
| + residual · k-means 320 (0.59 MB) | **0.0147 ± 0.0003** | 0.0126 ± 0.0001 |
| Pure prototype teacher retrieval · k-means 320 | 0.0540 ± 0.0009 | 0.0522 ± 0.0002 |

*Floor when learned 0.0125 ± 0.0001 · joint oracle 0.0122 ± 0.0001.*

**B · Cued completion on held-out plates (old domains MSE; closed-book MLP = 0.0153 / 0.0229 / 0.0357)**

| Test-time open book | Memory | hole 16×16 | hole 32×32 | lower half |
|---|---:|---:|---:|---:|
| None — closed-book CompletionHand64 | 0 | 0.0153 ± 0.0001 | 0.0229 ± 0.0007 | 0.0357 ± 0.0005 |
| Prototype residual · k-center 80 | 0.16 MB | 0.0156 ± 0.0001 | 0.0230 ± 0.0007 | 0.0358 ± 0.0005 |
| Prototype residual · k-means 320 | 0.59 MB | 0.0155 ± 0.0002 | 0.0230 ± 0.0007 | 0.0357 ± 0.0005 |
| Prototype residual · k-center 320 | 0.66 MB | 0.0155 ± 0.0001 | 0.0230 ± 0.0008 | 0.0357 ± 0.0005 |
| Prototype residual · k-means 80 | 0.14 MB | 0.0155 ± 0.0002 | 0.0230 ± 0.0008 | 0.0357 ± 0.0005 |
| Pure prototype teacher kNN16 (k-means 320) | 0.59 MB | 0.0527 ± 0.0002 | 0.0535 ± 0.0004 | 0.0569 ± 0.0004 |
| **Raw Archive** · MLP + residual16 (Step 9) | 98.2 MB | **0.0151 ± 0.0001** | **0.0218 ± 0.0002** | **0.0339 ± 0.0001** |
| Raw Archive · kNN mean16 (Step 9) | 98.2 MB | 0.0394 ± 0.0001 | 0.0411 ± 0.0001 | 0.0455 ± 0.0001 |

- **Prototype memory cannot replace the Archive as an open book for cues.** At every budget from 0.14 to 0.66 MB, MLP + prototype residual sits at 0.0155–0.0156 / 0.0230 / 0.0357–0.0358 — flat, selector-independent, and slightly worse than the closed-book MLP on the small hole; pure prototype retrieval is far worse (0.051–0.060). The archive's 1–5% residual trim needs residuals computed from *real cued plates* (98 MB), not 80–320 latent prototypes (residual gain: archive +0.95% / +4.68% / +5.06%; prototypes −1.9 to −0.0%).
- **On intact plates it is a small band-aid, not a restoration.** Applied to the forgotten naive Hand, prototype residuals close 13% ± 9% (0.16 MB) and 31% ± 10% (0.59 MB) of the naive forgetting gap (0.0158 → 0.0153 / 0.0147); they never reach the floor (0.0125) or the archive-streamed Hand (0.0124). Applied to the already-retained archive Hand they slightly hurt (0.0124 → 0.0128 / 0.0126).
- **The division of labour stands.** Tiny prototype memory is for *online retention* (Steps 9–11: 0.59 MB, 74% gap avoided); raw history is for *test-time correction* — Step 12 shows the 98 MB Archive still earns its keep there, on cues the closed-book Hand gets wrong.

### Step-12 verdict

| Question | Answer |
|---|---|
| Can 0.14–0.59 MB of prototype pairs act as the open book at test time? | **No for cues** — prototype residual leaves completion unchanged or slightly worse (0.0155 vs 0.0153; 0.0230 vs 0.0229; 0.0357 vs 0.0357); pure retrieval is 3.5–4× worse. |
| Can it correct a drifted Hand on intact plates? | **A little** — 31% of the naive gap with 0.59 MB (0.0158 → 0.0147), still above the 0.0125 floor; it hurts the already-retained Hand. |
| Does the raw Archive still matter at test time? | **Yes** — only the 98.2 MB Archive's real cued residuals deliver the 1–5% trim (Step 9); no compressed prototype memory reproduces it. |

---

## Step 13 — The Long Life (v2.0): 1,000 uninterrupted steps, bounded hot memory, lossless cold Archive

*Command:* `python -m atelier.longlife` (3 seeds, ~2 min) → [`results/longlife/`](results/longlife/)

Same frozen-canvas studio (TAESD canvas, EyeCanvas 170,212 frozen, HandAdapter 74,436 plastic; PACS 64×64 RGB), one **1,000-step** continuous stream × 128 plates = **128,000 presentations** (~16 passes over the 7,993 train plates) in 20 unequal chunks across five cycles of the four cultures. No boundary is ever announced. Four arms, updated every step:

- **online_naive** — 128 incoming plates only.
- **online_reservoir** — 64 incoming + 64 from a 500-pair reservoir (1.02 MB hot).
- **long_studio** — every new unique plate appended to the raw hash-chained Archive; the Period Eye scans the whole Archive every 25 steps and queues the worst-fallen quarter for 64+64 replay (Step 10).
- **tiered_studio** — **hot** = 500 latent pairs (1.02 MB): 250 reservoir + 250 Period-Eye worst-fallen, refreshed every 25 steps from the **cold** archive. Cold = every raw plate in lossless **zlib blocks** (512 plates per block) with the same per-plate SHA-256 chain; `verify()` decompresses every block and recomputes the chain.

<p align="center"><img src="results/longlife/fig_longlife.png" alt="Step 13: the Long Life — 1,000 continuous steps, bounded hot memory, lossless cold Archive" width="960"></p>

| Arm | Final closed-book MSE (mean of 4 domains) | photo | art | cartoon | sketch |
|---|---:|---:|---:|---:|---:|
| Online naive · no memory | 0.01147 ± 0.00003 | 0.0098 | 0.0133 | 0.0150 | 0.0078 |
| Online reservoir · 500 pairs (1.02 MB) | 0.01171 ± 0.00003 | 0.0099 | 0.0135 | 0.0153 | 0.0081 |
| Long Studio · raw Archive + Period Eye | **0.01104 ± 0.00004** | 0.0092 | 0.0128 | 0.0144 | 0.0078 |
| **Tiered Studio · 1.02 MB hot + lossless cold Archive** | **0.01123 ± 0.00005** | 0.0093 | 0.0129 | 0.0147 | 0.0080 |

- **Nothing collapses over a long life.** After 128,000 presentations (~16 passes) every arm sits between 0.0110 and 0.0117, with late-window (steps 800–1,000) spreads under 0.0002. The recurring chunks keep the problem stable; the Period-Eye arms still win by ~0.0005.
- **Bounded hot memory + lossless cold storage works.** `tiered_studio` keeps a 1.02 MB hot replay pool refreshed from the cold Archive and lands at **0.0112** — within 0.0002 of the full raw-Archive Period Eye (0.0110) and better than naive (0.0115) and plain reservoir (0.0117).
- **The cold Archive is lossless and 2.06× smaller.** 7,993 plates: **98.22 MB raw → 47.60 MB zlib** (16 blocks of 512 plates, ~5,955 bytes/plate), SHA-256 chain verified from the decompressed stream on all 3 seeds; the tamper test catches one flipped compressed byte. Hot memory stays 1.02 MB either way.
- **A surprise:** with cultures recurring many times, plain online naive (0.0115) edges out the 500-pair reservoir (0.0117) by step 1,000 — uniform reservoir replay adds little steady-state value here; the Period-Eye scheduling does.

### Step-13 verdict

| Question | Answer |
|---|---|
| Does the studio survive a 16-pass continuous life? | **Yes** — 1,000 steps, 128,000 plates, final MSE 0.0110–0.0117, no collapse. |
| Is a bounded hot pool + compressed cold Archive enough? | **Yes** — 1.02 MB hot + 47.60 MB lossless cold = 0.0112 vs 0.0110 for the 98.22 MB raw Archive + Period Eye. |
| Zero-loss guarantee? | **Kept** — zlib blocks decompress byte-exact, per-plate SHA-256 chain verified; 2.06× smaller. |

---

## Step 14 — The Full Plate (v2.1): frozen TAESD studio at 256×256 RGB

*Command:* `python -m atelier.fullplate` (3 seeds, ~23 min) → [`results/fullplate/`](results/fullplate/)

PACS images are natively 227×227; Steps 6–13 lived at 64×64 and Step 8 stopped at 128×128. Step 14 runs the same frozen-canvas studio at **256×256 RGB**: the fully-convolutional TAESD canvas (latent 4×32×32 = 4,096 dims, 2,445,063 params), EyeCanvas 170,212 frozen, HandAdapter 74,436 plastic. Memory scales accordingly: 32,768 bytes per latent pair, 196,608 bytes per raw RGB plate, **1.57 GB** raw Archive accounting. Protocol as in Step 8's Big Canvas: Academy photo, rooms art→cartoon→sketch (12 epochs), arms naive / joint oracle / 500-pair reservoir (16.4 MB) / raw Archive replay / recovery from prototypes (K = 320 = 10.5 MB, 6 passes, scored at pass 0, 1, 6), plus held-out completion with `CompletionHand64` (4,096→512→512→4,096, 4.46M params) from 256×256 cues: centre hole 64×64 (6%), centre hole 128×128 (25%), lower half (50%).

<p align="center"><img src="results/fullplate/fig_fullplate.png" alt="Step 14: the Full Plate — frozen-canvas studio at 256×256 RGB" width="920"></p>

**A · Closed-book retention on old domains (photo, art, cartoon) — 3 seeds**

| Arm | Old domains MSE | Memory |
|---|---:|---:|
| When learned (floor) | 0.00502 ± 0.00005 | — |
| Joint oracle (all 4 at once) | **0.00458 ± 0.00014** | — |
| Raw Archive replay (all seen, accounting) | 0.00487 ± 0.00011 | 1.57 GB |
| Reservoir · 500 pairs | 0.00482 ± 0.00012 | 16.4 MB |
| Recovery · 320 prototypes (6 passes from naive) | 0.00501 ± 0.00006 | 10.5 MB |
| Naive sequential | 0.00864 ± 0.00072 | — |

*Naive forgetting factor 1.72× ± 0.15 · gap avoided: Archive 104.1% ± 2.5%, Reservoir 105.9% ± 4.3% · recovery closes 82.2% ± 9.7% of the gap in pass 1 and 100.3% ± 1.2% after 6 passes.*

**B · Held-out completion from 256×256 cues (old domains MSE)**

| Cue | render cue latent | **CompletionHand64** | intact plate |
|---|---:|---:|---:|
| centre hole 64×64 (6% missing) | 0.0272 ± 0.0000 | **0.0091 ± 0.0002** | 0.0049 ± 0.0001 |
| centre hole 128×128 (25% missing) | 0.0987 ± 0.0002 | **0.0204 ± 0.0006** | 0.0049 ± 0.0001 |
| lower half missing (50%) | 0.2134 ± 0.0003 | **0.0383 ± 0.0010** | 0.0049 ± 0.0001 |

- **Resolution is a real lever on what the studio can see.** Intact old-domain MSE drops from 0.0124 (64×64, Step 6) and 0.0081 (128×128, Step 8) to **0.0049** at 256×256 — 40% below the 128 result. Naive forgets 1.72× (vs 1.43× at 128), while the replay arms all land within 0.0003 of the joint oracle (0.0046).
- **Recovery still works at 256.** 10.5 MB of K = 320 prototypes close **82.2% ± 9.7%** of the gap in pass 1 and **100.3% ± 1.2%** after 6 passes; the 16.4 MB reservoir and the 1.57 GB Archive sit within 0.0001 of each other.
- **Completion improves where the hole is small or moderate, not when half is gone:** 64×64 hole 0.0091 (vs 0.0118 at 128), 128×128 0.0204 (vs 0.0218), lower half 0.0383 (vs 0.0380). For halves the bottleneck is missing information, not pixels; for small holes the 4,096-d cue latent gives the completion MLP real signal.
- **Bigger plates are not cheap.** Raw history at 256 is 1.57 GB for 7,993 plates; a 500-pair reservoir is 16.4 MB and recovery prototypes 10.5 MB, each 2.6× the 128×128 footprint. The 64×64 studio remains the cheap workhorse; 256×256 is the fidelity mode.

### Step-14 verdict

| Question | Answer |
|---|---|
| Does 256×256 strengthen the studio? | **Yes** — intact MSE 0.0049 vs 0.0081 at 128 and 0.0124 at 64; Archive 0.0049 / Reservoir 0.0048. |
| Does retention hold? | **Yes** — naive forgets 1.72×; replay arms avoid ~104–106% of the gap; 10.5 MB of prototypes recover 100% of the gap after 6 passes. |
| Does held-out completion improve? | **On small/medium holes** — 0.0091 vs 0.0118 and 0.0204 vs 0.0218; lower half stays 0.0383 (information-bound). |

---

## Step 15 — Draw from a Fragment (v2.2): the studio in a local web page

*Commands:* **live browser demo** <https://d4vid-le.github.io/atelier/demo.html> · `python -m atelier.demo --export-web` (rebuild `docs/assets/demo/`, ~11 s) · `python -m atelier.demo` (local server at `http://127.0.0.1:8000`) · `python -m atelier.demo --train` (retrain + export, ~50 s) → [`results/demo/`](results/demo/) · weights: [`demo/demo_state.npz`](demo/demo_state.npz) (1.43 MB, float16)

Two surfaces wrap the 64×64 frozen-canvas studio into one page — paint a fragment with the brush / eraser / colours, or load a held-out PACS plate and hide a 16×16 hole, 32×32 hole, or the lower half. **EyeCanvas → HandAdapter** gives the blind guess, **CompletionHand64** completes it, frozen TAESD decodes both, and the **Step 9 Archive open book** (16 nearest raw Archive plates by visible-pixel distance, weighted residual) trims the completion. MSE against the held-out plate is shown on every tile.

<p align="center"><a href="https://d4vid-le.github.io/atelier/demo.html"><img src="docs/assets/demo_browser.png" alt="Draw from a Fragment — browser edition: held-out cartoon plate with a 32×32 hole, blind Hand, CompletionHand64 and precomputed Archive open book; runs 100% client-side" width="880"></a></p>

- **Browser edition — no server, no install.** `docs/demo.html` + `docs/assets/demo/` run the whole studio client-side in pure JavaScript (`engine.mjs`): EyeCanvas 170,212 + HandAdapter 74,436 + CompletionHand64 525,568 + frozen TAESD decoder 1,222,531 = **1,992,747 params**, 3.99 MB float16. Weights load once (cached), then a completion takes ~1.9 s in the browser. Parity against PyTorch: latent MAE ~3×10⁻⁷; decoded pixel MAE ~7×10⁻⁵ (fp16 weights); displayed MSE matches Python to 4 decimals. 24 held-out PACS sample plates + 72 precomputed Archive open-book tiles ship alongside, so held-out samples show all four tiles; drawing from scratch runs live.
- **Local Python page — live Archive open book for any fragment.** `python -m atelier.demo` serves the same UI with a Python backend: the Archive latents for all 7,993 plates build in ~0.3 s, a completion round trip is ~0.6 s cold / ~7 ms warm on MPS, and the open book is computed live for the current cue. Seed 0 retrain with the Step 9 protocol: archive-streamed Hand old MSE 0.0124; held-out cues raw 0.0333 / 0.1022 / 0.2160 → closed-book CompletionHand64 **0.0153 / 0.0229 / 0.0358** → open-book Archive residual **0.0152 / 0.0218 / 0.0340** (+0.93% / +5.25% / +4.96%). `--no-pacs` serves draw-only without PACS.
- **What ships.** `demo/demo_state.npz` (1.43 MB float16: Eye + Hand + CompletionHand64), `docs/demo.html` + `docs/assets/demo/{engine.mjs, weights.bin, weights.json, samples/}`, `src/atelier/demo.py`, screenshots, `results/demo/`.

<p align="center"><img src="docs/assets/demo_screenshot.png" alt="The local Python edition: held-out cartoon plate, 32×32 hole, blind Hand, CompletionHand64 and live Archive open book" width="860"></p>

### Step-15 verdict

| Question | Answer |
|---|---|
| Can the studio be wrapped into a real interactive demo? | **Yes** — live in the browser (3.99 MB float16, pure JS) and as a local Python server with live Archive open book. |
| Does it reproduce the Step 9 open book? | **Yes** — seed 0 held-out cues: closed MLP 0.0153 / 0.0229 / 0.0358 → open book 0.0152 / 0.0218 / 0.0340 (+0.93% / +5.25% / +4.96%). |
| What ships? | `demo/demo_state.npz` (1.43 MB), `docs/demo.html` + `docs/assets/demo/` (4.6 MB: JS engine, weights, 24 samples + 72 open-book tiles), `src/atelier/demo.py`. |

---

## Step 16 — The Learned Open Book (v2.3): distilling the Archive's residual trim into 656k weights

*Command:* `python -m atelier.learnedbook` (5 seeds, ~2 min) → [`results/learnedbook/`](results/learnedbook/)

Step 9 showed the 98.2 MB raw Archive trims held-out cue completion by 1–5% as a residual; Step 12 showed 0.14–0.59 MB of prototype latents cannot replace that raw-plate memory at test time. Step 16 asks whether the trim can be **learned** from the Archive and distilled into a small parametric corrector that needs **no Archive** at test time.

Per seed (64×64 studio, archive-interleaved stream, 5 seeds): train the usual studio + `CompletionHand64`; split the 7,993 archive plates into memory **M** (80%, 6,394) and queries **Q** (20%, 1,599; 90/10 train/val); for each cue compute the Step-9 nearest-16 residual targets for Q using **only M** (no self-leakage); train a `ResidualCorrector` MLP `[z_cue, z_mlp]` → residual (**512→512→512→256, 656,640 params**, zero-init last layer). Test on the held-out PACS test plates with no Archive: `closed_mlp`, `learned_openbook` (MLP + corrector), and `archive_openbook` (Step-9 residual from all 7,993 raw plates).

<p align="center"><img src="results/learnedbook/fig_learnedbook.png" alt="Step 16: the Learned Open Book — distilling the Archive's residual trim into 656k weights" width="920"></p>

| Cue (64×64) | Closed MLP | **+ learned corrector** (656k, no Archive) | + Archive open book (98.2 MB) | Archive trim captured |
|---|---:|---:|---:|---:|
| hole 16×16 | 0.01527 ± 0.00008 | 0.01522 ± 0.00013 (+0.37% ± 0.46%) | 0.01513 ± 0.00010 (+0.95% ± 0.22%) | 32% ± 40% |
| hole 32×32 | 0.02291 ± 0.00070 | **0.02223 ± 0.00016** (+2.90% ± 2.67%) | 0.02183 ± 0.00017 (+4.68% ± 2.57%) | 54% ± 20% |
| lower half | 0.03570 ± 0.00045 | **0.03455 ± 0.00006** (+3.20% ± 1.20%) | 0.03389 ± 0.00008 (+5.06% ± 1.12%) | 61% ± 12% |

- **The Archive’s trim is mostly learnable.** With no Archive at test time, the 656,640-param corrector captures **54%** of the Archive trim on the 32×32 hole and **61%** on the lower half; on the lower half it improves every seed (+1.5% to +4.8%, mean +3.20% ± 1.20%).
- **Small holes are mostly noise.** On the 16×16 hole the total trim is only ~0.95%, and the corrector captures 32% ± 40% (+0.37% ± 0.46%), with one seed slightly negative — there is too little signal to learn.
- **The Archive still wins in absolute terms, by a little.** Lower half: learned 0.03455 vs Archive 0.03389 (0.00066); hole32: 0.02223 vs 0.02183 (0.00040). The raw Archive remains the stronger teacher; the student recovers most of the gap from 2.6 MB of float32 weights (~1.3 MB float16).
- **This closes Step 12’s thread.** Prototype latents could not reproduce the trim; a learned function of `[z_cue, z_mlp]` trained on held-out archive splits does — the trim is not raw-plate lookup magic, it is a generalisable correction.

### Step-16 verdict

| Question | Answer |
|---|---|
| Can the Archive residual be distilled into weights? | **Yes** — 54% (hole 32×32) and 61% (lower half) of the Archive trim with 656,640 params and no Archive at test time; 16×16 too small/noisy (32% ± 40%). |
| Does the raw Archive still help? | **Yes, slightly** — 0.02183 vs 0.02223 (hole 32×32) and 0.03389 vs 0.03455 (lower half); raw plates remain the best teacher. |
| What does it mean? | The open-book trim is a learnable correction, not a lookup table: a weights-only learned open book works on unseen PACS plates. |

---

## Repository map

```
atelier/
├── README.md                  ← you are here
├── docs/
│   ├── index.html             ← the 3D architecture page (three.js, vendored)
│   ├── demo.html              ← step 15: live browser demo (pure JS, no server)
│   ├── assets/                ← figures + sample plates used by the page
│   │   └── demo/              ← engine.mjs + weights.bin (3.99 MB fp16) + 24 samples + 72 open-book tiles
│   └── vendor/                ← three.module.min.js r170 + OrbitControls
├── src/atelier/
│   ├── config.py              ← periods, budgets, hyper-parameters
│   ├── data.py                ← Fashion-MNIST + the six conventions
│   ├── models.py              ← Eye, Renderer (Hand), Academy, param count
│   ├── archive.py             ← append-only hash-chained archive
│   ├── engine.py              ← the loop: errors, training, academy
│   ├── salon.py               ← Period Eye selection + random control
│   ├── figures.py             ← catalogue figures (Agg/matplotlib)
│   ├── run.py                 ← single-run CLI (the original exhibition)
│   ├── validate.py            ← step 1: 5 seeds × arms vs oracle / EWC / reservoir
│   ├── curator.py             ← step 2a: curated interleaved replay pools
│   ├── protocol.py            ← step 2b: open-book vs closed-book, archived probes + cues
│   ├── horizon.py             ← step 2c: 14-room Long Exhibition, recovery by horizon
│   ├── assoc.py               ← step 3: associative Hand (fast weights + completion MLP)
│   ├── readout.py             ← step 4: retrieval-aware readout + held-out completion
│   ├── pacs.py                ← step 5: PACS dataset (64x64 RGB) + Studio64 model + 64px cues
│   ├── real.py                ← step 5: the Real Studio (real visual cultures, 5 seeds)
│   ├── canvas.py              ← step 6: the Frozen Canvas (frozen TAESD + taught Eye + plastic Hand)
│   ├── cost.py                ← step 7: the Cost of Memory (retention per byte + prototype recovery)
│   ├── big.py                 ← step 8: the Big Canvas (128x128 RGB, 3 seeds)
│   ├── lean.py                ← step 9: mixup prototypes + matched open-book test-time retrieval
│   ├── longstudio.py          ← step 10: the Long Studio (200 continuous steps, Archive + Period Eye)
│   ├── gaze.py                ← step 11: attention after coverage (prototype selectors at 0.14 MB)
│   ├── compressed.py          ← step 12: the Compressed Open Book (0.14–0.59 MB prototype memory at test time)
│   ├── longlife.py            ← step 13: the Long Life (1,000 steps, tiered hot/cold Archive, CompressedArchive)
│   ├── fullplate.py           ← step 14: the Full Plate (256×256 RGB frozen-canvas studio)
│   ├── demo.py                ← step 15: Draw from a Fragment (local web demo + browser export)
│   └── learnedbook.py         ← step 16: the Learned Open Book (distil the Archive residual into a corrector)
├── demo/demo_state.npz        ← step 15: shipped demo weights (1.43 MB float16: Eye + Hand + CompletionHand64)
├── tests/test_atelier.py      ← unittest suite (archive tamper, fisher, curators, assoc, readout, pacs, canvas, cost, big, lean, longstudio, gaze, compressed, longlife, fullplate, demo)
├── results/
│   ├── report.json, fig_*.png, samples/   ← the single run
│   ├── validation/            ← step 1: report.json, summary.csv, fig_validation.png
│   ├── curator/               ← step 2a: report.json, summary.csv, fig_curator.png
│   ├── protocol/              ← step 2b: report.json, summary.csv, fig_protocol.png
│   ├── horizon/               ← step 2c: report.json, summary.csv, fig_horizon.png
│   ├── assoc/                 ← step 3: report.json, summary.csv, fig_assoc.png
│   ├── readout/               ← step 4: report.json, summary.csv, fig_readout.png
│   ├── real/                  ← step 5: report.json, summary.csv, fig_real.png
│   ├── canvas/                ← step 6: report.json, summary.csv, fig_canvas.png
│   ├── cost/                  ← step 7: report.json, summary.csv, fig_cost.png
│   ├── big/                   ← step 8: report.json, summary.csv, fig_big.png
│   ├── lean/                  ← step 9: report.json, summary.csv, fig_lean.png
│   ├── longstudio/            ← step 10: report.json, summary.csv, fig_long.png
│   ├── gaze/                  ← step 11: report.json, summary.csv, fig_gaze.png
│   ├── compressed/            ← step 12: report.json, summary.csv, fig_compressed.png
│   ├── longlife/              ← step 13: report.json, summary.csv, fig_longlife.png
│   ├── fullplate/             ← step 14: report.json, summary.csv, fig_fullplate.png
│   ├── demo/                  ← step 15: report.json, summary.csv
│   └── learnedbook/           ← step 16: report.json, summary.csv, fig_learnedbook.png
├── pyproject.toml
├── LICENSE                    ← MIT + No Claude (MITNC-1.0)
└── .gitignore                 ← .venv, data, runs (runtime artifacts)
```

## Roadmap

- **The learned corrector in the demo.** Fold Step 16's 656k-param corrector (fp16 ~1.3 MB) into the browser and local demos for a weights-only, Archive-free open book on any fragment; try smaller hidden sizes and cue-conditioned variants.
- **Hours-long lives.** Ten times longer streams with tiered compression at scale, and a Period Eye cheaper than a full Archive scan.
- **A culture beyond PACS.** Non-PACS art corpora, video / 3D scenes, and real-time sketch or handwriting streams.
- **A camera demo.** Point a live webcam at a room, occlude the frame and complete it in real time (WebGPU / WASM), with the learned corrector trimming live.

## License

**MIT + No Claude License (MITNC-1.0)** © 2026 David Le — MIT-style rights for everyone except Anthropic, PBC and its affiliates (license text by The Shop, <https://github.com/the-shop/mitnc>, MITNC-1.0 frozen). Three.js is MIT-licensed (vendored in `docs/vendor/`). Step 6 uses the TAESD weights by Ollin Boer Bohan (`madebyollin/taesd`), downloaded at runtime from Hugging Face as a frozen canvas; PACS is downloaded from the `flwrlabs/pacs` Hugging Face dataset.
