# Progress: what has been done, in order

Status of this file: written 2026-11-30 (CET) from `docs/EXPERIMENTS.md`, `eval/TEST_LOG.md`,
`docs/MVP_REPORT.md`, the `README.md` status block and `docs/HANDOFF.md`. Nothing here was
re-measured for this file; where a number is missing, no source was found.

**How to read the numbers.** **Synthetic** = plans made by our generator, or dataset plans
(Swiss Dwellings, ResPlan, CubiCasa5k) re-rendered by us. **Real** = scans of real plans. The few
real plans we have (3 historic plans, 2 DIN plans found on the web) were labelled by an agent by
eye, not by an expert, so they are indications, not a benchmark. *Correct-closed* is the headline
metric: the model is closed, every room matches the truth (IoU at least 0.85), the room count is
right and the floor-area error is at most 3 % (`docs/EVAL_PROTOCOL.md` §3). Dates are 2026.

**Nothing in this file has been measured on a large set of real German plans, and nothing has been
checked by the pilot expert.** The targets in `KELPOD_CONTEXT.md` (under 3 minutes, over 95 %
closure) are targets, not results.

## 1. Before the pivot (5 to 19 Nov)

- 5 Nov: product requirements and development plan. 6 Nov: a first offline pipeline with a web UI
  on Apple silicon (merged as PR #1). This was for an earlier idea. It is **not** part of the
  current product (`CLAUDE.md`); do not build on it.
- 12 Nov: first status-update pitch. 19 Nov: the pivot to "old German floor plans to closed IFC
  models", with new slides (`presentation/`), and `KELPOD_CONTEXT.md` as the single source of truth.

## 2. First end-to-end pipeline and the evaluation protocol (23 to 24 Nov)

- **Pipeline** (`src/kelpod/`): clean (deskew, stains, folds), segment (classical image
  processing), OCR (RapidOCR with German number, BRH and room-stamp parsers), geometry (scale from
  dimension chains, least-squares fit, closed rooms), export (IFC4 and IFC2X3, re-opened with
  IfcOpenShell as a check). Command: `kelpod convert plan.pdf -o model.ifc`.
- **Evaluation protocol v1** (`docs/EVAL_PROTOCOL.md`): frozen validation and test splits with
  hash manifests, a metric panel, a promotion rule with confidence intervals, at most 2 locked runs
  per branch, an append-only log (`eval/TEST_LOG.md`). `main` is the baseline; a change gets in only
  by passing the protocol.
- **First measurements (synthetic; `docs/MVP_REPORT.md`, classical pipeline, 30 plans each):**
  degrade 0.5: 80 % fully closed, room IoU 0.962; degrade 1.0: 53 % closed, room IoU 0.869; 5.8 to
  7.9 s per plan on an unloaded CPU node. A 5-plan smoke on the held-out style scored much lower
  (correct-closed 0.2); five plans are too few to conclude, but it hinted that the classical
  segmenter is tuned to our own drawing style.
- **Learned segmenter, first training** (`finetune-unet-v0`, 1.01 GPU-h on one RTX A6000): a U-Net
  (ResNet-34) with a deterministic vectoriser. Synthetic val (200 plans): correct-closed 0.720
  (classical) vs 0.980 (learned), edit cost 4.14 vs 0.45. Dataset pages at mask level, room IoU
  classical / zero-shot CubiCasa5k model / fine-tuned: Swiss Dwellings 0.31 / 0.68 / 0.97, ResPlan
  0.60 / 0.54 / 0.98, CubiCasa5k 0.20 / 0.84 / 0.86 (all synthetic or re-rendered, dev numbers, no
  locked run). Not made the default yet.

## 3. Experiments that did not pass (24 to 25 Nov)

All recorded in `docs/EXPERIMENTS.md` with the reason. Each failure taught us something.

- **ocr-chainsum** (joint decoding of dimension chains): dimension recall 0.708 to 0.793, but
  correct-closed only 0.720 to 0.725 on val-synth (synthetic). Not run through the locked
  evaluation, because the gain was far below the bar.
- **din-web-plans** (low-resolution web plans, thin double-line walls): locked run 1 **FAIL**.
  Door precision fell 3 to 6 pp, edit cost rose 11 to 24 %.
- **din-web-v2** (fix of the above): run 1 failed on door recall; after a fix, run 2 (of 2) failed
  rule 2: fresh correct-closed +1.5 pp [-1.0, +4.0], too small. Branch closed. The two runs
  differed by 1.5 pp on the same idea, which shows how noisy a single run is.
- **ocr-fast** (make OCR at least 40 % faster): negative. Faster detection cost 3 to 12 pp of
  dimension recall. Nothing kept, 0 GPU-h.

## 4. baseline-v1: the learned segmenter becomes the default (24 to 25 Nov)

- `exp/learned-v1`: ResNet-34 U-Net retrained with strong style and degradation randomisation, 2
  seeds, 1.86 + 1.65 GPU-h. Accurate, but too slow for the +25 % runtime rule.
- `exp/learned-fast`: the whole page in one pass at 0.65 scale (network about 35 s to about 3 s on
  1 core), same weights, no retraining.
- **Locked run 1, worse of 2 seeds (synthetic): PASS. Promoted, `main` = baseline-v1.**
  Fresh plans correct-closed 0.305 to 0.600 (+29.5 pp [+21.5, +37.5]); held-out-style plans 0.267 to
  0.537; edit cost -62 to -72 %; median runtime +18 to +28 %.

## 5. Real plans: historic-plans and historic-v2 (24 to 25 Nov, not promoted)

Scale bars, interior dimensions, sheet splitting, historic room names, exterior spaces, door-gap
bridging.

- **Real, 3 historic plans (agent labels, room IoU, main to branch):** Tafel 71 plan 2 0.00 to
  0.72, plan 3 0.00 to 0.55, villa 0.17 to 0.41, Gundel 0.00 to 0.25. Scale error: Tafel 91 % to
  1.9 %, Gundel 68 % to 5 %, villa 37 % to 50 % (that scale bar has no numbers).
- **Synthetic splits are neutral for this branch by design**, and the protocol had no real-plan
  split, so rule 2 cannot pass. This is the open question about real-plan promotion (section 9).
- Found on the way: an evaluation flaw (a 2-seed baseline must be paired seed by seed). Fixed on
  `eval/seed-pairing`.

## 6. learned-v2: failed (29 Nov)

- Hypothesis: wider train-only styles generalise better to the held-out style. 2 seeds, 6.5 GPU-h.
- **Dev proxies (synthetic) said yes:** hard-proxy end-to-end correct-closed 0.89 / 0.87 to 0.97 /
  0.95.
- **Locked run 1 (Slurm 130703, synthetic) said no: FAIL.** Primary split correct-closed -2.9 pp
  [-4.6, -1.1] for the worse seed; fresh 0.55 to 0.45 (seed 2) and 0.58 to 0.53 (seed 1).
- Lessons: the dev proxies pointed the wrong way, so they cannot predict the held-out style. Wider
  train-only styles did not transfer. (An earlier val smoke was wasted, about 16 CPU-h, because the
  split names were passed comma-joined instead of space-separated.)
- Protocol flaw found: test-ood-swiss p95 runtime is about 193 s for the baseline itself, so the
  absolute 180 s limit failed every candidate there. Fixed on `eval/p95-baseline`: the absolute
  limit applies only where the baseline meets it.

## 7. baseline-v2 (29 Nov): the current state of `main`

- `exp/ood-geometry`: loose wall ends are closed only if that closes a room ring (snap up to 0.40
  m, extension along the wall up to 3.0 m, joins must not bend the wall). An earlier ungated
  version failed rule 3 (room precision -4 pp, wall precision -2 pp) and was replaced.
- **Locked run 1 (Slurm 130739, worse seed, synthetic): PASS. Promoted, `main` = baseline-v2.**
  Held-out-style plans correct-closed 0.537 to 0.630 (+9.3 pp [+6.0, +12.7]), fresh 0.605 to 0.690
  (+8.5 pp), edit cost -12.9 % and -20.7 %, room IoU on CubiCasa5k 0.126 to 0.184, ResPlan 0.626 to
  0.698, Swiss Dwellings 0.557 to 0.634. Runtime unchanged.
- **Still weak:** on the dataset splits (Swiss Dwellings, ResPlan, CubiCasa5k) correct-closed stays
  near 0, because those plans almost never come out fully closed and correct. Whole-storey Swiss
  floors are also open in the ground truth itself, so "closed" there is near 0 by construction.

## 8. Experiments in flight or just finished (29 to 30 Nov)

- **historic-v3** (historic-v2 on baseline-v2): the first gate attempt printed **"PASS" although
  all 16 shard jobs had crashed**. The scorer rejected the branch's new optional field
  (`Room.exterior`) and the merge job never ran, but the wrapper script returned 0. **That was a
  false PASS from an evaluation bug, not a result.** No decision was recorded, no budget used.
  Fixed on `eval/gate-integrity` (PASS only with a completed merge decision and a new log line;
  new optional fields no longer crash scoring).
- **Locked run 1 of 2 for historic-v3 (Slurm 130932, valid): FAIL.** Synthetic: neutral (primary
  correct-closed +0.3 / +0.4 pp, CI includes 0; edit cost +1 %; one seed flags a room-count error
  on fresh). Real (3 plans, agent labels): Tafel 71 room IoU 0.00 to 0.73 and 0.00 to 0.37, Gundel
  0.04 to 0.37, villa 0.07 to 0.07. One locked run is left. **It is not rerun until the founders
  decide how real-plan gains are promoted.**
- **Experiment D, a vision-language model reads the plan** (`exp/vlm-reader`, report
  `VLM_REPORT.md` on that branch; not on `main`; I took these numbers from that report and did not
  re-run them): the reader is Gemma 4 31B through the KISSKI API.
  - Synthetic val-synth, seed 1 (n = 200): correct-closed 0.945 to 0.980, edit cost -31 %.
  - **But the ablations show the VLM did not cause that gain:** the same gain comes from a looser
    closure search driven by OCR room stamps alone; the VLM-specific parts changed nothing
    measurable on synthetic plans.
  - Real, 2 DIN web plans: no correct rooms with or without the reader (0 rooms in most runs; the
    walls are too broken). On one plan with seed 2 the reader's overall size replaced a wrong
    default scale.
    Real, historic villa (local model): rooms 5 to 8, room IoU 0.20 to 0.26; Tafel 71 and Gundel
    unchanged at 0 rooms; one failure found (the main-plan crop dropped all walls on Tafel 71).
  - About 50 s extra latency per plan (median 52 s), which would break the +25 % runtime rule.
  - Conclusion in the report: on real plans the bottleneck is wall detection, not reading. Not
    promoted. Idea, not built: a stamp-guided closure search without any VLM.
- **Evaluation speed:** locked runs took 4 to 5 h on one node. Sharded jobs (one job per split and
  seed, merged afterwards, same plans and code) were proven to give identical numbers to a serial
  run on a small split, then moved to the `pascal,volta,ampere` partitions.

## 9. Sandbox and weights

- A public Streamlit sandbox app (`deploy/streamlit/`) converts an uploaded plan, deletes it right
  after, and downloads the published weights (Hugging Face `kevinantony/kelpod-seg`, licence CC
  BY-NC-SA 4.0 because training data includes CubiCasa5k, listed in `CREDITS.md`), checking their
  sha256 against `kelpod-run.toml`. If that fails it falls back to the classical segmenter.
- The README still asks whether the weights may be published. The weights are already
  downloadable there (the download was checked on 2026-11-30), so that question needs an answer
  from Kevin (section 10).

## 10. Current state in one table

| Item | State |
|---|---|
| `main` | baseline-v2 (promoted 29 Nov). Synthetic, worse of 2 seeds: held-out style 63 %, fresh 69 % correct-closed |
| Real plans | no real-plan test split exists (needs at least 40 pages annotated by people); 5 real plans with agent labels only |
| Pilot expert | no measurement of expert correction time yet |
| Open branches | `exp/historic-v3` (failed run 1 of 2, held), `exp/vlm-reader` (measured, not a candidate), `exp/learned-v2` (failed) |
| GPU used for training so far | 1.01 + 3.51 + 6.5 = about 11 GPU-h (v0, v1 both seeds, v2 both seeds) |

## 11. Open decisions for Kevin

From the README "Questions for you" and `KELPOD_CONTEXT.md`:

1. **How are real-plan improvements promoted?** (a) the founders or the pilot annotate at least 40
   real pages so `test-real` can exist, or (b) allow merging changes that show no regression on
   synthetic plans and improve the real dev plans. `exp/historic-v3` waits on this.
2. **Retire the held-out synthetic test style?** It uses solid walls and cross-hatching, which
   training may not use, yet historic plans are drawn exactly like that. Proposal: define a new
   held-out style and freeze a new test-synth (an eval change, only on an `eval/*` branch with the
   founders' OK).
3. **Weights:** confirm that publishing them (non-commercial note) is OK, since they are already
   downloadable.
4. **Runtime rule:** keep "+25 %", or rely only on "p95 under 180 s"?
5. **Streamlit:** switch the app to deploy from `main` (once).
6. Review the two merged evaluation fixes (run-budget count, absolute p95 limit only where the
   baseline meets it).
7. Data-use and IP terms with the pilot expert; which IFC attributes HottCAD needs for an
   error-free import; how many German plans to annotate and how; build or license the DIN V 18599
   engine for phase 2 (`KELPOD_CONTEXT.md`, open questions).

## 12. Ideas, not results

Nothing below has been built or measured.

- A stamp-guided closure search without any VLM (from experiment D's ablation).
- A per-plan OCR detector scale from measured text height; a text-line detector trained on our plan
  style (from ocr-fast).
- A VLM that checks an overlay of the result; running a VLM call in parallel with segmentation.
- Dropping short free wall stubs; limiting the closure ray by room size; non-axis walls (from
  ood-geometry).
- DWG/DXF and gbXML export; energy estimates and renovation options (roadmap in
  `KELPOD_CONTEXT.md`).
