# Experiment D: a vision-language model reads the plan (exp/vlm-reader)

_Status: measured on 2026-11-29 (CET). Not promoted. Details and all numbers: `docs/EXPERIMENTS.md`,
section "vlm-reader"._

## What was built

- `src/kelpod/vlm/`. The client calls Gemma 4 31B (`gemma-4-31b-it`) through the KISSKI Chat AI
  API. It caches every answer on disk, keyed by model, prompt and image, and it enforces the key
  limits (10 per 10 s, 400 per hour, 800 per day, waits on 429). Two prompts produce JSON with:
  - the drawings on the sheet;
  - the overall width and depth;
  - room stamps (name, stamped area, rough position) and exterior spaces;
  - every dimension value, plus dimension chains in prompt v2.
  The image is sent at native resolution, at 2x, or as 2x2 tiles.
- The reading is wired into the geometry step behind a flag (`KELPOD_VLM=1` or
  `convert(vlm=True)`; off by default, so main's behaviour is unchanged). The VLM only reads; the
  CV pipeline still does the geometry. What the reading is used for:
  - crop to the main plan when a sheet holds several drawings;
  - drop OCR dimension labels whose value the VLM did not read anywhere;
  - scale from the overall size, only if both extents agree with the CV walls;
  - add or correct room stamps;
  - drop closed areas labelled only as exterior;
  - a closure search: up to 24 looser gap and junction tolerances, keeping the variant that closes
    the most stamped rooms.
- `scripts/vlm_reader_eval.py` scores the reading alone. `scripts/vlm_compare.py` runs the full
  pipeline per plan, main versus VLM. It uses the `locked_eval` harness, and the Slurm jobs run
  offline from the cache.

## Results (measured; synthetic unless marked real)

val-synth rows: paired by plan; plans where either side was killed by the node (SIGBUS, exit -7,
1-2 per job, on both sides, transient) are excluded from both sides.

| | main | VLM reader |
|---|---|---|
| val-synth, seed 1 (n = 200): correct-closed | 0.945 | **0.980** (7 plans better, 0 worse) |
| val-synth, seed 1: edit cost | 0.780 | **0.535** (-31 %) |
| val-synth, seed 1: room IoU | 0.972 | 0.980 |
| val-synth, seed 2 (n = 199): correct-closed | 0.920 | **0.950** (6 better, 0 worse) |
| val-synth, seed 2: edit cost | 0.894 | 0.709 (-21 %) |
| ablation: closure search with OCR stamps only, no VLM content (seed 1, n = 198) | 0.944 | 0.980, edit cost -31 % |
| ablation: VLM constraints without the search (seed 1) | 0.945 | 0.945 (no change) |
| **real** DIN web plan efh (550 px) | s1: 0 rooms; s2: 1 unnamed room, footprint 5.8 x 6.4 m (1:100 guess, wrong) | s1: 0 rooms; s2: 0 rooms, but scale from the VLM, footprint 13.7 x 12.7 m |
| **real** DIN web plan Positionsplan | 0 rooms, scale right | 0 rooms, scale right |
| **real** historic villa (local model) | 5 rooms, 3 named, room IoU 0.20 | 8 rooms, 7 named, room IoU 0.26 |
| **real** historic Tafel 71 / Gundel (local model) | 0 / 0 rooms | 0 / 0 rooms |
| added time per plan (API, real) | - | median 52 s, p95 72 s (one request) |

- **The reading is excellent on synthetic plans** (200 plans, prompt v2, native resolution):
  - overall size within 1 % on 200/200;
  - room names and stamped areas 100 % right;
  - dimension values: recall 0.86, precision 0.97.
- **The reading is good but not perfect on the 2 real DIN plans** (checked against labels the
  agent made by eye):
  - Positionsplan: overall 10.50 x 14.70 m exact; dimension recall 0.88 with prompt v2 (0.58 with
    v1).
  - efh: 8 of 11 room names; some stamped areas misread.
  - 2x upscaling did not help. Tiles raise dimension recall (0.97) but halve precision.
- **The synthetic gain does not need the VLM.** The ablations show:
  - all 7 extra closed plans come from the closure search (wider junction snapping);
  - driven by OCR room stamps alone, the search gives the same gain;
  - the VLM-specific parts (dimension filter, added stamps, crop, scale, exterior) change nothing
    measurable on synthetic plans, where OCR already reads well.
  The useful by-product is therefore a cheap, geometry-only **stamp-guided closure search**. It is
  worth its own branch: no API and no latency.
- **The 2 real DIN plans do not improve.** On both of them the segmenter's walls are too broken: main
  closes 0 rooms, and no constraint from the reading can close walls that are not there. The
  reading itself was mostly right, so the bottleneck on real plans is wall detection, not reading.
  - The one effect on them: with seed 2 on efh, the VLM's overall size replaced a wrong 1:100
    default scale (footprint 13.7 x 12.7 m, against the VLM's 13.80 x 13.69 m, instead of
    5.8 x 6.4 m). The plan still has 0 rooms.
- **Historic plans (3, private, real; local Gemma 4 31B in fp8 on one A6000, nothing sent out;
  agent labels):**
  - villa: rooms 5 -> 8 (of 19), named 3 -> 7, room IoU 0.20 -> 0.26. The VLM stamps (OCR read
    only 3) let the closure search close more rooms. This is the one real plan where the VLM
    content helps.
  - Tafel 71: still 0 rooms. The VLM found the 9 drawings, but its rough main-plan box made the
    crop drop all wall pieces, a failure that needs a guard.
  - Gundel: no change (0 rooms).
  - Scale errors (-37 / -91 / -68 %) are unchanged: the scale bars have no numbers, and the VLM did
    not infer the scale either.
- **Cost and runtime.** One API request per plan, free on the academic KISSKI service. It adds
  about 50 s of latency per plan, which breaks the +25 % runtime rule of the protocol unless the
  request runs in parallel with segmentation and OCR (not built). Pipeline runtimes without the
  API call are unchanged (seed 2: +0.1 s).

## Not done / open

- **Fix before reuse:** guard the main-plan crop (it dropped all walls on Tafel 71).
- **Ideas, not built:**
  - the VLM checks an overlay of the result and lists errors;
  - VLM chains used directly as fit constraints (needs chain-to-wall association);
  - running the API call concurrently with segmentation and OCR.
- Suggested next step: `exp/stamp-closure-search` (the search triggered by OCR stamps, no VLM),
  then the protocol. The VLM stamps are worth keeping as an optional extra source where OCR
  misses stamps (villa).
- **Caveats:**
  - 5 real plans (2 DIN web, 3 historic) are not a benchmark. One of them improved (villa), one got
    a better scale (efh, seed 2), and one exposed a crop failure (Tafel 71).
  - The historic readings come from fp8 weights on a local GPU, not from the bf16 API model.
  - The agent-made references are not ground truth: the efh total dimensions are illegible at
    550 px.
  - Promotion would need the protocol's locked run; this branch is a measured experiment, not a
    candidate yet.
