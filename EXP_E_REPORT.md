# Experiment E: restore, read, verify (branch exp/restore-read-verify)

_Running summary. Started 2026-11-30 (CET). Synthetic unless marked **real**. 5 real plans
(2 DIN web, 3 historic, agent-made labels) are a dev set, not a benchmark. Nothing here is
promoted; promotion only through `docs/EVAL_PROTOCOL.md`._

Rules followed (docs/HANDOFF.md, experiment E): no generated pixels in a model that goes to a user;
a restored image is used only if every wall in it has ink support in the original; dimensions and
room labels are always read from the original.

## Step 0: restoration before segmentation (measured; details `docs/exp-e/step0.md`)

- **Tried:** two classical restorers (`nlm_unsharp`: non-local means + unsharp; `adaptive_close`:
  adaptive threshold + closing) and Real-ESRGAN `x4plus_anime_6B` / `x4plus` (BSD-3), applied to
  the cleaned page; only the segmenter sees the restored page, OCR / dimensions / scale / geometry
  read the original. Ink-support check: share of each found wall's centreline within 3 px of
  original ink (flag a wall < 0.5, a plan < 0.8). Flag `restore=` / `KELPOD_RESTORE*`, default off.
- **Real (5 plans, 2 seeds, agent labels on 3): no "0 rooms -> some rooms".**
  - Tafel 71: 0 rooms with every method. Gundel: 1 / 0 rooms with every method. Positionsplan:
    0 rooms, except `nlm_unsharp` seed 1 with 1 room (seed 2: 0). efh (11 stamped rooms): raw 1 / 1 room;
    `adaptive_close` 3 / 4, the others 1-2 (no labels, so unknown whether these are real rooms).
  - villa-garten-vorhof (the only plan where rooms are found at all): raw 11 / 9 rooms of 19;
    Real-ESRGAN x4plus 13 / 13, room IoU at oracle scale 0.41 / 0.29 -> 0.51 / 0.42. One plan,
    within seed noise: a lead, not a result. `adaptive_close` makes it worse (6 / 1 rooms) and has
    the lowest ink support (down to 0.52 on Tafel 71 vs 0.98 raw), so it would fail the rule.
  - The classical `nlm_unsharp` does as well as the networks: no network gain shown.
  - Raw walls on Positionsplan and Gundel already have absolute support 0.5-0.8, so the rule is
    better gated on restored-minus-raw support than on an absolute threshold.
- **Synthetic (val-synth, 150 plans, paired, 2 seeds):** correct-closed -0.013 to +0.014, room IoU
  within 0.003; bootstrap 95 % intervals include 0 except edit cost anime_6B seed 2 (-0.10).
  No regression, no gain.
- **Compute:** ~15 CPU-h and ~0.4 GPU-h (first CPU array ran 3x over its estimate: sized from one
  small real plan, synthetic pages take ~29 s).
- **Conclusion:** the real-plan failures are not a pixel-quality problem a restorer fixes; the
  segmenter misses the historic wall style itself. This supports step 2 (training data) over
  inference-time restoration.

## Step 1: dimensions-first geometry, candidates, per-plan confidence
In progress (`docs/exp-e/step1.md`).

## Step 2: diffusion restyling for training data (never at inference)
In progress (`docs/exp-e/step2.md`). Solid walls wait for the held-out style retirement on main
(not merged as of 2026-11-30).

## Step 3: test-real pre-annotation tooling
Not started.
