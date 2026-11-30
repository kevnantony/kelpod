# Experiment E: restore, read, verify (branch exp/restore-read-verify)

_Running summary. Started 2026-11-30 (CET). Synthetic unless marked **real**. 5 real plans
(2 DIN web, 3 historic, agent-made labels) are a dev set, not a benchmark. Nothing here is
promoted; promotion only through `docs/EVAL_PROTOCOL.md`._

Rules followed (docs/HANDOFF.md, experiment E): no generated pixels in a model that goes to a user;
a restored image is used only if every wall in it has ink support in the original; dimensions and
room labels are always read from the original.

## Step 0: restoration before segmentation
In progress (`docs/exp-e/step0.md`).

## Step 1: dimensions-first geometry, candidates, per-plan confidence
In progress (`docs/exp-e/step1.md`).

## Step 2: diffusion restyling for training data (never at inference)
In progress (`docs/exp-e/step2.md`). Solid walls wait for the held-out style retirement on main
(not merged as of 2026-11-30).

## Step 3: test-real pre-annotation tooling
Not started.
