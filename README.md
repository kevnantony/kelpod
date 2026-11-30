# Kelpod

Turns old German floor-plan scans (*Bestandspläne*: PDF, PNG, JPG, TIFF) into topologically closed
IFC 2x3 / IFC4 models that energy software such as HottCAD can import.

See [KELPOD_CONTEXT.md](KELPOD_CONTEXT.md) for the product and
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the pipeline.

<!-- status:start (kept current by the lead agent; see CLAUDE.md) -->
## Status

_Last updated: 2026-11-30 08:45 CET. Numbers are synthetic unless marked "real"._

**Done**
- **`baseline-v2` on `main` (29 Nov):** loose wall ends are now closed when that closes a room.
  Locked run on held-out splits, worse of 2 seeds:
  - plans closed and correct: held-out style 54 % -> 63 %, fresh plans 61 % -> 69 %;
  - expert edits per plan: -13 to -21 %;
  - room IoU on Swiss Dwellings / ResPlan / CubiCasa5k: +0.06 to +0.08.

  Plans from those three datasets still almost never come out fully closed and correct.
- `baseline-v1` (25 Nov): the learned segmenter became the default (30 % -> 60 % on held-out
  synthetic plans).
- `exp/learned-v2` (wider training styles): failed its locked run, not promoted.
- Evaluation fixes: run-budget count; the absolute runtime limit applies only where the baseline
  meets it (please review).

**Doing now**
- Fixing two evaluation bugs found while gating `exp/historic-v3` (historic plans on top of
  baseline-v2):
  - the parallel gate printed "PASS" although no decision had been made;
  - the scorer crashed on a new optional field in the candidate's results.

  That result is invalid; nothing was merged. Real dev, 3 historic plans: Tafel 71 room IoU
  0.00 -> 0.73 / 0.37, Gundel 0.04 -> 0.37 (real, agent labels).
- Experiment D (vision-language reader) runs in its own agent job.

**Questions for you**
- **How should real-plan improvements be promoted?** `exp/historic-v2` clearly helps your real
  plans and is neutral on synthetic plans. The protocol only rewards gains on test splits, and there
  is no real-plan test split yet; it needs at least 40 pages annotated by people. Options:
  - (a) you or the pilot annotate real pages, so test-real can exist;
  - (b) allow merging changes that pass "no regression" on synthetic plans and improve the real dev
    plans.

  Until you decide, the branch stays unmerged.
- **Conflict between the protocol and historic plans.** The held-out synthetic test style uses solid
  (poché) walls and cross-hatching, so training may never use them. Your historic plans are drawn
  exactly like that, so the learned segmenter is forbidden from learning the style it needs most.
  Proposal: retire that test style (EVAL_PROTOCOL §7 allows rotating held-out sets), define a new
  held-out style (e.g. other fonts and damage profiles), freeze a new test-synth, and allow solid
  walls in training. That is an eval change: I would do it on an `eval/*` branch only with your OK.
- May the model weights (98 MB) be published (GitHub release / Hugging Face, non-commercial note
  because of CubiCasa5k)? Then the sandbox gets the learned segmenter.
- The +25 % runtime rule: keep it, or rely only on "p95 under 180 s"?
- Switch the Streamlit app to deploy from `main` (once).
<!-- status:end -->

```bash
uv sync --all-extras
uv run kelpod convert plan.pdf -o model.ifc
uv run pytest
```
