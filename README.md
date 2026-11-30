# Kelpod

Turns old German floor-plan scans (*Bestandspläne*: PDF, PNG, JPG, TIFF) into topologically closed
IFC 2x3 / IFC4 models that energy software such as HottCAD can import.

See [KELPOD_CONTEXT.md](KELPOD_CONTEXT.md) for the product and
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the pipeline.
Which branch is what (start from `origin/main`): [docs/BRANCHES.md](docs/BRANCHES.md).

<!-- status:start (kept current by the lead agent; see CLAUDE.md) -->
## Status

_Last updated: 2026-11-30 16:05 CET. Numbers are synthetic unless marked "real"._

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
- Collaborator docs on branch `docs/collaborator-onboarding` (not merged; for Kevin to review):
  `AGENTS.md` (contribution rules), `docs/PROGRESS.md` (what has been done, with real or synthetic
  labels) and `docs/SETUP.md`. Every command in SETUP.md was run from a fresh clone; the
  non-slow tests passed there (384 passed, 1 skipped).

**Doing now**
- `exp/historic-v3` (historic plans on top of baseline-v2) **failed** its valid locked run.
  - It is neutral on the synthetic and dataset test splits (+0.3 pp, within noise).
  - Its gains are on your real historic plans (real, agent labels): Tafel 71 room IoU 0.00 -> 0.73
    and 0.00 -> 0.37, Gundel 0.04 -> 0.37.
  - The protocol cannot see real plans yet, so it stays unmerged. **This is now the main
    blocker:** see the first question below.
- Evaluation fixes merged today:
  - the gate can no longer report PASS without a decision;
  - new optional result fields no longer crash scoring;
  - evaluation shards now also run on the volta and ampere CPUs.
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
