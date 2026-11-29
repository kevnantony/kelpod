# Kelpod

Turns old German floor-plan scans (*Bestandspläne*: PDF, PNG, JPG, TIFF) into topologically closed
IFC 2x3 / IFC4 models that energy software such as HottCAD can import.

See [KELPOD_CONTEXT.md](KELPOD_CONTEXT.md) for the product and
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the pipeline.

<!-- status:start (kept current by the lead agent; see CLAUDE.md) -->
## Status

_Last updated: 2026-11-29 02:10 CET. Kelpod work resumed after the pause (25-28 Nov). Numbers are
synthetic unless marked "real"._

**Done**
- `main` = **`baseline-v1`**: the learned segmenter is the default. On the held-out synthetic test
  splits, plans that come out closed and correct went from 30 % to 60 % (worse of 2 seeds).
- `exp/learned-v2` (segmenter retrained on wider drawing styles, 2 seeds, 6.5 GPU-h), dev proxies
  (synthetic):
  - hard proxy, plans closed and correct: 87-89 % -> 95-97 %;
  - edits per plan: -40 %.
- Historic plans (`exp/historic-v2`, unmerged), real, agent-made labels, room IoU: Tafel 71
  0.00 -> 0.72 / 0.55, Gundel 0.00 -> 0.25, villa 0.17 -> 0.41.

**Doing now**
- Locked promotion run for `exp/learned-v2` (Slurm job 130694, ~5-6 h).

**Next**
- Promote learned-v2 if it passes; otherwise log why.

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
