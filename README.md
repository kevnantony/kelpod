# Kelpod

Turns old German floor-plan scans (*Bestandspläne*: PDF, PNG, JPG, TIFF) into topologically closed
IFC 2x3 / IFC4 models that energy software such as HottCAD can import.

See [KELPOD_CONTEXT.md](KELPOD_CONTEXT.md) for the product and
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the pipeline.
Which branch is what (start from `origin/main`): [docs/BRANCHES.md](docs/BRANCHES.md).

<!-- status:start (kept current by the lead agent; see CLAUDE.md) -->
## Status

_Last updated: 2026-11-30 23:52 CET. Numbers are synthetic unless marked "real"._

**Done**
- `main` = **`baseline-v2`** (29 Nov): the learned segmenter, plus closing of loose wall ends
  where that closes a room. On the held-out synthetic test style, plans closed and correct:
  54 % -> 63 %.
- Diagnosis (aggregates of a locked run): on the held-out style the scale is right (median error
  0.1 %), but floor area is lost in the wall geometry. Area error above 3 % is the only reason for
  failure on 12 % of plans.
- Evaluation fixes:
  - parallel locked runs on pascal, volta and ampere;
  - no PASS without a decision;
  - new result fields no longer crash scoring;
  - diagnostic aggregates in the report.

**Doing now** (Kevin's decisions of 30 Nov)
- `eval/retire-heldout-v1`: retire the held-out test style with solid and cross-hatched walls, so
  training may use them; define and freeze a new held-out style; then re-baseline `main` on it.
- `eval/real-plan-rule`: promotion rule (b):
  - no regression on the synthetic and dataset test splits;
  - better on the 5 real dev plans, with none worse;
  - agent-made labels for now, until test-real has 40 human-checked pages.

  `exp/historic-v3` then gets its last locked run under rule (b).
- `exp/wall-faces`: make wall thickness and face positions independent of line weight, to stop
  the area loss.
- Experiment D (vision-language reader) and experiment E (restore, read, verify) run in their own
  agent jobs.

**Questions for you**
- The absolute runtime limit now applies only where the baseline meets it (Swiss storeys need
  ~193 s). Please confirm.
- Relative tolerances in rule 3 also flag changes on near-zero errors (e.g. exterior length error
  0.0001 -> 0.0002). Keep that, or add an absolute floor? Not changed by the agent.
- May the model weights be published (non-commercial note, CubiCasa5k)? Should Streamlit deploy
  from `main`?
<!-- status:end -->

```bash
uv sync --all-extras
uv run kelpod convert plan.pdf -o model.ifc
uv run pytest
```
