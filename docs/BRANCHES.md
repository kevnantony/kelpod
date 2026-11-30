# Branch map

_Built from git on 2026-11-30 (CET) against `origin/main` @ `ffff7ac`. Every row was read from
`git branch -r`, `git log` and `git rev-list --left-right --count origin/main...<branch>`; it is a
snapshot, so re-run those commands before relying on a row. "Unique" = commits on the branch that
are not on main. Results and numbers are not repeated here: see `docs/EXPERIMENTS.md`._

## Where to start

**Start from `origin/main`.** It is the current baseline (`baseline-v2`) and the only branch that
moves by rule: promotions under `docs/EVAL_PROTOCOL.md` (`scripts/promotion_check.sh` must pass) and
docs-only status commits. Make your own branch from it (`git switch -c <type>/<name> origin/main`),
ideally in its own worktree.

**`exp/<name>` branches are experiments, not baselines.** Each tried one idea in its own worktree.
Some were promoted and are now part of main (then the branch is just history); the rest failed or
were never gated and must not be used as a starting point, because they are behind main and may
contain code that main deliberately does not have. `eval/<name>` branches fix the evaluation itself;
`docs/<name>` branches hold documents only.

Status words used below: **on main** (fully merged, 0 unique commits) · **promoted** (merged because
it passed the gate; has a `baseline-v*` tag) · **failed / not promoted** (gate or dev result was
negative, unmerged) · **unmerged, still open** (not merged, no final verdict) · **eval-only merged**
(an evaluation fix, merged) · **archive** (old or superseded; kept as a record).

## 1. Main and tags

| Name | Purpose | Status | Last commit |
|---|---|---|---|
| `main` | Current baseline = `baseline-v2`; only promotions and docs/status commits | current baseline | 2026-11-30 |
| tag `baseline-v0` (26cd061) | MVP + eval protocol v1, classical segmenter | on main (ancestor) | 2026-11-24 |
| tag `baseline-v1` (fb9b88c) | Learned segmenter (U-Net ResNet-34, ONNX) becomes default | on main (ancestor) | 2026-11-25 |
| tag `baseline-v2` (7c25cab) | Evidence-gated closing of dangling wall ends (`exp/ood-geometry`) | on main (ancestor) | 2026-11-29 |

## 2. The deployed / working branch

| Name | Purpose | Status | Last commit |
|---|---|---|---|
| `claude/kelpod-mvp-fa1abc` | Branch the Streamlit sandbox deploys from (README asks to switch it to `main` once) and the main agent loop's working branch; currently identical to `main` (0 / 0 commits apart) | on main | 2026-11-30 |

Do not start from it: use `origin/main`.

## 3. Experiments (`exp/*`)

| Name | Purpose | Status | Last commit |
|---|---|---|---|
| `exp/learned-fast` | Whole-page 0.65x ONNX inference for the learned segmenter (= learned-v1 + main) | promoted as `baseline-v1` | 2026-11-25 |
| `exp/ood-geometry` | Close dangling wall ends when evidence supports it | promoted as `baseline-v2` | 2026-11-29 |
| `exp/learned-v1` | U-Net training manifests, scripts, ONNX export (the model behind baseline-v1) | on main (via learned-fast) | 2026-11-24 |
| `exp/sandbox-weights` | Streamlit loads the learned segmenter with published weights | on main | 2026-11-25 |
| `exp/streamlit-fallback` | Streamlit uses learned segmenter if checkpoint resolves, else classical with a note | on main | 2026-11-25 |
| `exp/streamlit-sync` | Keep the Streamlit sandbox in sync with main | on main | 2026-11-24 |
| `exp/collector` | Script to collect real DIN-style plan images | on main | 2026-11-24 |
| `exp/fix-ocr-timing-test` | Make the A3 OCR runtime test robust to shared-node load | on main (test fix) | 2026-11-24 |
| `exp/learned-v2` | Wider training styles for the segmenter (8 unique commits) | failed locked run 1, not promoted (`EXPERIMENTS.md`) | 2026-11-29 |
| `exp/historic-v3` | Historic-plan support on top of baseline-v2 (37 unique, 8 behind main) | failed locked run 1 of 2 (neutral on protocol splits; gains only on real plans); unmerged, still open pending the real-plan promotion decision | 2026-11-30 |
| `exp/historic-v2` | Historic plans (scale bars, sheet splitting, door-gap bridging) on baseline-v1 (28 unique) | unmerged, never gated; helps real plans, neutral on synthetic; superseded by historic-v3 | 2026-11-25 |
| `exp/historic-plans` | First historic-plan work, includes din-web-plans (14 unique) | not gated; superseded by historic-v2 | 2026-11-24 |
| `exp/din-web-v2` | Footprint guard, attach tolerance for DIN web plans (11 unique) | failed (locked run 2 of 2: rule 2); budget used, closed | 2026-11-25 |
| `exp/din-web-plans` | Upscaling low-res web plans, thin double-line walls (5 unique) | failed locked run 1 (rule 3); superseded by din-web-v2 | 2026-11-24 |
| `exp/ocr-chainsum` | Joint decoding of dimension chains (3 unique) | not promoted, not gated (gain below promotion bar) | 2026-11-24 |
| `exp/ocr-fast` | Speed up OCR (1 unique, docs only) | negative result, closed | 2026-11-25 |
| `exp/vlm-reader` | Experiment D: a vision-language model reads the plan (9 unique) | not promoted, not gated; result is in `VLM_REPORT.md` and the `EXPERIMENTS.md` on that branch (not yet on main) | 2026-11-29 |
| `exp/scale-robust` | Robust scale consensus and room-stamp arbitration (2 unique) | **local only** (exists in the main checkout's worktree, not on origin); no result recorded in any docs I could find: status unknown | 2026-11-30 |

Note: `exp/scale-robust` is not on origin (`git ls-remote` shows no such branch); the date is from the
local commit. The worktrees `~/kelpod-runs/scale-A`, `scale-B` and `scale-main` look like its run
checkouts, but I could not confirm that from any document.

## 4. Eval and test fixes (`eval/*`)

All of these have 0 unique commits (all are on main) and are evaluation or test fixes, merged after
the integrity gate.

| Name | Purpose | Status | Last commit |
|---|---|---|---|
| `eval/protocol-v1` | Frozen splits, locked-run harness, TEST_LOG commit after locked runs | eval-only merged | 2026-11-24 |
| `eval/learned-runner` | Evaluation runner for the learned segmenter | eval-only merged | 2026-11-24 |
| `eval/seed-pairing` | Pair candidate seed k with baseline seed k | eval-only merged | 2026-11-25 |
| `eval/test-ood` | Freeze `val-*` and `test-ood-*` splits | eval-only merged | 2026-11-25 |
| `eval/gate-budget-count` | Fix the locked-run budget count | eval-only merged | 2026-11-29 |
| `eval/p95-baseline` | Absolute p95 limit only where the baseline meets it | eval-only merged (README asks Kevin to review) | 2026-11-29 |
| `eval/parallel-locked` | Phases and parallel locked runs; Slurm exclude uses FQDN | eval-only merged | 2026-11-29 |
| `eval/test-workers-cores` | Cap worker count at available cores in a test | eval-only merged | 2026-11-30 |
| `eval/gate-integrity` | No PASS without a merge decision and a TEST_LOG line; tolerant scoring of extra fields | eval-only merged | 2026-11-30 |
| `eval/test-unknown-field` | Unknown-field scoring test uses a name no branch defines | eval-only merged | 2026-11-30 |
| `eval/slurm-partitions` | Locked-eval shards also on volta/ampere partitions (CPU only) | eval-only merged | 2026-11-30 |

## 5. Docs

| Name | Purpose | Status | Last commit |
|---|---|---|---|
| `docs/repo-map` | This file and `CLEANUP_PROPOSAL.md` | unmerged, still open (Kevin reviews) | 2026-11-30 |
| `docs/collaborator-onboarding` | `AGENTS.md`, `docs/PROGRESS.md`, `docs/SETUP.md` for Arsha | local branch in `~/kelpod-wt/onboarding`; not on origin when I checked (`git ls-remote`); unmerged, still open | 2026-11-30 |

## 6. Old experiments

| Name | Purpose | Status | Last commit |
|---|---|---|---|
| `feat/mvp-pipeline-mlx` | The first MVP pipeline (MLX, Mac) | archive: fully on main (0 unique). My clone still lists it, but `git ls-remote` no longer shows it on origin, so it looks already deleted there (stale local ref) | 2026-11-06 |

The experiments in section 3 that failed or were superseded (`din-web-*`, `ocr-*`,
`historic-plans`, `historic-v2`, `learned-v2`) are in practice archive too; they are kept because
their results are recorded in `docs/EXPERIMENTS.md`.

## 7. Autosave snapshots

| Name | Purpose | Status | Last commit |
|---|---|---|---|
| `claude/kelpod-mvp-fa1abc-autosave` | Backup of the working tree pushed by the agent loop (commit message `autosave <timestamp>`) | archive; 1 unique commit, 136 behind main | 2026-11-24 |

Autosave branches are **backups pushed by the loop, not work to use**. Never branch from them,
never merge them. (One detached worktree, `snap-bcd01f1`, looks like a similar snapshot; it is not a
branch.)

## 8. Other

Detached worktrees under `~/kelpod-runs/` (`scale-A`, `scale-B`, `scale-main`) and `~/kelpod-wt/`
(`base-main`, `learned-v2-base`, `snap-bcd01f1`) are not branches: they are checkouts at fixed
commits for runs. They are not on origin.

## How I checked

`git branch -r --sort=-committerdate`, `git tag`, `git worktree list`,
`git branch -r --merged origin/main`, per-branch `git rev-list --left-right --count`, `git log`, and
the sections of `docs/EXPERIMENTS.md`, `docs/HANDOFF.md` and README status. Where a result is
recorded only on another branch (`exp/vlm-reader`) I say so.
