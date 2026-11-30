# Cleanup proposal

**Everything here is a proposal. Nothing has been executed; nothing was deleted, moved or pushed to
fix it. Kevin decides.** Written 2026-11-30 (CET) from git state at `origin/main` @ `ffff7ac`; see
`docs/BRANCHES.md` for the full branch table. Verify each point with git before acting, the loop is
still moving branches.

Rule I followed: an unmerged experiment whose results are recorded in `docs/EXPERIMENTS.md` is never
proposed for deletion. "Archive by tag" means `git tag archive/<name> <branch>` and push the tag
first, so the commits stay reachable; only then could a branch be removed, and that is Kevin's call.

## A. Branches

| Branch | Evidence | Proposal |
|---|---|---|
| `claude/kelpod-mvp-fa1abc-autosave` | Name and message `autosave 2026-11-24T12:14:24`; 1 unique commit (30 files), 136 behind main; no doc refers to it; the loop's backup, last touched 2026-11-24 | **Archive by tag, then delete** (low risk, but confirm with Kevin that the 1 unique commit holds nothing wanted; I did not inspect its contents beyond the file count) |
| `feat/mvp-pipeline-mlx` | 0 unique commits (fully on main). `git ls-remote` shows it is already gone from origin; my clone has only a stale tracking ref | **Nothing to do on origin**; `git fetch --prune` drops the stale ref locally |
| `exp/learned-v1`, `exp/learned-fast`, `exp/ood-geometry`, `exp/sandbox-weights`, `exp/streamlit-fallback`, `exp/streamlit-sync`, `exp/collector`, `exp/fix-ocr-timing-test` | All 0 unique commits (`git branch -r --merged origin/main`); promoted or fully merged | **Keep** for now (cost is zero, and the promoted ones are named in `EXPERIMENTS.md`). If branch clutter matters: tag `baseline-v1`/`v2` already point at the work, so deleting the merged ones would lose nothing; low priority |
| `eval/*` (11 branches) | All 0 unique commits, all merged | **Keep** or delete after merge, Kevin's choice; no information is lost either way. Their names are quoted in the README and `EXPERIMENTS.md`, so I would keep them |
| `exp/din-web-plans`, `exp/din-web-v2`, `exp/ocr-chainsum`, `exp/ocr-fast`, `exp/historic-plans`, `exp/historic-v2`, `exp/learned-v2`, `exp/historic-v3`, `exp/vlm-reader` | Unmerged, results recorded (`EXPERIMENTS.md`; for `vlm-reader` in its own `VLM_REPORT.md` and the `EXPERIMENTS.md` on that branch) | **Keep** (rule above). Optional: tag the closed/failed ones (`din-web-*`, `ocr-*`, `learned-v2`, `historic-plans`) as `archive/<name>` so they can later be hidden |
| `exp/vlm-reader` (extra) | Its experiment section is not on main's `EXPERIMENTS.md` | **Keep**; consider copying the section to main in a docs commit so the record does not live only on a side branch (idea) |
| `exp/scale-robust` | Local only, 2 unique commits, no mention in any doc or `EXPERIMENTS.md`; could be lost with one machine | **Keep, and push it** (or tag) before anything else; I cannot say whether it holds a result |
| `docs/collaborator-onboarding` | Local only when checked, unmerged | **Keep** |
| `claude/kelpod-mvp-fa1abc` | Identical to main, but it is what the Streamlit sandbox deploys from | **Keep** until the deploy is switched to `main` (README question) |

## B. Files on main

| Path | Evidence | Proposal |
|---|---|---|
| `CLAUDE.md` first bullets | Says only `presentation/` and `KELPOD_CONTEXT.md` belong to the current product and the rest is leftover from an abandoned idea. The README, `docs/HANDOFF.md` and all experiments clearly use `src/kelpod`, `eval/`, `scripts/`, `deploy/streamlit`. The sentence looks outdated | **Fix the wording** (Kevin or the main agent; I did not touch CLAUDE.md). It would mislead Arsha's agent into ignoring the actual code |
| `deploy/hf-space/` | Hugging Face Space deploy (Dockerfile, app.py, deploy.sh); last touched 2026-11-24, only referenced by itself; `deploy/streamlit` is the one in the README and HANDOFF | **Unknown**: ask Kevin whether the HF Space is still live. If not, archive by tag then delete |
| `docs/MVP_REPORT.md` | Milestone-1 report dated 2026-11-24, synthetic numbers of baseline-v0, superseded by later experiments; still linked from HANDOFF | **Keep**, add a "historical" line at the top |
| `docs/AGENT_BRIEFS.md`, `docs/research/*` | Briefs for the first parallel-subagent round (2026-11-23); still referenced by `scripts/agent-loop.sh`, `training/README.md` | **Keep** (referenced by scripts) |
| `docs/results/closurefix_*.md`, `benchmark_synth10_degrade05.*` | Early result tables (2026-11-24), referenced only from HANDOFF/MVP_REPORT/V2_RESEARCH | **Keep** as history |
| `dev/diag*.py`, `dev/agg.py` | Dev scripts; `dev/` is referenced by `scripts/*.sh`, `eval/README.md`, `EXPERIMENTS.md` and was touched 2026-11-29 | **Keep**; the numbered `diag2..5.py` names are unclear, I did not check which are still used |
| `last-repomap-run.log` (untracked, my worktree) | Log of this agent job, not committed | Not committed. Adding `*.log` or this name to `.gitignore` is an idea; the loop's other worktrees may have similar logs |

## C. Not determined

- Whether the HF Space is deployed anywhere.
- What `exp/scale-robust` found; whether `~/kelpod-runs/scale-*` and the detached `~/kelpod-wt/*`
  worktrees (`base-main`, `learned-v2-base`, `snap-bcd01f1`) are still needed by a running job.
- Contents of the one commit on the autosave branch.
