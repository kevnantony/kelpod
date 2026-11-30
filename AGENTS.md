# AGENTS.md: rules for anyone who contributes to Kelpod

This file is for every coding agent and every human who changes this repo. `CLAUDE.md` holds the
same rules for Claude Code; if the two ever disagree, `CLAUDE.md` wins and this file is a bug.

## What this repo is

Kelpod turns old German floor plans (scanned *Bestandspläne*) into closed IFC building models that
energy software such as HottCAD can import. The repo is the **open-source, educational version**
of the project (a university course project). The paid version is built separately.

**What is current:**

| Path | What it is |
|---|---|
| `presentation/` and `KELPOD_CONTEXT.md` | the current product story: slides and the one-page context |
| `src/kelpod/` | the pipeline: clean, segment, OCR, geometry, export (`kelpod convert`) |
| `deploy/streamlit/` | the public sandbox app (Streamlit) |
| `docs/` | architecture, evaluation protocol, experiment log, hand-over notes, progress, setup |
| `eval/`, `scripts/locked_eval*.py`, `scripts/promotion_check.sh` | the evaluation (protected, see below) |
| `training/` | training code for the learned segmenter |

Anything else in the repo is left over from an abandoned idea. Do not build on it.

## Read these first, in this order

1. `KELPOD_CONTEXT.md`: what Kelpod is, the pipeline, strategy, pilot, course requirements.
2. `CLAUDE.md`: the binding rules (this file is the plain-language version).
3. `docs/HANDOFF.md`: what is in flight right now and what the next steps are.
4. `docs/EVAL_PROTOCOL.md`: how we decide that a change is better. Read it before you change any
   pipeline code.
5. `docs/SETUP.md` to get running, `docs/PROGRESS.md` for what has happened so far.

## Branch rules

- `main` is the current baseline. It changes **only** by *promotion*: a candidate passes
  `scripts/promotion_check.sh` (integrity checks plus the locked evaluation, rules in
  `docs/EVAL_PROTOCOL.md` §4). The only other commits allowed on `main` are docs-only status
  commits.
- Every experiment lives on its own branch `exp/<name>`, cut from `main`, in its **own git
  worktree**: `git worktree add ~/kelpod-wt/<name> -b exp/<name> origin/main`. Parallel
  experiments never share a working tree.
- Select and debug with dev and val data only. The locked test splits are looked at in aggregate,
  through `promotion_check.sh`, never plan by plan.
- A branch gets at most two locked runs. After that it needs a new idea on a new branch.
- Changes to the evaluation itself go on `eval/<name>` branches, with no pipeline or model change
  in the same branch.
- **Never weaken, bypass or game the evaluation.** Do not edit the protected paths (listed in
  `docs/EVAL_PROTOCOL.md` §6) on an experiment branch, do not tune on test data, do not lower a
  threshold to make a result pass. If you think the evaluation is wrong, say so, and fix it on an
  `eval/*` branch with the old and the new number side by side.
- Docs branches such as `docs/<name>` are fine for documentation. Never open a PR or merge
  without asking the founders first.
- Ask before publishing anything outside this repo (weights, data, slides, posts).

## Cluster rules (Slurm)

- Every job must be explainable. Before you submit one, add a short entry to
  `docs/EXPERIMENTS.md`: the reason, the request (CPUs, GPUs, memory, time limit) and why that
  size, the expected CPU or GPU hours. After the job, add the measured hours.
- Size the request from measurements (a small trial run), not from a guess. Checkpoint long runs.
- Using the whole cluster is allowed when it gets results faster, as long as
  `docs/EXPERIMENTS.md` says why.
- **Never hold a job that waits or polls for input.** Submit it when its input exists. Cancel any
  job that has been idle for more than 30 minutes.
- Keep the agent job itself small. Heavy evaluation and training run as their own jobs.
- Do not run heavy work on the login node.
- `/tmp` is local to each node and is not shared between Slurm nodes. Put anything that more than
  one job or node must see under your home directory or another shared path.

## README status block

`README.md` has a `## Status` block between the `status:start` and `status:end` markers. Keep it
current: **Done**, **Doing now**, **Next**, and a "Last updated" line (date, time, CET). Update it
about once an hour while you work, and commit it with the work. Short plain bullets, measured
numbers only, each marked synthetic or real.

## Commits

Commit and push about once an hour, not after every small change. Do not commit files you did not
mean to (logs, `.env`, scratch output).

## Licences and credits

This public repo may use any open-source code, model or dataset, including GPL/AGPL code and
non-commercial datasets such as CubiCasa5k, **if you follow its terms and add it to `CREDITS.md`**
with its licence and a link. The paid version is built separately, so "not commercially usable" is
not a reason to reject a tool here.

## Honesty about results

- Never present a target as a result. Mark an idea that is not built as an idea.
- Every number states whether it is **real** (real scans) or **synthetic** (generated or
  re-rendered plans) and where it comes from (`docs/EXPERIMENTS.md`, `eval/TEST_LOG.md`, a log).
  If you cannot source a number, leave it out.
- Report failures and negative results. They go into `docs/EXPERIMENTS.md` like successes.

## Privacy and secrets

- **Keep the pilot customer's name out of this public repo**: code, docs, commit messages, branch
  names, test data names, everything.
- **No keys, tokens or passwords in any file or commit.** Secrets live in environment variables
  only. If you find one in the repo or its history, tell the founders at once.
- Plans that users upload are private. Do not send a user's plan to an external API (a hosted
  model, an OCR service) without that user's consent. Uploaded files in the sandbox are deleted
  right after conversion; keep it that way.
- Real plans and their labels stay outside git.

## How Arsha contributes (checklist)

1. Read the five documents listed above.
2. Set up the repo with `docs/SETUP.md` and run the tests and one sample conversion.
3. Make your own branch from `main` (`git switch -c docs/<what>` for docs; use a worktree and
   `exp/<name>` for experiments). Never commit on `main`.
4. Before any experiment, write the hypothesis and the planned compute in `docs/EXPERIMENTS.md`.
5. Check your numbers against their sources and mark each one real or synthetic.
6. If you add a library, model or dataset, add it to `CREDITS.md` in the same commit.
7. Check that no secret and no pilot-customer name is in your diff (`git diff` before commit).
8. Update the `## Status` block in `README.md` if you worked on something that matters for it.
9. Push your branch and tell Kevin. He reviews; nothing goes to `main` without him.
10. Questions and disagreements go into "Notes from Arsha" below, or to Kevin directly.

## Notes from Arsha

<!-- Arsha: write here what is unclear, what you would change, and what you need. -->
