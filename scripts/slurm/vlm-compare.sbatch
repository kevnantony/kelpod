#!/bin/bash
# Experiment D: pipeline main vs. VLM-constrained geometry on val-synth + the 2 DIN web plans.
# VLM answers must be prefetched first (scripts/vlm_compare.py --prefetch, agent node); this job
# runs offline from the cache, so it never waits on the API.
# Sizing (measured 2026-11-29): ~10-25 s per plan-side on 1 core, 2 sides x 202 plans = 404
# runs ~ 1.5-2.5 CPU-h; 32 workers -> ~5 min wall. 2 GB per worker.
#   sbatch --export=ALL,PROMPT=v2,TAG=x scripts/slurm/vlm-compare.sbatch
# Ablations (vlm side only, main rows merged from a full run):
#   sbatch --export=ALL,TAG=no-dims,SIDES=vlm,MERGE_MAIN=runs/vlm/compare-all.json,\
#     KELPOD_VLM_PARTS=crop,scale,stamps,exterior,search scripts/slurm/vlm-compare.sbatch
#SBATCH -J vlm-compare
#SBATCH -p ampere
#SBATCH --exclude=pascal-node03.l3s.intra
#SBATCH -c 32
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH -o runs/vlm/slurm-%x-%j.out
cd "${SLURM_SUBMIT_DIR}"
ARGS=(--run --synth "${NSYNTH:-200}" --din --workers "${SLURM_CPUS_PER_TASK:-32}" --prompt "${PROMPT:-v2}" --tag "${TAG:-run}")
[ -n "$VARIANT" ] && ARGS+=(--variant "$VARIANT")
[ -n "$SIDES" ] && ARGS+=(--sides $SIDES)
[ -n "$MERGE_MAIN" ] && ARGS+=(--merge-main "$MERGE_MAIN")
uv run python scripts/vlm_compare.py "${ARGS[@]}"
