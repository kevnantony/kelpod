#!/bin/bash
# Experiment E step 2: pipeline on 5 real plans + 150 val-synth with a fine-tuned checkpoint.
# CPU only. Sizing (step 0 measurement, ~10-25 s per plan on 1 core): 155 plans ~0.7 CPU-h per
# checkpoint; array of 10 chunks x 2 CPU.
#   CKPT=~/kelpod-models/kelpod-seg/expe-diff-s1/model.onnx TAG=diff-s1 sbatch --export=ALL --array=0-9 scripts/exp_e/step2_eval.sbatch
#SBATCH -J expe-eval2
#SBATCH -p pascal,volta,ampere
#SBATCH --exclude=pascal-node03.l3s.intra
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH -o runs/exp-e/step2/slurm-%x-%A_%a.out
cd "${SLURM_SUBMIT_DIR}"
export OMP_NUM_THREADS=2
uv run python scripts/exp_e/step2_eval.py "$CKPT" "$TAG" --chunk ${SLURM_ARRAY_TASK_ID:-0} --nchunks ${NCHUNKS:-10}
