#!/bin/bash
# Experiment E step 2: diffusion restyle of synthetic training pages (training data only).
# Sizing: probe first (N=20, measured s/page), then an array sized from it. See docs/exp-e/step2.md.
#   sbatch --export=ALL,N=20,START=0,OUT=runs/exp-e/step2/probe,EXTRA=--keep-rejected scripts/exp_e/step2_restyle.sbatch
#SBATCH -J expe-restyle
#SBATCH -p ampere,volta
#SBATCH --exclude=pascal-node03.l3s.intra
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH --time=00:50:00
#SBATCH -o runs/exp-e/step2/slurm-%x-%A_%a.out
cd "${SLURM_SUBMIT_DIR}"
export HF_HOME=~/kelpod-models/diffusion/hf HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
START=$(( ${START:-0} + ${SLURM_ARRAY_TASK_ID:-0} * ${N:-20} ))
~/kelpod-runs/exp-e/venv-diff/bin/python scripts/exp_e/step2_restyle.py --src "${SRC:-$HOME/kelpod-data/train/synth}" \
  --out "${OUT:-runs/exp-e/step2/gen}" --start $START --n ${N:-20} $EXTRA
