#!/bin/bash
# Experiment E step 2: fine-tune the main segmenter (learned-v1 seed N) with diffusion-restyled
# synthetic pages (~/kelpod-data/train/synth_diff, labels unchanged, alignment-filtered) added to
# the learned-v1 mix. Generated images are training data only; the model sees real scans only at
# inference. Resumes from <out>/ckpt.pth on requeue (checkpoint every --eval-every iterations).
#   SEED=1 [MIX=a:0.5,b:0.5] sbatch --export=ALL scripts/exp_e/step2_train.sbatch  (env, not --export=: it splits on commas)
# Sizing: learned-v1 took 1.65-1.86 GPU-h for 40k iterations x batch 16 on an A6000; this is a
# fine-tune of ITERS (default 12k) -> expected ~0.6 GPU-h per seed.
#SBATCH -J expe-train
#SBATCH -p ampere
#SBATCH --gres=gpu:1
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH -o runs/exp-e/step2/slurm-%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}/training"
nvidia-smi --query-gpu=name,memory.total --format=csv
SEED=${SEED:-1}
OUT=${OUT:-$HOME/kelpod-models/kelpod-seg/expe-diff-s$SEED}
export OMP_NUM_THREADS=1 PYTHONPATH=.
uv run python -m kelpod_train.train --out "$OUT" --workers 14 --encoder resnet34 \
    --init "$HOME/kelpod-models/kelpod-seg/v1-s$SEED/best.pth" --seed "$SEED" \
    --iters "${ITERS:-12000}" --batch 16 --lr "${LR:-3e-4}" --eval-every 2000 \
    --mix "${MIX:-synth:0.06,synth_v1:0.2,synth_diff:0.25,swiss:0.04,swiss_v1:0.15,resplan:0.03,resplan_v1:0.12,cubicasa:0.15}" \
    --val synth,synth_v1,swiss,swiss_v1,cubicasa
uv run python -m kelpod_train.export_onnx "$OUT"
