#!/bin/bash
#SBATCH -J e0-esrgan
#SBATCH -p ampere,volta
#SBATCH --exclude=pascal-node03.l3s.intra
#SBATCH --gres=gpu:1
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH -o /home/kevin.antony/kelpod-wt/exp-e/runs/exp-e/step0/logs/gpu-%j.out
# usage: sbatch step0_gpu.sbatch MODEL [extra args]; sized from a measured --limit run.
nvidia-smi -L
cd /home/kevin.antony/kelpod-wt/exp-e && ~/kelpod-models/restore/venv/bin/python scripts/exp_e/step0_restore_gpu.py "$@"
