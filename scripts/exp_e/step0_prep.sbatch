#!/bin/bash
#SBATCH -J e0-prep
#SBATCH -p pascal,volta,ampere
#SBATCH --exclude=pascal-node03.l3s.intra
#SBATCH -c 1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH -o /home/kevin.antony/kelpod-wt/exp-e/runs/exp-e/step0/logs/prep-%j.out
# Expected: ~155 pages x ~1-2 s clean+render = ~0.1 CPU h.
export PATH="$HOME/.local/bin:$PATH"; export OMP_NUM_THREADS=1
cd /home/kevin.antony/kelpod-wt/exp-e && uv run python scripts/exp_e/step0_prep.py
