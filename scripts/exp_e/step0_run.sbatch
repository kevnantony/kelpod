#!/bin/bash
# Array: task = ((method_idx * 2 + seed_idx) * NCH + chunk); METHODS from $E0_METHODS (space-separated).
#SBATCH -J e0-run
#SBATCH -p pascal,volta,ampere
#SBATCH --exclude=pascal-node03.l3s.intra
#SBATCH -c 1
#SBATCH --mem=4G
#SBATCH --time=00:40:00
#SBATCH -o /home/kevin.antony/kelpod-wt/exp-e/runs/exp-e/step0/logs/run-%A_%a.out
# Expected per task: 16 plans x ~6 s + 20 s import = ~2 CPU min. (measured in docs/exp-e/step0.md)
# Submit e.g.: E0_METHODS="raw nlm_unsharp adaptive_close" sbatch --export=ALL --array=0-59 step0_run.sbatch
export PATH="$HOME/.local/bin:$PATH"; export OMP_NUM_THREADS=1
NCH=10
read -ra M <<< "${E0_METHODS:?}"
T=$SLURM_ARRAY_TASK_ID
CH=$((T % NCH)); SI=$(( (T / NCH) % 2 )); MI=$(( T / NCH / 2 ))
cd /home/kevin.antony/kelpod-wt/exp-e && uv run python scripts/exp_e/step0_run.py "${M[$MI]}" $((SI + 1)) --chunk $CH --nchunks $NCH
