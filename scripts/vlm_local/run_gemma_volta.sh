#!/bin/bash
#SBATCH -J gemma-local-v -p volta --gres=gpu:v100:4 -c 8 --mem=96G -t 01:30:00 -o /home/kevin.antony/kelpod-runs/vlm-reader/local/logs/runv-%j.out
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
export DTYPE=float16 EAGER=1
~/kelpod-runs/vlm-reader/local/venv129/bin/python -I ~/kelpod-wt/vlm-reader/scripts/vlm_local/run_gemma.py
