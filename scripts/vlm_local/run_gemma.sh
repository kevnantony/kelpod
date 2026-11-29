#!/bin/bash
#SBATCH -J gemma-local -p ampere --gres=gpu:nvidia_rtx_a6000:2 -c 8 --mem=64G -t 01:00:00 -o /home/kevin.antony/kelpod-runs/vlm-reader/local/logs/run-%j.out
nvidia-smi --query-gpu=name,memory.total --format=csv
~/kelpod-runs/vlm-reader/local/venv129/bin/python -I ~/kelpod-wt/vlm-reader/scripts/vlm_local/run_gemma.py
