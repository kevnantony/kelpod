#!/bin/bash
#SBATCH -J vllm-venv2 -p pascal -c 4 --mem=16G -t 01:00:00 -x pascal-node03.l3s.intra -o /home/kevin.antony/kelpod-runs/vlm-reader/local/logs/venv2-%j.out
set -e
V=~/kelpod-runs/vlm-reader/local/venv128
uv venv --python 3.12 $V
uv pip install --python $V/bin/python --torch-backend cu128 vllm pillow numpy
uv pip list --python $V/bin/python | grep -iE "^(torch|vllm) "
