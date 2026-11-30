#!/bin/bash
# Same as run_gemma.sh on ONE RTX A6000 (48 GB): weights quantised to fp8 on load (~31 GB; Marlin
# W8A16 kernels on Ampere), because a single A6000 was free while the 2-GPU job waited ~5 h.
# Expected: ~10 min load + 6 generations x ~1-2 min, i.e. ~0.3-0.5 GPU-h.
#SBATCH -J gemma-local-fp8 -p ampere --gres=gpu:nvidia_rtx_a6000:1 -c 8 --mem=64G -t 01:00:00 -o /home/kevin.antony/kelpod-runs/vlm-reader/local/logs/run-fp8-%j.out
nvidia-smi --query-gpu=name,memory.total --format=csv
VLLM_USE_FLASHINFER_SAMPLER=0 CUDA_HOME=/home/kevin.antony/kelpod-runs/vlm-reader/local/venv129/lib/python3.12/site-packages/nvidia/cuda_nvcc QUANT=fp8 MAXLEN=10240 ~/kelpod-runs/vlm-reader/local/venv129/bin/python -I ~/kelpod-wt/vlm-reader/scripts/vlm_local/run_gemma.py
