#!/bin/bash
#SBATCH -J vllm-venv3 -p pascal -c 4 --mem=16G -t 01:00:00 -x pascal-node03.l3s.intra -o /home/kevin.antony/kelpod-runs/vlm-reader/local/logs/venv3-%j.out
set -e
V=~/kelpod-runs/vlm-reader/local/venv129
uv venv --python 3.12 $V
uv pip install --python $V/bin/python --torch-backend cu129 \
  "https://wheels.vllm.ai/77154ca6116ae34cbfe314beef1016bde9b63989/vllm-0.32.0rc1.dev100%2Bg77154ca61.cu129-cp38-abi3-manylinux_2_28_x86_64.whl" pillow numpy "transformers>=5.5"
uv pip list --python $V/bin/python | grep -iE "^(torch|vllm|transformers) "
