#!/bin/bash
#SBATCH -J vllm-venv -p pascal -c 4 --mem=16G -t 01:00:00 -x pascal-node03.l3s.intra -o /home/kevin.antony/kelpod-runs/vlm-reader/local/logs/venv-%j.out
set -e
V=~/kelpod-runs/vlm-reader/local/venv
uv venv --python 3.12 $V
uv pip install --python $V/bin/python vllm pillow numpy
$V/bin/python -c "import vllm,torch;print(vllm.__version__,torch.__version__,torch.version.cuda)"
