"""Experiment E step 2: score a fine-tuned segmenter with step 0's runner (raw images only, no
restoration), so the numbers are directly comparable with step 0's raw rows (main v1 checkpoints).

    uv run python scripts/exp_e/step2_eval.py CKPT.onnx TAG --chunk I --nchunks N
Writes runs/exp-e/step2/results/<TAG>_c<I>.jsonl (5 real plans + 150 val-synth plans).
"""
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import step0_common as C  # noqa: E402

ckpt, tag, rest = sys.argv[1], sys.argv[2], sys.argv[3:]
C.SEEDS[99] = ckpt  # pseudo-seed slot for this checkpoint
out = HERE.parents[1] / "runs/exp-e/step2/results"
out.mkdir(parents=True, exist_ok=True)
chunk = rest[rest.index("--chunk") + 1] if "--chunk" in rest else "0"
sys.argv = ["step0_run.py", "raw", "99", *rest, "--out", str(out / f"{tag}_c{chunk}.jsonl")]
runpy.run_path(str(HERE / "step0_run.py"), run_name="__main__")
