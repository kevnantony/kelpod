"""Re-score existing restyle outputs with the current alignment() (calibration, no GPU).

    uv run python scripts/exp_e/step2_rescore.py runs/exp-e/step2/ipa-s0.75-cn0.6 [...]
"""
import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).parent))
from step2_restyle import alignment  # noqa: E402

SRC = Path.home() / "kelpod-data/train/synth"
for d in map(Path, sys.argv[1:]):
    for p in sorted(list(d.glob("*_img.png")) + list((d / "rejected").glob("*_img.png"))):
        stem = p.name[:-8]
        m = alignment(cv2.imread(str(SRC / f"{stem}_img.png"), 0), cv2.imread(str(p), 0),
                      cv2.imread(str(SRC / f"{stem}_lab.png"), 0))
        print(d.name, stem, json.dumps(m))
