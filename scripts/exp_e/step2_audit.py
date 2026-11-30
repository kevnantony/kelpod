"""Audit sheet for restyled pages: source | restyled with label outlines (wall red, door green,
window blue). Writes runs/exp-e/step2/audit_<k>.png, 4 pages per sheet, central crops.

    uv run python scripts/exp_e/step2_audit.py --n 12 --seed 0
"""
import argparse
import random
from pathlib import Path

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--gen", type=Path, default=Path.home() / "kelpod-data/train/synth_diff")
ap.add_argument("--src", type=Path, default=Path.home() / "kelpod-data/train/synth_v1")
ap.add_argument("--n", type=int, default=12)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--crop", type=int, default=560)
a = ap.parse_args()
pages = sorted(a.gen.glob("*_img.png"))
random.Random(a.seed).shuffle(pages)
rows = []
for p in pages[: a.n]:
    stem = p.name[:-8]
    g = cv2.imread(str(p), 0)
    s = cv2.imread(str(a.src / f"{stem}_img.png"), 0)
    lab = cv2.imread(str(a.gen / f"{stem}_lab.png"), 0)
    ys, xs = np.nonzero(lab == 1)
    cy, cx = int(np.median(ys)), int(np.median(xs))
    c = a.crop
    y0, x0 = max(0, min(cy - c // 2, g.shape[0] - c)), max(0, min(cx - c // 2, g.shape[1] - c))
    sl = (slice(y0, y0 + c), slice(x0, x0 + c))
    over = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    for cls, col in ((1, (0, 0, 255)), (3, (0, 180, 0)), (2, (255, 0, 0))):
        cnts, _ = cv2.findContours((lab == cls).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(over, cnts, -1, col, 1)
    row = np.hstack([cv2.cvtColor(s, cv2.COLOR_GRAY2BGR)[sl], cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)[sl], over[sl]])
    cv2.putText(row, stem, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    rows.append(row)
for k in range(0, len(rows), 4):
    cv2.imwrite(f"runs/exp-e/step2/audit_{a.seed}_{k // 4}.png", np.vstack(rows[k:k + 4])[::2, ::2])
