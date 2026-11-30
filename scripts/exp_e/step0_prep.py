"""CPU job: write the cleaned (200 dpi, deskewed) gray page of every item to
runs/exp-e/step0/clean/<id>.png. Input for the GPU restorers. Private plans stay in runs/ (gitignored)."""
import sys

import cv2

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from step0_common import OUT, items

from kelpod import clean

d = OUT / "clean"
d.mkdir(parents=True, exist_ok=True)
for it in items():
    p = clean.run(it["input"])[0]
    cv2.imwrite(str(d / f"{it['id']}.png"), p.image)
print("done", len(list(d.glob("*.png"))))
