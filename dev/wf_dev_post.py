"""Dev set 2: train-style plans post-processed: walls filled solid (wall_mask from the generator),
strokes dilated by 1 / 2 px, strokes eroded by 1 px. No held-out option is used."""
import sys, tempfile
from pathlib import Path
import numpy as np, cv2
from PIL import Image
from shapely.geometry import LineString, Polygon
from kelpod.evaluation.synth import generate, save
from kelpod.evaluation import panel as P
from kelpod.pipeline import convert
N = int(sys.argv[1]); tag = sys.argv[2]
exec(open(Path(__file__).parent / "wf_thick.py").read())
for name in ("none", "fill", "fill_dil2", "dil2", "ero1"):
    ae, sae, cc, th = [], [], [], []
    for seed in range(7000, 7000 + N):
        plan = generate(seed, 0.0)
        with tempfile.TemporaryDirectory() as td:
            save(plan, td, clean=True)
            img = np.array(Image.open(Path(td) / "plan.png").convert("L"))
            if name.startswith("fill"):
                wm = np.array(Image.open(Path(td) / "wall_mask.png")) > 127
                img[wm] = 0
            k = np.ones((3, 3), np.uint8)
            if name == "fill_dil2" or name == "dil2": img = cv2.erode(img, k, iterations=2)  # dark strokes grow
            if name == "dil1": img = cv2.erode(img, k, iterations=1)
            if name == "ero1": img = cv2.dilate(img, k, iterations=1)
            Image.fromarray(img).save(Path(td) / "plan.pdf", resolution=plan.dpi, quality=95)
            pg = convert(Path(td) / "plan.pdf").graph
        gt = plan.graph
        pa = sum(Polygon(r.polygon).area for r in pg.rooms); ga = sum(Polygon(r.polygon).area for r in gt.rooms)
        sae.append((pa - ga) / ga); ae.append(abs(pa - ga) / ga)
        cc.append(P.plan_panel(pg, gt)["correct_closed"]); th += thick(pg, gt)
    print(f"{tag} {name:10s} n={N} thick_bias_med={np.median(th)*100:+.2f}cm  area_signed_med={np.median(sae)*100:+.2f}% area_abs_med={np.median(ae)*100:.2f}% >3%={np.mean(np.array(ae)>.03):.2f} correct_closed={np.mean(cc):.2f}", flush=True)
