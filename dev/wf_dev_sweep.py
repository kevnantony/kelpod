"""Dev sweep: train-style plans with stroke width / hatch spacing outside the training range
(values that are NOT held-out options: 1.3, 2.0, 0.85; hatch spacing 1.3 / 2.4 mm)."""
import sys, dataclasses, tempfile, json
from pathlib import Path
import numpy as np
from shapely.geometry import LineString
import kelpod.evaluation.synth as S
from kelpod.evaluation.synth import generate, save
from kelpod.evaluation import panel as P
from kelpod.pipeline import convert
import os
if os.environ.get("NOSNAP"):
    import kelpod.geometry.lines as _L; _L.snap_thickness = lambda t, prm: t
N = int(sys.argv[1]); tag = sys.argv[2] if len(sys.argv) > 2 else "run"
CONDS = {"base": (1.0, 1.6), "lw0.85": (0.85, 1.6), "lw1.3": (1.3, 1.6), "lw2.0": (2.0, 1.6), "hs1.3": (1.0, 1.3), "hs2.4": (1.0, 2.4), "lw1.6hs1.3": (1.6, 1.3)}
if os.environ.get("CONDS"): CONDS = {k: v for k, v in CONDS.items() if k in os.environ["CONDS"].split(",")}
def thick(pg, gt):
    def segs(g): return [(LineString([(g.node(w.start).x, g.node(w.start).y), (g.node(w.end).x, g.node(w.end).y)]), w.thickness_m) for w in g.walls]
    gs = segs(gt); out = []
    for l, t in segs(pg):
        c = [(gl.distance(l.centroid), tt) for gl, tt in gs if gl.distance(l.centroid) < 0.1]
        if c: out.append(t - min(c)[1])
    return out
for name, (lw, hs) in CONDS.items():
    if name == "lw1.6hs1.3": continue
    S.LINE_WEIGHTS["standard"] = dataclasses.replace(S.LINE_WEIGHTS["standard"], scale=lw)
    S.HATCHES["diag45"] = dataclasses.replace(S.HATCHES["diag45"], spacing_mm=hs if name.startswith("hs") else 1.6)
    ae, sae, cc, th = [], [], [], []
    for seed in range(7000, 7000 + N):
        plan = generate(seed, 0.6)
        with tempfile.TemporaryDirectory() as td:
            save(plan, td); res = convert(Path(td) / "plan.pdf")
        pg = res.graph; gt = plan.graph
        from kelpod.evaluation.metrics import compare_to_ground_truth
        cmp = compare_to_ground_truth(pg, gt, wall_tol_m=P.WALL_TOL_M)
        from shapely.geometry import Polygon
        pa = sum(Polygon(r.polygon).area for r in pg.rooms); ga = sum(Polygon(r.polygon).area for r in gt.rooms)
        sae.append((pa - ga) / ga); ae.append(abs(pa - ga) / ga)
        cc.append(P.plan_panel(pg, gt)["correct_closed"]); th += thick(pg, gt)
    print(f"{tag} {name:10s} n={N} thick_bias_med={np.median(th)*100:+.2f}cm  area_signed_med={np.median(sae)*100:+.2f}% area_abs_med={np.median(ae)*100:.2f}% >3%={np.mean(np.array(ae)>.03):.2f} correct_closed={np.mean(cc):.2f}", flush=True)
