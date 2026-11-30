import sys, json
from pathlib import Path
import numpy as np
from shapely.geometry import Polygon, LineString
from shapely.ops import unary_union
from kelpod.contracts import PlanGraph
from kelpod.pipeline import convert
from kelpod.evaluation import panel as P
from kelpod.evaluation.metrics import compare_to_ground_truth
root = Path.home() / "kelpod-data/eval/val-resplan"
ins, ovl, miss, extra, tot_gt, wl = [], [], [], [], [], []
def walls(g, o=(0,0)):
    return unary_union([LineString([(g.node(w.start).x+o[0], g.node(w.start).y+o[1]), (g.node(w.end).x+o[0], g.node(w.end).y+o[1])]).buffer(w.thickness_m/2, cap_style=2) for w in g.walls])
for d in sorted(root.iterdir())[:int(sys.argv[1])]:
    raw = json.loads((d/"ground_truth.json").read_text()); gt = PlanGraph.model_validate(raw.get("graph", raw))
    pg = convert(d/"plan.pdf").graph; off = compare_to_ground_truth(pg, gt, wall_tol_m=P.WALL_TOL_M).offset_m
    G = [Polygon(r.polygon) for r in gt.rooms]; Pp = [Polygon([(x+off[0], y+off[1]) for x, y in r.polygon]) for r in pg.rooms]
    gw = walls(gt); pw = walls(pg, off)
    used = set()
    for p in Pp:
        j = max(range(len(G)), key=lambda i: p.intersection(G[i]).area/p.union(G[i]).area)
        if p.intersection(G[j]).area/p.union(G[j]).area > 0.5:
            used.add(j); g = G[j]
            ins.append((g.area-p.area)/g.length)  # effective inset of pred vs gt (m)
            ovl.append(g.intersection(gw).area/g.length)  # GT room overlap with GT walls, as depth
            wl.append((p.intersection(gw).area)/p.length)
        else: extra.append(p.area)
    ga = sum(g.area for g in G)
    miss.append(sum(G[i].area for i in range(len(G)) if i not in used)/ga)
    tot_gt.append(ga)
f=lambda a: f"median {np.median(a)*100:+.2f} cm  p10 {np.percentile(a,10)*100:+.1f} p90 {np.percentile(a,90)*100:+.1f}"
print("matched-room inset pred vs GT (cm):", f(ins))
print("GT room overlap with GT walls, depth (cm):", f(ovl))
print("pred room overlap with GT walls, depth (cm):", f(wl))
print("share of GT area in unmatched GT rooms: median", np.median(miss), "mean", np.mean(miss), "items with >3%:", np.mean(np.array(miss)>.03))
print("n extra pred rooms", len(extra))
