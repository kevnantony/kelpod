"""Per-item diagnosis on val-resplan (frozen val, allowed): signed area error, thickness bias."""
import sys, json, statistics as st
from pathlib import Path
import numpy as np
from shapely.geometry import Polygon, LineString
from kelpod.contracts import PlanGraph
from kelpod.pipeline import convert
from kelpod.evaluation import panel as P
from kelpod.evaluation.metrics import compare_to_ground_truth
root = Path.home() / "kelpod-data/eval/val-resplan"
n = int(sys.argv[1]); rows = []; thb = []
def wallsegs(g, off):
    out = []
    for w in g.walls:
        a = g.node(w.start) if hasattr(w, "start") else None
        out.append(w)
    return out
for d in sorted(root.iterdir())[:n]:
    raw = json.loads((d / "ground_truth.json").read_text()); gt = PlanGraph.model_validate(raw.get("graph", raw))
    pg = convert(d / "plan.pdf").graph
    cmp = compare_to_ground_truth(pg, gt, wall_tol_m=P.WALL_TOL_M); off = cmp.offset_m
    G = [Polygon(r.polygon) for r in gt.rooms]; Pp = [Polygon([(x+off[0], y+off[1]) for x, y in r.polygon]) for r in pg.rooms]
    ga, pa = sum(g.area for g in G), sum(p.area for p in Pp)
    # per matched room signed error
    sg = []
    for p in Pp:
        best = max(((p.intersection(g).area / p.union(g).area), g) for g in G) if False else max(((p.intersection(g).area / p.union(g).area), i) for i, g in enumerate(G))
        if best[0] > 0.5: sg.append((p.area - G[best[1]].area) / G[best[1]].area)
    def segs(graph, o):
        return [(LineString([(graph.node(w.start).x+o[0], graph.node(w.start).y+o[1]), (graph.node(w.end).x+o[0], graph.node(w.end).y+o[1])]), w.thickness_m) for w in graph.walls]
    gs = segs(gt, (0, 0)); ps = segs(pg, off); tr = []
    for l, t in ps:
        c = [(gl.distance(l.centroid), gt_) for gl, gt_ in gs if gl.distance(l.centroid) < 0.1]
        if c: tr.append(t - min(c)[1])
    thb.extend(tr)
    rows.append(dict(id=d.name, ntrue=len(G), npred=len(Pp), area_err=(pa-ga)/ga, matched_med=float(np.median(sg)) if sg else None, nm=len(sg)))
    print(rows[-1], flush=True)
ae = [r["area_err"] for r in rows]
print("median signed total err", np.median(ae), "mean", np.mean(ae), "median abs", np.median(np.abs(ae)), ">3%", np.mean(np.abs(ae) > .03))
print("thickness diff pred-gt (m) median", np.median(thb), "mean", np.mean(thb), "n", len(thb), "p10/p90", np.percentile(thb,[10,90]))
print("room count mismatch", np.mean([r["ntrue"] != r["npred"] for r in rows]))
print("matched-room median signed", np.median([r["matched_med"] for r in rows if r["matched_med"] is not None]))
