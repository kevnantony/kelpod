"""usage: agg.py split n ray_m [node_m]  -> mean panel over first n items (8 procs)."""
import sys, json, time, functools
from pathlib import Path
from multiprocessing import Pool
split, n, ray = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
node = float(sys.argv[4]) if len(sys.argv) > 4 else 0.4
def one(d):
    import kelpod.geometry as G
    from kelpod.geometry.params import GeometryParams
    orig = G.run
    G.run = lambda page, seg, ocr, params=None: orig(page, seg, ocr, params=GeometryParams(close_ray_m=ray, close_node_m=node))
    from kelpod.contracts import PlanGraph
    from kelpod.pipeline import convert
    from kelpod.evaluation.panel import plan_panel
    raw = json.loads((d/"ground_truth.json").read_text()); gt = PlanGraph.model_validate(raw.get("graph", raw))
    t = time.time(); pg = convert(d/"plan.pdf").graph
    return plan_panel(pg, gt, runtime_s=time.time()-t, ifc_ok=True)
if __name__ == "__main__":
    items = sorted((Path.home()/"kelpod-data/eval"/split).iterdir())[:n]
    with Pool(8) as p: rows = p.map(one, items, chunksize=1)
    keys = ["correct_closed","closed","room_iou","room_recall","room_precision","wall_f1","edit_cost","room_count_error"]
    print(split, ray, node, {k: round(sum(r[k] or 0 for r in rows)/len(rows),3) for k in keys})
