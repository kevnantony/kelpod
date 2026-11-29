import sys, json
from pathlib import Path
from shapely.geometry import Polygon
from kelpod.contracts import PlanGraph
from kelpod.pipeline import convert
from kelpod.evaluation import panel as P
from kelpod.evaluation.metrics import compare_to_ground_truth
root=Path.home()/"kelpod-data/eval/val-resplan"
for d in sorted(root.iterdir())[:int(sys.argv[1])]:
    raw=json.loads((d/"ground_truth.json").read_text()); gt=PlanGraph.model_validate(raw.get("graph",raw))
    pg=convert(d/"plan.pdf").graph
    cmp=compare_to_ground_truth(pg,gt,wall_tol_m=P.WALL_TOL_M); al=P._shift(pg,cmp.offset_m)
    G=[Polygon(r.polygon) for r in gt.rooms]
    for r in al.rooms:
        p=Polygon(r.polygon); best=max((p.intersection(g).area/p.union(g).area,i) for i,g in enumerate(G))
        if best[0]<0.5:
            cov=max(p.intersection(g).area/p.area for g in G)
            print(d.name,"unmatched pred room area",round(p.area,1),"bestIoU",round(best[0],2),"max share inside one GT room",round(cov,2),"gt area",round(G[best[1]].area,1))
