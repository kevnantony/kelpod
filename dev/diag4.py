import sys, json
from pathlib import Path
from collections import Counter
from kelpod.contracts import PlanGraph
from kelpod.pipeline import convert
from shapely.geometry import LineString, Point
def info(g,tag):
    nd={x.id:x for x in g.nodes}; deg=Counter()
    for w in g.walls: deg[w.start]+=1; deg[w.end]+=1
    ls={w.id:LineString([(nd[w.start].x,nd[w.start].y),(nd[w.end].x,nd[w.end].y)]) for w in g.walls}
    for i,c in deg.items():
        if c==1:
            w=[w for w in g.walls if i in (w.start,w.end)][0]; p=Point(nd[i].x,nd[i].y)
            dm=min((l.distance(p) for k,l in ls.items() if k!=w.id),default=99)
            print(tag,"dang",round(nd[i].x,2),round(nd[i].y,2),"len",round(ls[w.id].length,2),"t",round(w.thickness_m,2),"dist-other",round(dm,2))
d=Path.home()/"kelpod-data/eval"/sys.argv[1]/sys.argv[2]
raw=json.loads((d/"ground_truth.json").read_text()); gt=PlanGraph.model_validate(raw.get("graph",raw))
info(gt,"GT"); pg=convert(d/"plan.pdf").graph; info(pg,"PRED")
print([ (o.kind,round(o.width_m,2)) for o in gt.openings][:8], pg.report.issues)
