import sys, json, math
from pathlib import Path
from collections import Counter
import numpy as np
from shapely.geometry import LineString, Point
from kelpod.contracts import PlanGraph
from kelpod.pipeline import convert
split, n = sys.argv[1], int(sys.argv[2])
root = Path.home()/"kelpod-data/eval"/split
cnt=Counter(); ex={}
for d in sorted(root.iterdir())[:n]:
    pg = convert(d/"plan.pdf").graph
    nd={x.id:x for x in pg.nodes}; deg=Counter()
    for w in pg.walls: deg[w.start]+=1; deg[w.end]+=1
    lines=[(w,LineString([(nd[w.start].x,nd[w.start].y),(nd[w.end].x,nd[w.end].y)])) for w in pg.walls]
    for i,c in deg.items():
        if c!=1: continue
        p=Point(nd[i].x,nd[i].y)
        own=[w for w,l in lines if i in (w.start,w.end)][0]
        ol=[l for w,l in lines if w is not own]
        dmin=min((l.distance(p) for l in ol),default=99)
        dn=min((p.distance(Point(nd[j].x,nd[j].y)) for j in nd if j!=i and j!=(own.end if own.start==i else own.start)),default=99)
        L=[l for w,l in lines if w is own][0].length
        ang=math.degrees(math.atan2(nd[own.end].y-nd[own.start].y,nd[own.end].x-nd[own.start].x))%90
        if ang>45: ang=90-ang
        if dmin<0.02: k="touches wall w/o node"
        elif dmin<0.6: k="gap<0.6m to other wall (T not closed)"
        elif dn<0.3: k="near other node"
        elif L<1.0: k="short stub free end"
        elif ang>3: k="non-axis wall end"
        else: k="free end far from walls (missing continuation)"
        cnt[k]+=1; ex.setdefault(k,[]).append((d.name,round(dmin,2),round(L,2),round(ang,1)))
    cnt["_plans"]+=1; cnt["_closed"]+= (sum(1 for c in deg.values() if c==1)==0)
print(split,dict(cnt))
for k,v in ex.items(): print(k,v[:4])
