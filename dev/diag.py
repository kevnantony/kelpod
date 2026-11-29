"""Dev diagnosis: run pipeline on val items, print per-item stats, render overlays."""
import sys, json, time
from pathlib import Path
import numpy as np, cv2
from kelpod.contracts import PlanGraph
from kelpod.pipeline import convert
from kelpod.evaluation.metrics import closure_metrics, compare_to_ground_truth
from kelpod.evaluation import panel as P

split, n, out = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
root = Path.home()/"kelpod-data/eval"/split
items = sorted(root.iterdir())[:n]
def draw(ax, g, col, off=(0,0), s=20):
    for w in g.walls:
        a = {n.id:n for n in g.nodes}
        p, q = a[w.start], a[w.end]
        cv2.line(ax, (int((p.x+off[0])*s)+20,int((p.y+off[1])*s)+20),(int((q.x+off[0])*s)+20,int((q.y+off[1])*s)+20),col,max(1,int(w.thickness_m*s)))
rows=[]
for d in items:
    gt = PlanGraph.model_validate_json((d/"ground_truth.json").read_text()) if False else None
    raw = json.loads((d/"ground_truth.json").read_text())
    gt = PlanGraph.model_validate(raw.get("graph", raw))
    t=time.time()
    try:
        res = convert(d/"plan.pdf")
    except Exception as e:
        print(d.name,"CRASH",e); continue
    pg = res.graph
    cm = closure_metrics(pg)
    cmp = compare_to_ground_truth(pg, gt, wall_tol_m=P.WALL_TOL_M)
    al = P._shift(pg, cmp.offset_m)
    ious = P.room_ious(al, gt)
    r = dict(id=d.name, t=round(time.time()-t), src=pg.scale_source, mpp=round(pg.m_per_px,5),
      closed=cm.is_closed, dang=len(cm.dangling_nodes), comp=cm.n_components, bad_rooms=int(round((1-cm.room_closure)*len(pg.rooms))),
      nr=len(pg.rooms), ngt=len(gt.rooms), nw=len(pg.walls), ngw=len(gt.walls),
      f1=round(cmp.wall_f1,2), wp=round(cmp.wall_precision,2), wr=round(cmp.wall_recall,2), iou=round(cmp.room_iou_mean,2), rec=round(cmp.room_recall,2),
      tot=round(cmp.total_area_error or 9,2), edit=round(P.edit_cost(al,gt)), unsup=raw.get("stats",{}).get("unsupported_wall_share"))
    print(json.dumps(r), flush=True); rows.append(r)
    pts=[(n.x,n.y) for n in gt.nodes]; W=int((max(x for x,_ in pts)+5)*20)+40; H=int((max(y for _,y in pts)+5)*20)+40
    img=np.full((min(H,2500),min(W,2500),3),255,np.uint8)
    draw(img, gt,(0,200,0)); draw(img, al,(0,0,255)) if False else None
    ov=img.copy(); draw(ov, al,(0,0,255)); img=cv2.addWeighted(img,0.5,ov,0.5,0)
    for nd in cm.dangling_nodes:
        nn=next(x for x in al.nodes if x.id==nd); cv2.circle(img,(int(nn.x*20)+20,int(nn.y*20)+20),6,(255,0,0),2)
    cv2.imwrite(str(out/f"{d.name}.png"), img)
json.dump(rows, open(out/"rows.json","w"))
