import sys, json
from pathlib import Path
from kelpod.contracts import PlanGraph
from kelpod.evaluation.metrics import closure_metrics
root=Path.home()/"kelpod-data/eval"/sys.argv[1]
for d in sorted(root.iterdir())[:int(sys.argv[2])]:
    raw=json.loads((d/"ground_truth.json").read_text()); gt=PlanGraph.model_validate(raw.get("graph",raw))
    c=closure_metrics(gt); print(d.name, "gt closed",c.is_closed,"dang",len(c.dangling_nodes),"comp",c.n_components,"rooms",len(gt.rooms),"badroom",1-c.room_closure)
