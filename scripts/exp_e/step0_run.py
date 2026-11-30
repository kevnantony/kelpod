"""Run the pipeline per item for one restorer and one seed; one JSONL row per (item[, plan]).

    uv run python step0_run.py METHOD SEED [--chunk I --nchunks N] [--only ID ...] [--out FILE]
METHOD: raw | nlm_unsharp | adaptive_close | realesrgan_* (reads runs/exp-e/step0/img/METHOD/ID.png)
Real plans: historic -> scripts/dev/realdev_score.score (agent labels); DIN -> rooms/closed/scale/walls.
val-synth -> plan_panel vs ground truth. Every row also has the ink-support report (restored only)."""
import argparse
import json
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[0] / "dev"))
from step0_common import HIST, OUT, SEEDS, items

ap = argparse.ArgumentParser()
ap.add_argument("method")
ap.add_argument("seed", type=int)
ap.add_argument("--chunk", type=int, default=0)
ap.add_argument("--nchunks", type=int, default=1)
ap.add_argument("--only", nargs="*")
ap.add_argument("--out")
a = ap.parse_args()
os.environ["KELPOD_SUPPORT"] = "1"  # raw rows get a calibration support too
os.environ["KELPOD_SEG_CHECKPOINT"] = str(Path(SEEDS[a.seed]).expanduser())

import cv2  # noqa: E402
import realdev_score as rs  # noqa: E402
from kelpod import clean, pipeline  # noqa: E402
from kelpod import restore as R  # noqa: E402
from kelpod.contracts import PlanGraph  # noqa: E402
from kelpod.evaluation.panel import plan_panel, proxy_panel  # noqa: E402

labels = {}
for lp in (HIST / "labels").glob("*.json"):
    lab = json.loads(lp.read_text())
    labels[lab["image"]] = lab


def one(it) -> list[dict]:
    src = Path(it["input"])
    restore = None
    if a.method != "raw":
        restore = a.method if a.method in R.CLASSICAL else str(OUT / "img" / a.method / f"{it['id']}.png")
    base = {"id": it["id"], "split": it["split"], "method": a.method, "seed": a.seed}
    t0 = time.perf_counter()
    R.LAST.clear()
    with tempfile.TemporaryDirectory(dir=OUT) as td:
        res = pipeline.convert(src, Path(td) / "m.ifc", restore=restore)
        ifc_ok = bool(res.export and res.export.reopened_ok)
    rt = time.perf_counter() - t0
    g = res.graph
    rep = g.report
    base.update(runtime_s=round(rt, 1), n_rooms=len(g.rooms), n_walls=len(g.walls),
                room_closure=round(rep.room_closure, 2) if rep else None,
                scale_source=g.scale_source, m_per_px=g.m_per_px, ifc_ok=ifc_ok)
    if R.LAST:
        sup = dict(R.LAST)
        sup.pop("flagged", None)
        base["support"] = sup
    else:
        base["support"] = None
    rows = []
    if it["split"] == "val-synth":
        gt = PlanGraph.model_validate(json.loads(Path(it["gt"]).read_text())["graph"])
        base["panel"] = plan_panel(g, gt, runtime_s=rt, ifc_ok=ifc_ok)
        rows.append(base)
    elif src.name in labels:
        lab = labels[src.name]
        page = clean.run(src)[0]
        w0 = cv2.imread(str(src), cv2.IMREAD_GRAYSCALE).shape[1]
        mpp = g.m_per_px * page.width / w0
        for pl in [p["n"] for p in lab["plans"] if p.get("labelled")] or [None]:
            rows.append({**base, "plan": pl, "score": rs.score(g, lab, pl, mpp)})
    else:
        base["panel"] = proxy_panel(g, runtime_s=rt, ifc_ok=ifc_ok)
        rows.append(base)
    return rows


its = items()
if a.only:
    its = [i for i in its if i["id"] in a.only]
its = its[a.chunk :: a.nchunks]
out = Path(a.out) if a.out else OUT / "results" / f"{a.method}_s{a.seed}_c{a.chunk}.jsonl"
out.parent.mkdir(parents=True, exist_ok=True)
with open(out, "w") as f:
    for it in its:
        try:
            rows = one(it)
        except Exception as e:  # noqa: BLE001
            rows = [{"id": it["id"], "split": it["split"], "method": a.method, "seed": a.seed,
                     "error": f"{type(e).__name__}: {e}"[:300], "tb": traceback.format_exc()[-400:]}]
        for r in rows:
            f.write(json.dumps(r) + "\n")
        f.flush()
print("done", len(its), "->", out)
