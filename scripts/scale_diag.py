"""Dev-only scale diagnosis: run the pipeline on dev items (val-synth, hard proxy) and log, per
plan, the panel, the scale source and the scale error against the generator's true m/px.

    uv run python scripts/scale_diag.py --out /tmp/x.json DIR [DIR ...]   (DIR holds item folders)
"""
from __future__ import annotations

import argparse, json, os, shutil, tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path


def _init():
    os.environ["OMP_NUM_THREADS"] = "1"
    import cv2
    cv2.setNumThreads(1)


def _one(d: Path) -> dict:
    from kelpod.contracts import PlanGraph
    from kelpod.evaluation.panel import plan_panel
    from kelpod.pipeline import convert

    j = json.loads((d / "ground_truth.json").read_text())
    gt = PlanGraph.model_validate(j["graph"])
    true_m = 0.0254 / j["dpi"] * j["plan_scale"]
    row = {"id": d.name, "set": d.parent.name}
    work = Path(tempfile.mkdtemp(prefix="kelpod-sd-"))
    try:
        shutil.copyfile(d / "plan.pdf", work / "plan.pdf")
        try:
            res = convert(work / "plan.pdf", work / "model.ifc")
            pred = res.graph
            row["m_per_px"] = pred.m_per_px
            row["scale_source"] = pred.scale_source
            row["scale_err"] = pred.m_per_px / true_m - 1.0
            row["issues"] = [i if isinstance(i, str) else str(i) for i in (pred.report.issues if pred.report else [])][:6]
            from kelpod.evaluation.panel import room_ious
            row["n_rooms"], row["n_gt"] = len(pred.rooms), len(gt.rooms)
            ok = bool(res.export and res.export.reopened_ok)
        except Exception as exc:  # noqa: BLE001
            pred, ok = None, False
            row["error"] = f"{type(exc).__name__}: {exc}"[:200]
        row["panel"] = plan_panel(pred, gt, ifc_ok=ok)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    items = []
    for d in a.dirs:
        items += sorted(p for p in Path(d).expanduser().iterdir() if (p / "ground_truth.json").exists())
    out = Path(a.out)
    jl = out.with_suffix(".jsonl")
    done = {}
    if jl.exists():
        for ln in jl.read_text().splitlines():
            r = json.loads(ln)
            done[(r["set"], r["id"])] = r
    todo = [d for d in items if (d.parent.name, d.name) not in done]
    from concurrent.futures.process import BrokenProcessPool
    while todo:  # a worker that dies (memory) must not lose the run: rebuild the pool, retry once
        with ProcessPoolExecutor(a.workers, initializer=_init) as ex:
            futs = {ex.submit(_one, d): d for d in todo}
            try:
                for f in as_completed(futs):
                    r = f.result()
                    done[(r["set"], r["id"])] = r
                    with jl.open("a") as fh:
                        fh.write(json.dumps(r, default=float) + "\n")
            except BrokenProcessPool:
                pass
        left = [d for d in todo if (d.parent.name, d.name) not in done]
        if len(left) == len(todo):  # no progress: record the first as a crash and go on
            d = left[0]
            r = {"id": d.name, "set": d.parent.name, "error": "worker died", "panel": None}
            done[(d.parent.name, d.name)] = r
            with jl.open("a") as fh:
                fh.write(json.dumps(r) + "\n")
            left = left[1:]
        todo = left
    rows = [done[(d.parent.name, d.name)] for d in items]
    rows = [r for r in rows if r.get("panel")]
    Path(a.out).write_text(json.dumps(rows, default=float))
    for s in sorted({r["set"] for r in rows}):
        rs = [r for r in rows if r["set"] == s]
        m = lambda k: sum((r["panel"].get(k) or 0) for r in rs) / len(rs)
        print(s, len(rs), {k: round(m(k), 4) for k in ("correct_closed", "closed", "total_area_error", "room_iou")},
              "mean|scale_err|", round(sum(abs(r.get("scale_err", 1)) for r in rs) / len(rs), 4))


main()
