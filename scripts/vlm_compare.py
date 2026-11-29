"""Experiment D: pipeline per plan, main vs. VLM-constrained geometry (exp/vlm-reader).

Two steps, so that no Slurm job ever waits on the API:

1. ``--prefetch`` (agent node, network): the VLM reads every plan once (variant/prompt as given);
   answers land in the shared on-disk cache.
2. ``--run`` (Slurm CPU job): every plan through both sides with the harness of
   ``scripts/locked_eval.py`` (``run_task``: only the input file is copied to an empty dir, the
   side's own interpreter runs ``locked_runner.py``, ground truth stays in this process, IFC
   re-opened here). Side ``main`` = a detached worktree at main's commit; side ``vlm`` = this
   worktree with ``KELPOD_VLM=1`` and ``KELPOD_VLM_OFFLINE=1`` (cache only, no network).
   Both use learned-v1 seed 1. Synthetic plans are scored with ``plan_panel``; the DIN web plans
   with ``proxy_panel`` plus rooms / named rooms / scale.
3. ``--report``: per-plan table for the DIN plans, paired means for val-synth.

    uv run python scripts/vlm_compare.py --prefetch --synth 200 --din
    sbatch ... uv run python scripts/vlm_compare.py --run --synth 200 --din --workers 30
    uv run python scripts/vlm_compare.py --report
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE_WT = Path("~/kelpod-wt/vlm-base").expanduser()
CKPT = Path(
    os.environ.get("VLM_CMP_CKPT", "~/kelpod-models/kelpod-seg/v1-s1/model.onnx")
).expanduser()
OUT = ROOT / "runs" / "vlm"
sys.path.insert(0, str(ROOT / "scripts"))


def _locked():
    spec = importlib.util.spec_from_file_location("locked_eval", ROOT / "scripts/locked_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def items(n_synth: int, din: bool) -> list[dict]:
    from vlm_reader_eval import din_items, synth_items

    out = []
    if din:
        for it in din_items():
            out.append({"split": "din-web", "id": it["id"], "input": str(it["input"]),
                        "gt": None, "ref": it["ref"]})  # fmt: skip
    if n_synth:
        m = json.loads((ROOT / "eval/manifests/val-synth.json").read_text())
        from kelpod.evaluation.splits import split_data_dir

        d = split_data_dir(m)
        for it in synth_items(n_synth):
            out.append({"split": "val-synth", "id": it["id"], "input": str(it["input"]),
                        "gt": str(d / it["id"] / m["gt_file"]), "ref": it["ref"]})  # fmt: skip
    return out


def prefetch(its: list[dict], variant: str | None, prompt: str, workers: int) -> None:
    from kelpod.vlm.reading import read_plan, vlm_image

    def one(it):
        rd = read_plan(vlm_image(it["input"]), variant=variant, prompt=prompt)
        return it["id"], rd.ok, rd.error, rd.cached

    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(one, its))
    bad = [r for r in res if not r[1]]
    print(f"prefetch: {len(res)} plans, {sum(r[3] for r in res)} cached, {len(bad)} failed, "
          f"{time.time() - t0:.0f} s")  # fmt: skip
    for r in bad[:10]:
        print("  failed:", r)


def run_task_graph(task: dict) -> dict:
    """``run_task`` plus the predicted graph summary (rooms, names, scale), for real plans."""
    import shutil
    import subprocess
    import tempfile

    le = _locked()
    from kelpod.contracts import PlanGraph
    from kelpod.evaluation.panel import plan_panel, proxy_panel

    src = Path(task["input"])
    work = Path(tempfile.mkdtemp(prefix="kelpod-vlmcmp-", dir=task["tmp"]))
    name = "plan" + src.suffix.lower()
    shutil.copyfile(src, work / name)
    out = work / "result.json"
    row = {k: task[k] for k in ("split", "id", "side")}
    try:
        try:
            proc = subprocess.run([task["python"], "-I", str(le.RUNNER), name, str(out)],
                                  cwd=work, env=le._clean_env(task.get("env")),
                                  timeout=le.TIMEOUT_S, capture_output=True,
                                  check=False)  # fmt: skip
            result = json.loads(out.read_text()) if out.is_file() else {
                "ok": False,
                "error": f"no result, exit code {proc.returncode}: "
                + proc.stderr.decode(errors="replace")[-400:],
            }
        except subprocess.TimeoutExpired:
            result = {"ok": False, "error": "timeout"}
        pred = PlanGraph.model_validate(result["graph"]) if result.get("ok") else None
        ifc_ok = le._ifc_reopens(work / "model.ifc") if pred is not None else False
        rt = result.get("runtime_s") if pred is not None else None
        row["timings"] = result.get("timings")
        if task["gt"]:
            gt = PlanGraph.model_validate(json.loads(Path(task["gt"]).read_text())["graph"])
            row["panel"] = plan_panel(pred, gt, runtime_s=rt, ifc_ok=ifc_ok)
        else:
            row["panel"] = proxy_panel(pred, runtime_s=rt, ifc_ok=ifc_ok)
        if pred is not None:
            rep = pred.report
            row["summary"] = {
                "n_walls": rep.n_walls if rep else None,
                "n_rooms": len(pred.rooms),
                "rooms": [[r.name, round(r.area_m2, 2), r.stamp_area_m2] for r in pred.rooms],
                "m_per_px": pred.m_per_px,
                "scale_source": pred.scale_source,
                "image_height_px": pred.image_height_px,
                "node_closure": rep.node_closure if rep else None,
                "n_components": rep.n_components if rep else None,
                "dangling": len(rep.dangling_nodes) if rep else None,
                "issues": [i for i in (rep.issues if rep else []) if i.startswith("VLM")],
                "extent_m": _extent(pred),
            }
        else:
            row["error"] = result.get("error")
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return row


def _extent(pred) -> list[float] | None:
    if not pred.nodes:
        return None
    pos = {n.id: (n.x, n.y) for n in pred.nodes}
    xs0, xs1, ys0, ys1 = [], [], [], []
    for w in pred.walls:
        (ax, ay), (bx, by), h = pos[w.start], pos[w.end], w.thickness_m / 2
        xs0.append(min(ax, bx) - h)
        xs1.append(max(ax, bx) + h)
        ys0.append(min(ay, by) - h)
        ys1.append(max(ay, by) + h)
    return [round(max(xs1) - min(xs0), 3), round(max(ys1) - min(ys0), 3)] if xs0 else None


def run(
    its: list[dict],
    workers: int,
    variant: str | None,
    prompt: str,
    tag: str,
    only: list[str] | None = None,
) -> Path:
    tmp = ROOT / "runs" / "vlm" / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    sides = {
        "main": {"python": str(BASE_WT / ".venv/bin/python"),
                 "env": {"KELPOD_SEG_CHECKPOINT": str(CKPT)}},
        "vlm": {"python": str(ROOT / ".venv/bin/python"),
                "env": {"KELPOD_SEG_CHECKPOINT": str(CKPT), "KELPOD_VLM": "1",
                        "KELPOD_VLM_OFFLINE": "1", "KELPOD_VLM_PROMPT": prompt,
                        "KELPOD_VLM_CACHE": os.environ.get(
                            "KELPOD_VLM_CACHE",
                            str(Path("~/kelpod-runs/vlm-reader/cache").expanduser())),
                        **({"KELPOD_VLM_VARIANT": variant} if variant else {}),
                        **({"KELPOD_VLM_PARTS": os.environ["KELPOD_VLM_PARTS"]}
                           if os.environ.get("KELPOD_VLM_PARTS") else {})}},
    }  # fmt: skip
    tasks = [
        {**{k: it[k] for k in ("split", "id", "input", "gt")}, "side": s, "tmp": str(tmp), **cfg}
        for it in its
        for s, cfg in sides.items()
        if not only or s in only
    ]
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(run_task_graph, tasks))
    out = OUT / f"compare-{tag}.json"
    out.write_text(json.dumps({"tag": tag, "variant": variant, "prompt": prompt,
                               "wall_s": time.time() - t0, "rows": rows}, indent=1))  # fmt: skip
    print(f"{len(rows)} runs in {time.time() - t0:.0f} s -> {out}")
    return out


def _mean(v):
    v = [x for x in v if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return statistics.mean(v) if v else None


def report(path: Path) -> str:
    from vlm_reader_eval import din_items, norm

    d = json.loads(path.read_text())
    rows = d["rows"]
    by = {}
    for r in rows:
        by.setdefault((r["split"], r["id"]), {})[r["side"]] = r
    lines = [f"### {path.name} (variant {d['variant'] or 'auto'}, prompt {d['prompt']})", ""]
    refs = {it["id"]: it["ref"] for it in din_items()}
    din = [(k, v) for k, v in by.items() if k[0] == "din-web"]
    if din:
        lines += ["| plan | side | walls | rooms | named rooms (ref match) | stamp agree | "
                  "closed | components | dangling | scale src | extent m (ref) | runtime s |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for (_, pid), sides in sorted(din):
            ref = refs.get(pid, {})
            refn = [norm(n) for n, _ in ref.get("rooms", [])]
            for s in ("main", "vlm"):
                r = sides.get(s)
                if r is None or "summary" not in r:
                    lines.append(f"| {pid} | {s} | crash: {r and r.get('error')} |")
                    continue
                sm, p = r["summary"], r["panel"]
                names = [norm(x[0]) for x in sm["rooms"] if x[0]]
                left, hit = list(refn), 0
                for n in names:
                    if n in left:
                        left.remove(n)
                        hit += 1
                ext = sm["extent_m"]
                rw, rd_ = ref.get("overall_width_m"), ref.get("overall_depth_m")
                sa = p.get("stamp_agreement")
                lines.append(
                    f"| {pid} | {s} | {sm['n_walls']} | {sm['n_rooms']} | "
                    f"{sum(1 for x in sm['rooms'] if x[0])} ({hit}/{len(refn)}) | "
                    f"{'-' if sa is None else f'{sa:.2f}'} | {p['closed']:.0f} | "
                    f"{sm['n_components']} | {sm['dangling']} | {sm['scale_source']} | "
                    f"{ext} ({rw} x {rd_}) | {p['runtime_s'] and round(p['runtime_s'], 1)} |"
                )
        lines.append("")
    syn = [(k, v) for k, v in by.items() if k[0] == "val-synth"]
    if syn:
        keys = ["correct_closed", "closed", "room_iou", "room_recall", "room_precision",
                "room_count_error", "total_area_error", "wall_f1", "edit_cost", "crash",
                "ifc_fail", "runtime_s"]  # fmt: skip
        lines += [
            f"val-synth, n = {len(syn)} plans (synthetic), learned-v1 seed 1:",
            "",
            "| metric | main | vlm | Δ | plans better / worse |",
            "|---|---|---|---|---|",
        ]
        for k in keys:
            a = [v["main"]["panel"].get(k) for _, v in syn if "main" in v and "vlm" in v]
            b = [v["vlm"]["panel"].get(k) for _, v in syn if "main" in v and "vlm" in v]
            pairs = [(x, y) for x, y in zip(a, b, strict=True) if x is not None and y is not None]
            ma, mb = _mean([x for x, _ in pairs]), _mean([y for _, y in pairs])
            lower = k in ("room_count_error", "total_area_error", "edit_cost", "crash",
                          "ifc_fail", "runtime_s")  # fmt: skip
            better = sum((y < x) if lower else (y > x) for x, y in pairs if abs(x - y) > 1e-9)
            worse = sum((y > x) if lower else (y < x) for x, y in pairs if abs(x - y) > 1e-9)
            if ma is None:
                continue
            lines.append(f"| {k} | {ma:.3f} | {mb:.3f} | {mb - ma:+.3f} | {better} / {worse} |")
        vsrc = [v["vlm"].get("summary", {}).get("scale_source") for _, v in syn if "vlm" in v]
        lines.append("")
        lines.append(f"VLM side scale sources: { {s: vsrc.count(s) for s in set(vsrc)} }")
        miss = sum(
            1
            for _, v in syn
            if any("no reading" in i for i in v.get("vlm", {}).get("summary", {}).get("issues", []))
        )
        lines.append(f"VLM side plans without a reading (cache miss / parse error): {miss}")
    md = "\n".join(lines)
    return md


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefetch", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--report", type=Path, nargs="*")
    ap.add_argument("--synth", type=int, default=0)
    ap.add_argument("--din", action="store_true")
    ap.add_argument("--variant", default=None)
    ap.add_argument("--prompt", default="v2")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--sides", nargs="+", default=None, help="main and/or vlm (default both)")
    ap.add_argument(
        "--merge-main",
        type=Path,
        default=None,
        help="take the main side rows from this earlier compare-*.json",
    )
    a = ap.parse_args()
    its = items(a.synth, a.din)
    if a.prefetch:
        prefetch(its, a.variant, a.prompt, a.workers)
    if a.run:
        tag = a.tag or f"{a.variant or 'auto'}-{a.prompt}-{int(time.time())}"
        p = run(its, a.workers, a.variant, a.prompt, tag, a.sides)
        if a.merge_main:
            d = json.loads(p.read_text())
            old = json.loads(a.merge_main.read_text())["rows"]
            d["rows"] += [r for r in old if r["side"] == "main"]
            d["main_from"] = str(a.merge_main)
            p.write_text(json.dumps(d, indent=1))
        print(report(p))
    for p in a.report or []:
        print(report(p))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
