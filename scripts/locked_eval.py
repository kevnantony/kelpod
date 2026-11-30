"""Locked evaluation: candidate vs. baseline on the frozen splits (docs/EVAL_PROTOCOL.md §2-§5).

    # promotion run (called by scripts/promotion_check.sh)
    uv run python scripts/locked_eval.py --candidate WT --baseline WB --branch exp/x \\
        --log eval/TEST_LOG.md
    # integrity only: frozen-split hashes + training-manifest overlap
    uv run python scripts/locked_eval.py --verify-manifests [--training-manifests a.json ...]
    # the same run in three phases (parallel across nodes: scripts/locked_eval_slurm.sh)
    uv run python scripts/locked_eval.py plan   <same args> --run-dir D --shards N
    uv run python scripts/locked_eval.py worker --run-dir D --shard K      # K = 0..N-1, any node
    uv run python scripts/locked_eval.py merge  --run-dir D
    # smoke / val runs (logged as such, never count against the budget)
    uv run python scripts/locked_eval.py --candidate . --baseline . --branch eval/x \\
        --splits val-synth --smoke --log eval/TEST_LOG.md

For every plan, only the input file is copied into an empty temp dir, and the worktree's own
pipeline runs there in a subprocess (``<worktree>/.venv`` python, ``-I``, the runner
``src/kelpod/evaluation/locked_runner.py`` of *this* script's checkout). Ground truth stays in
this process. Results with ``scale_source == "ground_truth"`` are rejected (scored as crashes, and
the run fails). The IFC is re-opened here, independently of the pipeline's own check.

Each worktree may declare a run config, ``kelpod-run.toml`` (``kelpod.evaluation.run_config``):
backends, the uv project whose interpreter runs the pipeline, and one checkpoint per training
seed (path outside the worktree + sha256). Every checkpoint is hash-verified, its training
manifests are checked for test overlap, and it is staged read-only and passed only through
``KELPOD_SEG_CHECKPOINT``. Each candidate checkpoint is its own side (``cand0``, ``cand1``, ...);
the baseline runs once per declared seed too, candidate seed k is compared with baseline seed k
(``pair_sides``), and rule 5 must hold for the worse pair. The configs are printed in the report.

Output: a Markdown comparison table (stdout and ``<out>/comparison.md``), ``<out>/results.json``
(per-plan panels, for audits only: locked splits are read as aggregates), and one appended line in
``--log``. Exit 0 = promotion rule met (or a smoke/val run without integrity problems).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
RUNNER = HERE / "src" / "kelpod" / "evaluation" / "locked_runner.py"
TIMEOUT_S = 900
LOG_HEADER = (
    "| date (UTC) | kind | branch | candidate | baseline | splits (n plans) "
    "| Δ correct-closed on primary [95% CI] | decision | job |\n"
    "|---|---|---|---|---|---|---|---|---|\n"
)


# --------------------------------------------------------------------------------------------
# worktrees
# --------------------------------------------------------------------------------------------


def worktree_python(wt: Path, project: str = ".") -> str:
    """Interpreter of a worktree's own environment (created with ``uv sync --frozen``), of the uv
    project ``project`` inside it (the run config's ``python_project``; "." = the root)."""
    proj = wt / project
    subprocess.run(
        ["uv", "sync", "--project", str(proj), "--frozen", "--quiet"], check=True, cwd=proj
    )
    py = proj / ".venv" / "bin" / "python"
    probe = subprocess.run(
        [str(py), "-I", "-c", "import kelpod, sys; print(kelpod.__file__)"],
        capture_output=True,
        text=True,
        cwd=tempfile.gettempdir(),
        check=True,
    ).stdout.strip()
    if not Path(probe).resolve().is_relative_to(wt.resolve()):
        raise RuntimeError(f"{py} imports kelpod from {probe}, not from the worktree {wt}")
    return str(py)


def commit_of(wt: Path) -> str:
    out = subprocess.run(
        ["git", "-C", str(wt), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    )
    return out.stdout.strip()


# --------------------------------------------------------------------------------------------
# run configs (kelpod-run.toml) and sides (one per worktree and training seed)
# --------------------------------------------------------------------------------------------


def load_run_configs(
    baseline: Path, cands: list[Path], manifests: dict, kind: str, notes: list[str]
) -> tuple[dict, list[str]]:
    """Every worktree's declared run config, and the integrity problems that stop the run.
    A config that is not committed is refused in locked runs (it must be part of the commit that
    promotion_check sees) and only noted in smoke/val runs."""
    from kelpod.evaluation import run_config as rc

    configs, problems = {}, []
    wts = list(dict.fromkeys([baseline, *cands]))
    for wt in wts:
        try:
            cfg = rc.load(wt)
        except rc.RunConfigError as exc:
            problems.append(str(exc))
            continue
        cfg.state = rc.git_state(wt)
        if cfg.state in ("modified", "untracked"):
            msg = f"{wt}: {rc.FILENAME} is {cfg.state}; the run config must be committed"
            if kind == "locked":
                problems.append(msg)
            else:
                notes.append(f"{msg} (tolerated in a {kind} run only)")
        others = [w for w in (*wts, HERE) if w != wt]
        problems += [f"{wt}: {p}" for p in rc.check(wt, cfg, manifests, other_worktrees=others)]
        configs[wt] = cfg
    return configs, problems


def build_sides(baseline: Path, cands: list[Path], configs: dict, staging: Path) -> dict:
    """Baseline sides plus ``cand0``, ``cand1``, ...: one candidate side per declared checkpoint
    (training seed) of every candidate worktree (one side if it declares none). The baseline gets
    one side per declared checkpoint too (``base0``, ``base1``, ...; ``base`` if it declares none),
    so every seed is run on the baseline as well (see ``pair_sides``). Checkpoints are staged
    read-only under ``staging``."""
    from kelpod.evaluation import run_config as rc

    pythons: dict = {}
    sides: dict = {}

    def add(side: str, wt: Path, cfg, ck) -> None:
        key = (wt, cfg.python_project)
        if key not in pythons:
            pythons[key] = worktree_python(wt, cfg.python_project)
        env = {}
        if ck is not None:
            env[rc.CHECKPOINT_ENV] = str(rc.stage_checkpoint(ck, staging / side))
        sides[side] = {
            "worktree": str(wt), "commit": commit_of(wt), "python": pythons[key],
            "python_project": cfg.python_project, "args": cfg.runner_args(), "env": env,
            "seed": ck.seed if ck else None, "sha256": ck.sha256 if ck else None,
            "checkpoint": str(ck.path) if ck else None,
        }  # fmt: skip

    bcfg = configs[baseline]
    if bcfg.checkpoints:
        for i, ck in enumerate(bcfg.checkpoints):
            add(f"base{i}", baseline, bcfg, ck)
    else:
        add("base", baseline, bcfg, None)
    k = 0
    for wt in cands:
        cfg = configs[wt]
        for ck in cfg.checkpoints or [None]:
            add(f"cand{k}", wt, cfg, ck)
            k += 1
    return sides


def base_sides(sides: dict) -> list[str]:
    return [s for s in sides if s.startswith("base")]


def pair_sides(sides: dict) -> list[tuple[str, str, str]]:
    """(key, candidate side, baseline side) for every comparison. Rule 3 to 5 must hold for all.

    - baseline with at most one side: every candidate side against it (key = candidate side);
    - several baseline seeds: per candidate worktree, candidate seed k against baseline seed k when
      the seed labels match as sets; else by position when the counts are equal; else every
      candidate seed against every baseline seed (key ``candX~baseY``), so the rule must hold for
      the worst pairing."""
    bases = base_sides(sides)
    cands = [s for s in sides if s not in bases]
    if len(bases) <= 1:
        return [(c, c, bases[0]) for c in cands]
    out = []
    for wt in dict.fromkeys(sides[c]["worktree"] for c in cands):
        group = [c for c in cands if sides[c]["worktree"] == wt]
        cs = [sides[c]["seed"] for c in group]
        bs = [sides[b]["seed"] for b in bases]
        if None not in cs and len(set(cs)) == len(cs) and set(cs) == set(bs):
            by_seed = {sides[b]["seed"]: b for b in bases}
            out += [(c, c, by_seed[sides[c]["seed"]]) for c in group]
        elif len(group) == len(bases):
            out += [(c, c, b) for c, b in zip(group, bases, strict=True)]
        else:
            out += [(f"{c}~{b}", c, b) for c in group for b in bases]
    return out


def staged_checkpoints_changed(sides: dict) -> list[str]:
    """Problems if a staged checkpoint no longer has its declared hash after the runs."""
    from kelpod.evaluation import run_config as rc

    out = []
    for side, i in sides.items():
        staged = i["env"].get(rc.CHECKPOINT_ENV)
        if staged and rc.sha256_file(Path(staged)) != i["sha256"]:
            out.append(f"{side}: checkpoint changed during the run ({staged})")
    return out


def side_label(info: dict) -> str:
    args = " ".join(info["args"]) or "defaults"
    ck = f", seed {info['seed']} sha256 {info['sha256'][:12]}" if info["sha256"] else ""
    return f"{Path(info['worktree']).name}@{info['commit'][:10]}, {args}{ck}"


def pair_label(sides: dict, pair: tuple[str, str, str]) -> str:
    key, c, b = pair
    return f"{key}: {side_label(sides[c])} vs baseline {b} ({side_label(sides[b])})"


def log_cell(sides: dict, names: list[str]) -> str:
    """Commit(s) and checkpoint hashes of the given sides for the TEST_LOG line."""
    commits = list(dict.fromkeys(sides[n]["commit"][:10] for n in names))
    hashes = [f"s{sides[n]['seed']}:{sides[n]['sha256'][:12]}" for n in names if sides[n]["sha256"]]
    return " ".join(commits) + (f" ckpt {', '.join(hashes)}" if hashes else "")


# --------------------------------------------------------------------------------------------
# one plan
# --------------------------------------------------------------------------------------------


def _clean_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """The caller's environment without Python path overrides and without any ``KELPOD_*``
    variable (so an operator's ``KELPOD_SEG_CHECKPOINT`` cannot leak into a side that did not
    declare it), CPU only, then the side's declared variables."""
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("PYTHONPATH", "VIRTUAL_ENV") and not k.startswith("KELPOD_")
    }
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    env["CUDA_VISIBLE_DEVICES"] = ""  # the reference node is a CPU node
    env.update(extra or {})
    return env


def _ifc_reopens(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        import ifcopenshell

        f = ifcopenshell.open(str(path))
        return len(f.by_type("IfcWall")) > 0 and len(f.by_type("IfcSpace")) > 0
    except Exception:  # noqa: BLE001
        return False


def physical_cores() -> list[list[int]]:
    """Usable logical CPUs grouped by physical core (hyperthread siblings together)."""
    allowed = sorted(os.sched_getaffinity(0))
    groups: dict[str, list[int]] = {}
    for c in allowed:
        f = Path(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list")
        key = f.read_text().strip() if f.is_file() else str(c)
        groups.setdefault(key, []).append(c)
    return sorted(groups.values())


def _pin_worker(slots, cores_per_plan: int) -> None:
    """Pool initializer: give this worker its own ``cores_per_plan`` physical cores (all their
    hyperthreads; inherited by the pipeline subprocess), so parallel plans do not share cores
    and candidate and baseline run under the same conditions."""
    cores = physical_cores()
    k = slots.get()
    mine = [c for g in cores[k * cores_per_plan : (k + 1) * cores_per_plan] for c in g]
    if mine:
        os.sched_setaffinity(0, mine)


def validate_tolerant(graph) -> tuple[object, list[str]]:
    """Validate a candidate's graph with main's strict PlanGraph, after dropping fields main's
    contract does not know (a candidate may extend the contract backwards-compatibly). Returns
    (PlanGraph, dropped field paths such as ``rooms[].exterior``). Only ``extra_forbidden``
    errors are repaired; every known field is validated as before, so anything else still raises
    ValidationError (counted as a crash of that plan). Never used for ground truth."""
    from pydantic import ValidationError

    from kelpod.contracts import PlanGraph

    dropped: list[str] = []
    for _ in range(5):  # nested unknown fields surface level by level
        try:
            return PlanGraph.model_validate(graph), dropped
        except ValidationError as e:
            extra = [x["loc"] for x in e.errors() if x["type"] == "extra_forbidden"]
            if not extra or len(extra) != len(e.errors()):
                raise
            for loc in extra:
                node = graph
                for k in loc[:-1]:
                    node = node[k]
                node.pop(loc[-1], None)
                dropped.append(
                    "".join("[]" if isinstance(k, int) else f".{k}" for k in loc).lstrip(".")
                )
    return PlanGraph.model_validate(graph), dropped


def crash_row(task: dict, error: str) -> dict:
    """Row of a plan that crashed in the evaluator itself (scored as a crash, not a shard failure)."""
    from kelpod.evaluation.panel import plan_panel, proxy_panel, scalefree_panel

    row = {k: task[k] for k in ("split", "id", "side")}
    if task["gt"]:
        from kelpod.contracts import PlanGraph

        gt = PlanGraph.model_validate(json.loads(Path(task["gt"]).read_text())["graph"])
        score = scalefree_panel if task.get("scoring") == "scale-free" else plan_panel
        row["panel"] = score(None, gt, runtime_s=None, ifc_ok=False)
        row["diag"] = diagnostic_row(None, gt, task.get("scoring"), {})
    else:
        row["panel"] = proxy_panel(None, runtime_s=None, ifc_ok=False)
    row["error"] = error
    return row


def diagnostic_row(pred, gt, scoring: str | None, diag: dict) -> dict:
    """Per-plan inputs of the diagnostic aggregates (never used by a decision rule)."""
    out = {"min_iou": diag.get("min_iou"), "scale_source": None, "scale_err": None}
    if pred is not None:
        out["scale_source"] = str(getattr(pred.scale_source, "value", pred.scale_source))
        if scoring != "scale-free" and gt.m_per_px:
            # pred and GT may be rasterised at different sizes: compare the physical page height
            gt_h, pr_h = gt.m_per_px * gt.image_height_px, pred.m_per_px * pred.image_height_px
            out["scale_err"] = abs(pr_h / gt_h - 1.0)
    return out


def run_task(task: dict) -> dict:
    """Run one worktree on one input and score it (runs in a pool worker)."""
    from kelpod.contracts import PlanGraph
    from kelpod.evaluation.panel import plan_panel, proxy_panel, scalefree_panel

    src = Path(task["input"])
    work = Path(tempfile.mkdtemp(prefix="kelpod-locked-"))
    res_dir = Path(tempfile.mkdtemp(prefix="kelpod-locked-res-"))
    name = "plan" + src.suffix.lower()
    shutil.copyfile(src, work / name)  # ONLY the input file
    out = res_dir / "result.json"
    row = {k: task[k] for k in ("split", "id", "side")}
    try:
        try:
            subprocess.run(
                [task["python"], "-I", str(RUNNER), name, str(out), *task.get("args", [])],
                cwd=work,
                env=_clean_env(task.get("env")),
                timeout=TIMEOUT_S,
                capture_output=True,
                check=False,
            )
            result = json.loads(out.read_text()) if out.is_file() else {"ok": False}
            if not out.is_file():
                result["error"] = "runner wrote no result"
        except subprocess.TimeoutExpired:
            result = {"ok": False, "error": f"timeout after {TIMEOUT_S} s"}
        pred = None
        if result.get("ok"):
            try:
                pred, dropped = validate_tolerant(result["graph"])
                if dropped:
                    row["dropped_fields"] = sorted(set(dropped))
            except Exception as e:  # invalid even after dropping unknown fields: a crash
                result = {"ok": False, "error": f"invalid result: {str(e)[:300]}"}
        if pred is not None:
            if pred.scale_source == "ground_truth":
                row["rejected"] = "scale_source == ground_truth"
                pred = None
        ifc_ok = _ifc_reopens(work / "model.ifc") if pred is not None else False
        runtime = result.get("runtime_s") if pred is not None else None
        if task.get("label"):  # real-dev: agent-labelled real plan (rule b)
            from kelpod.evaluation.realdev import realdev_panel

            lab = json.loads(Path(task["label"]).read_text())
            graphs = []
            for g in result.get("graphs") or ([result["graph"]] if result.get("ok") else []):
                try:
                    graphs.append(validate_tolerant(g)[0])
                except Exception:  # an invalid graph is no graph
                    pass
            graphs = (
                [g for g in graphs if g.scale_source != "ground_truth"] if pred is not None else []
            )
            ifc = ifc_ok if (work / "model.ifc").is_file() else None
            row["panel"] = realdev_panel(
                graphs, lab, task.get("plan"), runtime_s=runtime, ifc_ok=ifc
            )
        elif task["gt"]:
            gt = PlanGraph.model_validate(json.loads(Path(task["gt"]).read_text())["graph"])
            score = scalefree_panel if task.get("scoring") == "scale-free" else plan_panel
            diag: dict = {}
            row["panel"] = score(pred, gt, runtime_s=runtime, ifc_ok=ifc_ok, diag=diag)
            row["diag"] = diagnostic_row(pred, gt, task.get("scoring"), diag)
        else:
            row["panel"] = proxy_panel(pred, runtime_s=runtime, ifc_ok=ifc_ok)
        if not result.get("ok"):
            row["error"] = result.get("error", "?")
    finally:
        shutil.rmtree(work, ignore_errors=True)
        shutil.rmtree(res_dir, ignore_errors=True)
    return row


# --------------------------------------------------------------------------------------------
# splits
# --------------------------------------------------------------------------------------------


def available_splits(
    manifests: dict, wanted: list[str] | None, rule: str = "default"
) -> tuple[list[dict], list[str]]:
    """Runnable splits (as descriptors) and notes about skipped ones."""
    from kelpod.evaluation.splits import LOCKED_FAMILIES, RETIRED_STATUS, split_data_dir

    notes, out = [], []
    names = wanted or [n for n, m in manifests.items() if m.get("family") in LOCKED_FAMILIES]
    if wanted is None:
        names.append("fresh")
        # retired splits (e.g. test-synth, held-out style v1) are not run unless asked for by name
        for n in [n for n in names if manifests.get(n, {}).get("status") == RETIRED_STATUS]:
            names.remove(n)
            notes.append(f"{n}: retired, not run by default (--splits {n} runs it for an audit)")
        if rule == "b":
            names.append("real-dev")  # rule b needs the real dev plans (docs/EVAL_PROTOCOL.md §4)
    for n in names:
        if n == "fresh":
            out.append({"split": "fresh", "family": "fresh", "kind": "synth"})
            continue
        m = manifests.get(n)
        if m is None:
            notes.append(f"{n}: no manifest, skipped")
        elif m["status"] not in ("frozen", RETIRED_STATUS):
            notes.append(f"{n}: {m['status']} ({m.get('note', '')}), skipped")
        elif not split_data_dir(m).is_dir():
            notes.append(f"{n}: data directory {split_data_dir(m)} missing, skipped")
        else:
            out.append({"split": n, "family": m["family"], "kind": m["kind"], "manifest": m})
    return out, notes


def split_items(desc: dict, fresh_dir: Path | None, limit: int | None) -> list[dict]:
    """(id, input path, gt path or None) for every item of a split."""
    from kelpod.evaluation.splits import split_data_dir

    if desc["split"] == "fresh":
        items = sorted(json.loads((fresh_dir / "items.json").read_text()), key=lambda i: i["id"])
        rows = [
            {"id": i["id"], "input": fresh_dir / i["id"] / "plan.pdf",
             "gt": fresh_dir / i["id"] / "ground_truth.json"}
            for i in items
        ]  # fmt: skip
    else:
        m = desc["manifest"]
        d = split_data_dir(m)
        if m["kind"] == "real-labelled":
            from kelpod.evaluation.realdev import expand_items

            rows = expand_items(m)
        elif m["kind"] in ("synth", "dataset"):
            rows = [
                {"id": i["id"], "input": d / i["id"] / m["input_file"],
                 "gt": d / i["id"] / m["gt_file"], "scoring": m.get("scoring", "metric")}
                for i in m["items"]
            ]  # fmt: skip
        else:  # proxy / sealed without annotations: the item is the input file
            exts = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}
            rows = [
                {"id": i["id"], "input": d / i["id"], "gt": None}
                for i in m["items"]
                if Path(i["id"]).suffix.lower() in exts
            ]
    return rows[:limit] if limit else rows


def _p95_flag(r: dict) -> str:
    if (r["p95_cand"] or 0) < 180:
        return "ok"
    if (r["p95_base"] or 0) >= 180:
        return "over 180 s, baseline too (relative rule applies)"
    return "OVER 180 s"


def build_fresh(cand_commit: str, base_commit: str, n: int, workers: int, d: Path) -> Path:
    from kelpod.evaluation.splits import FRESH, fresh_params, generate_synth

    p = fresh_params(cand_commit, base_commit, n)
    d.mkdir(parents=True, exist_ok=True)
    items = generate_synth(p["seeds"], p["degrades"], FRESH["style"], d, workers)
    (d / "items.json").write_text(json.dumps(items))
    (d / "params.json").write_text(json.dumps({k: p[k] for k in ("digest",)}))
    return d


# --------------------------------------------------------------------------------------------
# aggregation and reporting
# --------------------------------------------------------------------------------------------


def _mean(vals):
    vals = [v for v in vals if v is not None]
    return statistics.fmean(vals) if vals else None


def _p95(vals):
    vals = sorted(v for v in vals if v is not None)
    if not vals:
        return None
    import numpy as np

    return float(np.percentile(vals, 95))


def _seed_for(*parts: str) -> int:
    return int(hashlib.sha256("/".join(parts).encode()).hexdigest()[:12], 16)


def compare(rows: list[dict], splits: list[dict], pairs: list, commits: dict) -> dict:
    """Per split and per (key, candidate side, baseline side): Δ with CI for every panel metric.
    Paired bootstrap over the plans the two sides share. ``commits[key]`` seeds the bootstrap."""
    from kelpod.evaluation.diagnostics import diagnostic_aggregates
    from kelpod.evaluation.panel import METRICS, PROXY_METRICS
    from kelpod.evaluation.realdev import REALDEV_METRICS
    from kelpod.evaluation.stats import compare_metric

    by, dby = {}, {}
    for r in rows:
        by.setdefault((r["split"], r["side"]), {})[r["id"]] = r["panel"]
        dby.setdefault((r["split"], r["side"]), {})[r["id"]] = r.get("diag")
    out: dict = {}
    for side, cside, bside in pairs:
        res = {}
        for s in splits:
            name = s["split"]
            metrics = (
                REALDEV_METRICS if s["kind"] == "real-labelled"
                else PROXY_METRICS if s["kind"] in ("proxy", "sealed") else METRICS
            )  # fmt: skip
            b, c = by.get((name, bside), {}), by.get((name, cside), {})
            ids = sorted(set(b) & set(c))
            deltas, kinds = {}, {}
            for m, (direction, kind) in metrics.items():
                deltas[m] = compare_metric(
                    m, direction, kind, [c[i][m] for i in ids], [b[i][m] for i in ids],
                    seed=_seed_for(name, m, commits[side], commits["base"]),
                )  # fmt: skip
                kinds[m] = (direction, kind)
            res[name] = {
                "n": len(ids),
                "deltas": deltas,
                "kinds": kinds,
                "p95_cand": _p95([c[i]["runtime_s"] for i in ids]),
                "p95_base": _p95([b[i]["runtime_s"] for i in ids]),
                "family": s["family"],
                "kind": s["kind"],
                "ids": ids,
                "c": c,
                "b": b,
                "diagnostics": diagnostic_aggregates(
                    s["kind"],
                    [(c[i], dby[(name, cside)].get(i)) for i in ids],
                    [(b[i], dby[(name, bside)].get(i)) for i in ids],
                ),
            }
        out[side] = res
    return out


def primary_of(res: dict, test_real_pages: int) -> tuple[list[str], str]:
    fam = {n: r["family"] for n, r in res.items()}
    if test_real_pages >= 40 and "test-real" in fam.values():
        return [n for n, f in fam.items() if f == "test-real"], "test-real"
    names = [n for n, f in fam.items() if f in ("test-ood", "fresh")]
    return names, "test-ood + fresh"


def pooled(res: dict, names: list[str], side: str, commits: dict) -> dict:
    from kelpod.evaluation.panel import METRICS
    from kelpod.evaluation.stats import compare_metric

    out = {}
    for m, (direction, kind) in METRICS.items():
        cs, bs = [], []
        for n in names:
            r = res[n]
            cs += [r["c"][i][m] for i in r["ids"]]
            bs += [r["b"][i][m] for i in r["ids"]]
        out[m] = compare_metric(
            m, direction, kind, cs, bs, seed=_seed_for("primary", m, commits[side], commits["base"])
        )
    return out


def seed_rule(sides_info: dict, passed: dict[str, bool], heads: dict):
    """Rule 5: a trained candidate (one with checkpoints) needs at least 2 distinct training
    seeds, and the promotion rule must hold for every seed, i.e. for the worse one."""
    from kelpod.evaluation.stats import RuleResult

    sides = list(passed)
    worse = min(sides, key=lambda s: heads[s][0])
    trained = [s for s in sides if sides_info[s]["sha256"]]
    n_seeds = len({sides_info[s]["sha256"] for s in trained})
    held = sum(bool(passed[s]) for s in sides)
    worse_txt = f"worse seed: {worse} ({side_label(sides_info[worse])}), {heads[worse][1]}"
    if trained and n_seeds < 2:
        return RuleResult(
            "5 seed stability", False,
            f"trained model with {n_seeds} declared checkpoint(s); at least 2 training seeds "
            f"are needed. {worse_txt}",
        )  # fmt: skip
    if len(sides) > 1:
        return RuleResult(
            "5 seed stability", held == len(sides),
            f"rule held for {held} of {len(sides)} seeds (must hold for the worse seed); "
            f"{worse_txt}",
        )  # fmt: skip
    return RuleResult("5 seed stability", None, "report only: one candidate, no checkpoints")


def primary_headline(res_side: dict, test_real_pages: int, side: str, commits: dict):
    """(sort key, text) of Δ correct-closed on the primary split; without a primary split in the
    run (smoke/val), pooled over all splits of the run, so seeds can still be ranked."""
    names, _ = primary_of(res_side, test_real_pages)
    label = "+".join(names)
    if not names:
        names = [n for n, r in res_side.items() if r["family"] != "real-dev"]
        label = "all splits, no primary in this run: " + "+".join(names)
    if not names:
        return (0.0, 0.0), "n/a (no split)"
    d = pooled(res_side, names, side, commits)["correct_closed"]
    if d.delta is None:
        return (0.0, 0.0), f"n/a ({label})"
    return (d.delta, d.lo), f"{d.delta:+.3f} [{d.lo:+.3f}, {d.hi:+.3f}] ({label})"


def realdev_headline(res_side: dict):
    """(sort key, text) of rule b: mean Δ room IoU and Δ closure on the real-dev items."""
    r = res_side.get("real-dev")
    if r is None:
        return (0.0, 0.0), "n/a (no real-dev)"
    d = {m: r["deltas"][m] for m in ("room_iou", "closure")}
    if any(x.delta is None for x in d.values()):
        return (0.0, 0.0), "n/a (real-dev)"
    return (d["room_iou"].delta, d["closure"].delta), (
        f"real-dev Δ room IoU {d['room_iou'].delta:+.3f}, Δ closure {d['closure'].delta:+.3f} "
        f"({r['n']} items)"
    )


def _fmt(v, rel=False):
    if v is None:
        return "–"
    return f"{v:+.1%}" if rel else f"{v:.4f}" if abs(v) < 10 else f"{v:.1f}"


def realdev_items_markdown(r: dict) -> list[str]:
    """Per item panel of real-dev (baseline -> candidate)."""
    cols = ("room_iou", "room_iou_free", "closure", "pred_rooms", "gt_rooms", "scale_error")
    out = ["Per item (baseline -> candidate):", "",
           "| item | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]  # fmt: skip

    def v(x):
        return "–" if x is None else f"{x:.3f}"

    for i in r["ids"]:
        cells = [v(r["b"][i].get(c)) if r["b"][i].get(c) == r["c"][i].get(c)
                 else f"{v(r['b'][i].get(c))} -> {v(r['c'][i].get(c))}" for c in cols]  # fmt: skip
        out.append(f"| {i} | " + " | ".join(cells) + " |")
    return out + [""]


def markdown(res: dict, decisions: dict, meta: dict) -> str:
    from kelpod.evaluation.diagnostics import diagnostics_markdown
    from kelpod.evaluation.stats import regression

    lines = [
        f"## Locked evaluation {meta['date']} ({meta['kind']})",
        "",
        *(
            [
                "- **promotion rule b** (temporary real-plan rule, docs/EVAL_PROTOCOL.md §4): no "
                "regression on the test splits AND real-dev improves with no item worse; real-dev "
                "labels are agent-made, not human-corrected"
            ]
            if meta.get("rule") == "b"
            else []
        ),
        f"- branch `{meta['branch']}`; candidate `{meta['commits']['cand0'][:10]}`, baseline "
        f"`{meta['commits']['base'][:10]}`; {meta['machine']}; {meta['workers']} workers x "
        f"{meta['cores_per_plan']} dedicated physical core(s) per plan",
        f"- splits: {', '.join(f'{n} ({r["n"]})' for n, r in next(iter(res.values())).items())}",
        *[f"- note: {n}" for n in meta["notes"]],
        *[f"- side {s}: {side_label(i)}" for s, i in meta["sides"].items()],
        *[f"- pair {p}" for p in meta["pairs"]],
        "- synthetic splits only say something about synthetic plans, not real scans",
        "",
    ]
    for side, splits in res.items():
        if len(res) > 1:
            lines += [f"### candidate {side} (baseline {meta['pair_base'][side]})", ""]
        for name, r in splits.items():
            lines += [
                f"#### {name} (n = {r['n']}, family {r['family']})",
                "",
                "| metric | baseline | candidate | Δ [95% CI] | rule 3 |",
                "|---|---|---|---|---|",
            ]
            for m, d in r["deltas"].items():
                direction, kind = r["kinds"][m]
                rel = d.relative
                ci = (
                    f"{_fmt(d.delta, rel)} [{_fmt(d.lo, rel)}, {_fmt(d.hi, rel)}]"
                    if d.delta is not None
                    else "–"
                )
                flag = "REGRESSION" if regression(d, direction, kind) else "ok"
                label = m + (" (median)" if d.stat == "median" else "")
                lines.append(f"| {label} | {_fmt(d.base)} | {_fmt(d.cand)} | {ci} | {flag} |")
            lines.append(
                f"| runtime p95 s | {_fmt(r['p95_base'])} | {_fmt(r['p95_cand'])} | | "
                f"{_p95_flag(r)} |"
            )
            lines.append("")
            lines += diagnostics_markdown(r["diagnostics"])
            if r["kind"] == "real-labelled":
                lines += realdev_items_markdown(r)
    lines += ["### Promotion rule (§4)", ""]
    for side, dec in decisions.items():
        for rule in dec["rules"]:
            st = {True: "pass", False: "FAIL", None: "n/a"}[rule["passed"]]
            lines.append(f"- {side} rule {rule['rule']}: **{st}**. {rule['detail']}")
    lines += ["", f"**Decision: {meta['decision']}**", "", "### Run configs (kelpod-run.toml)", ""]
    for wt, c in meta["run_configs"].items():
        lines.append(f"- `{wt}` ({c['state']}): {c['summary']}")
        if c["text"]:
            lines += ["", "```toml", c["text"].rstrip("\n"), "```", ""]
    lines.append("")
    return "\n".join(lines)


def append_log(path: Path, line: str) -> None:
    """Append-only: never rewrites existing lines."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.stat().st_size == 0:
        with open(path, "a") as f:
            f.write("# Locked-run log (append-only, docs/EVAL_PROTOCOL.md §5)\n\n" + LOG_HEADER)
    with open(path, "a") as f:
        f.write(line.rstrip("\n") + "\n")


def locked_runs_of(path: Path, branch: str) -> int:
    if not path.exists():
        return 0
    n = 0
    for line in path.read_text().splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 3 and cells[1] == "locked" and cells[2] == branch:
            n += 1
    return n


# --------------------------------------------------------------------------------------------
# verify mode
# --------------------------------------------------------------------------------------------


def verify(training: list[Path]) -> int:
    from kelpod.evaluation.splits import check_training_overlap, load_manifests, verify_manifest

    manifests = load_manifests(HERE)
    problems = []
    for name, m in manifests.items():
        p = verify_manifest(m)
        problems += p
        n_files = sum(len(i.get("files") or [1]) for i in m.get("items", []))
        state = "OK" if not p else f"{len(p)} problem(s)"
        print(f"{name}: {m['status']}, {m.get('n_items', 0)} items, {n_files} files: {state}")
    found = sorted((HERE / "training" / "manifests").glob("*.json")) + list(training)
    overlap = check_training_overlap(found, manifests)
    print(f"training manifests checked: {len(found)}; overlap problems: {len(overlap)}")
    for p in problems + overlap:
        print("FAIL:", p)
    return 1 if problems or overlap else 0


# --------------------------------------------------------------------------------------------
# phases: plan -> worker (one shard each, any node) -> merge
# --------------------------------------------------------------------------------------------

PLAN_FILE = "plan.json"
MERGED_MARK = "MERGED"
DECISION_FILE = "decision.json"
STAGING = "kelpod-ckpt-staging"


def _digest(obj: dict) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def _write_json_atomic(path: Path, obj) -> None:
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def shard_path(run_dir: Path, k: int) -> Path:
    return run_dir / f"shard-{k:03d}.json"


def load_plan(run_dir: Path) -> dict:
    plan = json.loads((run_dir / PLAN_FILE).read_text())
    body = {k: v for k, v in plan.items() if k != "digest"}
    if _digest(body) != plan["digest"]:
        raise SystemExit(f"FAIL: {run_dir / PLAN_FILE} was modified after planning")
    return plan


def assign_shards(tasks: list[dict], shards: int) -> None:
    """All sides of one plan go to the same shard (same node, paired runtimes); plans are dealt
    round-robin so every shard gets the same mix of splits. Adds ``shard`` to every task."""
    groups: dict[tuple[str, str], int] = {}
    for t in tasks:
        t["shard"] = groups.setdefault((t["split"], t["id"]), len(groups)) % shards


def plan_phase(args, run_dir: Path) -> int:
    """Resolve configs, check manifests/hashes/budget, build fresh, write ``plan.json``."""
    from kelpod.evaluation import run_config as rc
    from kelpod.evaluation.splits import LOCKED_FAMILIES, load_manifests, verify_manifest

    smoke = args.smoke or args.limit is not None
    manifests = load_manifests(HERE)
    splits, notes = (
        available_splits(manifests, args.splits, "b")
        if args.rule == "b"
        else available_splits(manifests, args.splits)
    )
    if args.rule == "b" and not any(s["split"] == "real-dev" for s in splits):
        print("FAIL: --rule b needs the real-dev split (frozen manifest and data present)")
        return 2
    families = {s["family"] for s in splits}
    locked = bool(families & set(LOCKED_FAMILIES))
    kind = "smoke" if smoke else "locked" if locked else "val"
    if kind == "locked":
        used = locked_runs_of(args.log, args.branch)
        if used >= 2:
            print(f"FAIL rule 6: {used} locked runs already logged for {args.branch}")
            return 3
    for s in splits:
        if "manifest" in s:
            bad = verify_manifest(s["manifest"])
            if bad:
                print("\n".join(bad))
                print("FAIL: frozen split does not match its manifest")
                return 2
    test_real = manifests.get("test-real", {})
    test_real_pages = test_real.get("n_items", 0) if test_real.get("status") == "frozen" else 0

    baseline = args.baseline.resolve()
    cands = [c.resolve() for c in (args.candidate, *args.extra_candidate)]
    configs, problems = load_run_configs(baseline, cands, manifests, kind, notes)
    if problems:
        print("\n".join(f"FAIL: {p}" for p in problems))
        print("FAIL: run config integrity (kelpod-run.toml); nothing was run")
        return 2
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / PLAN_FILE).exists():
        print(f"FAIL: {run_dir} already holds a plan; use a new run directory")
        return 2
    staging = run_dir / STAGING  # inside the shared run directory: every node reads it
    try:
        sides_info = build_sides(baseline, cands, configs, staging)
    except rc.RunConfigError as exc:
        shutil.rmtree(staging, ignore_errors=True)
        print(f"FAIL: {exc}")
        return 2
    pairs = pair_sides(sides_info)
    pythons = {s: i["python"] for s, i in sides_info.items()}
    commits = {s: i["commit"] for s, i in sides_info.items()}
    commits["base"] = commits[base_sides(sides_info)[0]]
    # bootstrap seeds: per pair, so two seeds with the same commit still draw different resamples
    seed_commits = {k: commits[c] + ("" if b == "base" else f"/{b}") for k, c, b in pairs} | {
        "base": commits["base"]
    }
    order = list(dict.fromkeys(x for _, c, b in pairs for x in (b, c)))  # base k, cand k, ...

    fresh_dir = None
    if any(s["split"] == "fresh" for s in splits):
        from kelpod.evaluation.splits import FRESH

        n = args.fresh_n or (min(args.limit, FRESH["n"]) if args.limit else FRESH["n"])
        t0 = time.time()
        fresh_dir = build_fresh(
            commits["cand0"], commits["base"], n, args.workers, run_dir / "fresh"
        )
        print(f"fresh: {n} plans generated in {time.time() - t0:.0f} s", flush=True)

    tasks = []
    for s in splits:
        for it in split_items(s, fresh_dir, args.limit):
            for side in order:  # interleaved: paired baseline and candidate run back to back
                tasks.append({
                    "split": s["split"], "id": it["id"], "side": side, "python": pythons[side],
                    "input": str(it["input"]), "gt": str(it["gt"]) if it["gt"] else None,
                    "scoring": it.get("scoring", "metric"),
                    "args": sides_info[side]["args"]
                    + (["--all-plans", "1"] if it.get("all_plans") else []),
                    "env": sides_info[side]["env"],
                    **({"label": it["label"], "plan": it["plan"]} if it.get("label") else {}),
                })  # fmt: skip
    assign_shards(tasks, args.shards)
    body = {
        "version": 1,
        "kind": kind,
        "smoke": smoke,
        "rule": args.rule,
        "branch": args.branch,
        "log": str(args.log.resolve()),
        "limit": args.limit,
        "notes": notes,
        "test_real_pages": test_real_pages,
        "splits": [{k: s[k] for k in ("split", "family", "kind")} for s in splits],
        "sides": sides_info,
        "pairs": pairs,
        "commits": commits,
        "seed_commits": seed_commits,
        "run_configs": {
            str(wt): {"state": c.state, "summary": c.summary(), "text": c.text}
            for wt, c in configs.items()
        },
        "cores_per_plan": args.cores_per_plan,
        "shards": args.shards,
        "plan_job_id": args.job_id,
        "tasks": tasks,
    }
    _write_json_atomic(run_dir / PLAN_FILE, {**body, "digest": _digest(body)})
    print(f"plan: {len(tasks)} runs in {args.shards} shard(s), run dir {run_dir}", flush=True)
    return 0


def worker_phase(run_dir: Path, shard: int, workers: int | None) -> int:
    """Run one shard of the plan with the pinned 1-core-per-plan runner; write its raw results."""
    import multiprocessing as mp
    import platform

    plan = load_plan(run_dir)
    if not 0 <= shard < plan["shards"]:
        print(f"FAIL: shard {shard} not in 0..{plan['shards'] - 1}")
        return 2
    out = shard_path(run_dir, shard)
    if out.exists():
        print(f"shard {shard} already has a result file; not running it again")
        return 0
    cpp = plan["cores_per_plan"]
    n_cores = len(physical_cores())
    workers = workers or max(1, n_cores // cpp)
    if workers * cpp > n_cores:
        print(f"FAIL: {workers} workers x {cpp} > {n_cores} physical cores")
        return 2
    tasks = [t for t in plan["tasks"] if t["shard"] == shard]
    print(f"shard {shard}: {len(tasks)} runs on {workers} workers", flush=True)
    rows = []
    t0 = time.time()
    slots = mp.Manager().Queue()
    for k in range(workers):
        slots.put(k)
    with ProcessPoolExecutor(workers, initializer=_pin_worker, initargs=(slots, cpp)) as ex:
        futs = [ex.submit(run_task, t) for t in tasks]
        for k, fu in enumerate(as_completed(futs), 1):
            try:
                rows.append(fu.result())
            except Exception as e:  # evaluator error on one plan: that plan crashes, shard goes on
                t = tasks[futs.index(fu)]
                print(f"  plan {t['split']}/{t['id']}/{t['side']} failed: {e!r}", flush=True)
                rows.append(crash_row(t, f"evaluator error: {str(e)[:300]}"))
            if k % 50 == 0 or k == len(futs):
                print(f"  {k}/{len(futs)} ({time.time() - t0:.0f} s)", flush=True)
    _write_json_atomic(out, {
        "plan_digest": plan["digest"], "shard": shard, "n_tasks": len(tasks), "rows": rows,
        "checkpoint_problems": staged_checkpoints_changed(plan["sides"]),
        "machine": f"{platform.node()} {platform.machine()}, {os.cpu_count()} cpus",
        "node": platform.node(), "workers": workers, "seconds": round(time.time() - t0, 1),
        "job_id": os.environ.get("SLURM_JOB_ID", "-"),
        "array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
        "complete": True,
    })  # fmt: skip
    return 0


def collect_shards(run_dir: Path, plan: dict) -> tuple[list[dict], list[dict], list[str]]:
    """(rows in plan order, shard headers, problems). Every shard must exist and be complete, and
    every expected (split, id, side) must be present exactly once, in its own shard."""
    problems, rows, heads = [], [], []
    expected = {(t["split"], t["id"], t["side"]): t["shard"] for t in plan["tasks"]}
    for k in range(plan["shards"]):
        p = shard_path(run_dir, k)
        if not p.is_file():
            problems.append(f"shard {k} missing ({p.name}): its job failed or has not finished")
            continue
        try:
            sh = json.loads(p.read_text())
        except ValueError:
            problems.append(f"shard {k}: unreadable result file")
            continue
        if not sh.get("complete") or sh.get("shard") != k:
            problems.append(f"shard {k}: incomplete or mislabelled result file")
            continue
        if sh.get("plan_digest") != plan["digest"]:
            problems.append(f"shard {k}: made for a different plan")
            continue
        if sh["checkpoint_problems"]:
            problems += [f"shard {k}: {c}" for c in sh["checkpoint_problems"]]
        heads.append({h: v for h, v in sh.items() if h != "rows"})
        rows += [dict(r, _shard=k) for r in sh["rows"]]
    extra = {p.name for p in run_dir.glob("shard-*.json")} - {
        shard_path(run_dir, k).name for k in range(plan["shards"])
    }
    problems += [f"unexpected result file {n}" for n in sorted(extra)]
    got = Counter((r["split"], r["id"], r["side"]) for r in rows)
    problems += [f"duplicate result {k}" for k, n in sorted(got.items()) if n > 1]
    problems += [
        f"missing result {k}"
        for k in sorted(expected)
        if k not in got and shard_path(run_dir, expected[k]).is_file()
    ][:20]
    problems += [f"unexpected result {k}" for k in sorted(got) if k not in expected]
    problems += [
        f"result {(r['split'], r['id'], r['side'])} found in shard {r['_shard']}, planned for "
        f"{expected[(r['split'], r['id'], r['side'])]}"
        for r in rows
        if (r["split"], r["id"], r["side"]) in expected
        and expected[(r["split"], r["id"], r["side"])] != r["_shard"]
    ]
    order = {k: i for i, k in enumerate(expected)}
    rows = [{k: v for k, v in r.items() if k != "_shard"} for r in rows]
    rows.sort(key=lambda r: order.get((r["split"], r["id"], r["side"]), 0))
    return rows, heads, problems


def shard_jobs_text(plan: dict, heads: list[dict], merge_job: str) -> str:
    """Job ids for the TEST_LOG line; the old single-process format when nothing was parallel."""
    ids = [h["job_id"] for h in heads]
    if len(heads) == 1 and ids[0] == plan["plan_job_id"] == merge_job:
        return merge_job
    arrays = sorted({h["array_job_id"] for h in heads if h["array_job_id"]})
    shards = (
        f"array {','.join(arrays)} x{len(heads)}" if arrays else f"jobs {','.join(sorted(ids))}"
    )
    return f"merge {merge_job}, plan {plan['plan_job_id']}, shards {shards}"


def check_phase(run_dir: Path, require_pass: bool = False) -> int:
    """Final-state check from files only (Slurm accounting may be down): the plan is intact, every
    shard result is present and complete, the merge ran (MERGED + decision.json for this plan) and
    its log line is in the log. Exit 0 = the merge's own exit code was 0 (and, with
    ``require_pass``, the decision is a locked PASS); 1 = promotion rule not met; 2 = no valid
    finished run. A run that did not finish can never return 0."""
    try:
        plan = load_plan(run_dir)
    except (OSError, ValueError, SystemExit) as e:
        print(f"FAIL: no valid plan in {run_dir}: {e}")
        return 2
    _, _, problems = collect_shards(run_dir, plan)
    dp = run_dir / DECISION_FILE
    if not dp.is_file() or not (run_dir / MERGED_MARK).is_file():
        problems.append("merge did not finish: no decision file (merge job failed or never ran)")
    else:
        try:
            dec = json.loads(dp.read_text())
        except ValueError:
            dec = {}
        if dec.get("plan_digest") != plan["digest"] or "exit_code" not in dec:
            problems.append("decision file is not for this plan")
        else:
            log = Path(dec.get("log", ""))
            lines = log.read_text().splitlines() if log.is_file() else []
            if not dec.get("log_line") or dec["log_line"] not in lines:
                problems.append("decision's TEST_LOG line is not in the log")
            if require_pass and not (
                dec.get("kind") == "locked"
                and dec.get("decision") == "PASS"
                and dec["exit_code"] == 0
            ):
                problems.append(f"decision is {dec.get('decision')!r}, not a locked PASS")
    if problems:
        rc = 1 if all("not a locked PASS" in p for p in problems) else 2
        print("\n".join(f"FAIL: {p}" for p in problems))
        return rc
    return int(dec["exit_code"])


def merge_phase(run_dir: Path, job_id: str) -> int:
    """Check the shard results, then the same statistics, tables, decision and log as always."""

    from kelpod.evaluation.stats import GENERALISATION_SPLITS, RuleResult, decide

    plan = load_plan(run_dir)
    if (run_dir / MERGED_MARK).exists():
        print(f"FAIL: {run_dir} was already merged (budget and log are counted once)")
        return 2
    rule = plan.get("rule", "default")
    kind, smoke, branch, log = plan["kind"], plan["smoke"], plan["branch"], Path(plan["log"])
    if kind == "locked":
        used = locked_runs_of(log, branch)
        if used >= 2:
            print(f"FAIL rule 6: {used} locked runs already logged for {branch}")
            return 3
    rows, heads, problems = collect_shards(run_dir, plan)
    if problems:
        print("\n".join(f"FAIL: {p}" for p in problems))
        print("FAIL: shard results are not complete; nothing was merged or logged")
        return 2

    splits, pairs, commits = plan["splits"], [tuple(p) for p in plan["pairs"]], plan["commits"]
    seed_commits, sides_info = plan["seed_commits"], plan["sides"]
    test_real_pages, notes = plan["test_real_pages"], list(plan["notes"])
    keys = [k for k, _, _ in pairs]
    dropped = Counter(f for r in rows for f in r.get("dropped_fields", []))
    if dropped:
        notes.append(
            "candidate result fields unknown to main's contract, dropped before scoring: "
            + ", ".join(f"{f} ({n} plans)" for f, n in sorted(dropped.items()))
        )
    rejected = [r for r in rows if r.get("rejected")]
    res = compare(rows, splits, pairs, seed_commits)
    decisions = {}
    for side in keys:
        names, label = primary_of(res[side], test_real_pages)
        deltas = {n: r["deltas"] for n, r in res[side].items()}
        kinds = {n: r["kinds"] for n, r in res[side].items()}
        fams = {n: r["family"] for n, r in res[side].items()}
        primary = "primary"
        if names:
            deltas[primary] = pooled(res[side], names, side, seed_commits)
            kinds[primary] = kinds[names[0]]
        fam_deltas = {}  # rule 4 counts families, each pooled over its splits (test-ood: 3 splits)
        for fam in sorted(set(fams.values())):
            members = [n for n, f in fams.items() if f == fam]
            if fam in GENERALISATION_SPLITS and members:
                fam_deltas[fam] = pooled(res[side], members, side, seed_commits)
        rule_b = None
        if rule == "b":
            rd = res[side]["real-dev"]
            rule_b = {"cand": rd["c"], "base": rd["b"]}
        dec = decide(
            deltas, kinds, primary=primary, family_deltas=fam_deltas, rule_b=rule_b,
            p95_cand={n: r["p95_cand"] for n, r in res[side].items()},
            p95_base={n: r["p95_base"] for n, r in res[side].items()},
            families=fams, test_real_pages=test_real_pages,
        )  # fmt: skip
        dec.rules[0].detail = f"[{label}: {', '.join(names) or 'none available'}] " + (
            dec.rules[0].detail
        )
        if not names and rule != "b":
            dec.rules[0].passed = False
        if rejected:
            dec.rules.insert(
                0, RuleResult("integrity", False, f"{len(rejected)} result(s) used GT scale")
            )
        decisions[side] = dec
    heads_ = {s: primary_headline(res[s], test_real_pages, s, seed_commits) for s in keys}
    if rule == "b":  # rank seeds by their real-dev gain; keep the primary headline in the text
        heads_ = {
            s: (
                realdev_headline(res[s])[0],
                f"[rule b] {realdev_headline(res[s])[1]}; {heads_[s][1]}",
            )
            for s in keys
        }
    worse = min(keys, key=lambda s: heads_[s][0])
    pair_info = {k: sides_info[c] for k, c, _ in pairs}  # rule 5 counts the candidate's seeds
    rule5 = seed_rule(pair_info, {s: decisions[s].passed for s in keys}, heads_)
    decisions[keys[0]].rules.append(rule5)
    passed = all(d.passed for d in decisions.values())
    decision = (
        f"smoke run, no promotion decision (rule {'met' if passed else 'not met'})"
        if smoke
        else ("PASS" if passed else "FAIL") if kind == "locked"
        else f"val run, no promotion decision (rule {'met' if passed else 'not met'})"
    )  # fmt: skip

    date = datetime.now(UTC).strftime("%Y-%m-%d %H:%M")
    machines = list(dict.fromkeys(h["machine"] for h in heads))
    per = heads[0]["workers"]
    meta = {
        "date": date + " UTC",
        "kind": kind,
        "branch": branch,
        "commits": commits,
        "machine": "; ".join(machines) if len(heads) > 1 else machines[0],
        "workers": (
            per if len(heads) == 1 else f"{sum(h['workers'] for h in heads)} ({len(heads)} shards)"
        ),
        "cores_per_plan": plan["cores_per_plan"],
        "notes": notes + ([f"{len(rejected)} rejected results"] if rejected else []),
        "pairs": [pair_label(sides_info, p) for p in pairs],
        "pair_base": {k: b for k, _, b in pairs},
        "sides": {
            s: {k: v for k, v in i.items() if k not in ("python", "env")}
            for s, i in sides_info.items()
        },
        "run_configs": plan["run_configs"],
        "decision": decision,
        "rule": rule,
        "limit": plan["limit"],
        "shards": [
            {k: h[k] for k in ("shard", "node", "job_id", "array_job_id", "workers", "seconds")}
            for h in heads
        ],
    }
    md = markdown(res, {s: d.to_dict() for s, d in decisions.items()}, meta)
    print(md)
    (run_dir / "comparison.md").write_text(md)
    (run_dir / "results.json").write_text(
        json.dumps(
            {
                "meta": meta,
                "decisions": {s: d.to_dict() for s, d in decisions.items()},
                "deltas": {
                    side: {
                        n: {m: d.to_dict() for m, d in r["deltas"].items()} for n, r in sp.items()
                    }
                    for side, sp in res.items()
                },
                "diagnostics": {
                    side: {n: r["diagnostics"] for n, r in sp.items()} for side, sp in res.items()
                },
                "plans": rows,
            },
            indent=1,
        )
    )
    head = heads_[worse][1]
    if len(keys) > 1:
        head = f"worse seed {worse}: {head}"
    split_list = ", ".join(f"{n} ({r['n']})" for n, r in res[keys[0]].items())
    branch_cell = branch if kind == "locked" else f"{branch} ({kind})"
    short = "PASS" if decision == "PASS" else "FAIL" if decision == "FAIL" else kind
    out_txt = str(run_dir).replace(str(Path.home()), "~")
    append_log(
        log,
        f"| {date} | {kind} | {branch_cell} | {log_cell(sides_info, [c for _, c, _ in pairs])} "
        f"| {log_cell(sides_info, base_sides(sides_info))} "
        f"| {split_list} | {head} | {short} | {shard_jobs_text(plan, heads, job_id)} "
        f"({out_txt}) |",
    )
    log_line = log.read_text().rstrip("\n").splitlines()[-1]
    rc = 2 if rejected else 0 if (passed or kind != "locked") else 1
    _write_json_atomic(run_dir / DECISION_FILE, {
        "plan_digest": plan["digest"], "kind": kind, "smoke": smoke, "branch": branch,
        "decision": short, "passed": bool(passed), "exit_code": rc, "log": str(log),
        "log_line": log_line, "merge_job_id": job_id, "rule": rule,
    })  # fmt: skip
    (run_dir / MERGED_MARK).write_text(date + "\n")
    shutil.rmtree(run_dir / "fresh", ignore_errors=True)
    shutil.rmtree(run_dir / STAGING, ignore_errors=True)
    print(f"results: {run_dir}; log: {log}")
    return rc


# --------------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------------


def _plan_parser(prog_doc: str | None = None) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=prog_doc, formatter_class=argparse.RawTextHelpFormatter
    )
    ap.add_argument("--candidate", type=Path)
    ap.add_argument("--baseline", type=Path)
    ap.add_argument("--branch")
    ap.add_argument("--log", type=Path, default=HERE / "eval" / "TEST_LOG.md")
    ap.add_argument("--splits", nargs="+", help="default: every locked split + fresh")
    ap.add_argument(
        "--rule",
        choices=("default", "b"),
        default="default",
        help="promotion rule: default = EVAL_PROTOCOL §4 rules 2-5; b = temporary real-plan rule "
        "(no regression on the test splits AND real-dev improves; docs/EVAL_PROTOCOL.md §4 rule b)",
    )
    ap.add_argument("--limit", type=int, help="first N plans per split (implies --smoke)")
    ap.add_argument("--smoke", action="store_true", help="log as smoke run; no promotion")
    ap.add_argument("--extra-candidate", type=Path, action="append", default=[],
                    help="same change from another training seed (rule 5)")  # fmt: skip
    ap.add_argument("--cores-per-plan", type=int, default=1,
                    help="dedicated physical cores per run (reference: 1)")  # fmt: skip
    ap.add_argument("--workers", type=int, help="default: usable CPUs // cores-per-plan")
    ap.add_argument("--fresh-n", type=int, default=None)
    ap.add_argument("--out", "--run-dir", dest="out", type=Path,
                    help="run directory (plan, shard results, tables)")  # fmt: skip
    ap.add_argument("--shards", type=int, default=1, help="plan/parallel: number of shards")
    ap.add_argument("--job-id", default=os.environ.get("SLURM_JOB_ID", "-"))
    ap.add_argument("--verify-manifests", action="store_true")
    ap.add_argument("--training-manifests", type=Path, nargs="*", default=[])
    return ap


def _default_run_dir(branch: str) -> Path:
    return (
        Path.home()
        / "kelpod-runs"
        / "locked"
        / (datetime.now(UTC).strftime("%Y%m%d-%H%M%S") + "_" + branch.replace("/", "-"))
    )


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "check":
        ap = argparse.ArgumentParser(prog="locked_eval.py check")
        ap.add_argument("--run-dir", type=Path, required=True)
        ap.add_argument("--require-pass", action="store_true")
        a = ap.parse_args(argv[1:])
        return check_phase(a.run_dir, a.require_pass)
    if argv and argv[0] in ("worker", "merge"):
        ap = argparse.ArgumentParser(prog=f"locked_eval.py {argv[0]}")
        ap.add_argument("--run-dir", type=Path, required=True)
        if argv[0] == "worker":
            ap.add_argument("--shard", type=int, required=True)
            ap.add_argument("--workers", type=int, help="default: usable CPUs // cores-per-plan")
        else:
            ap.add_argument("--job-id", default=os.environ.get("SLURM_JOB_ID", "-"))
        a = ap.parse_args(argv[1:])
        if argv[0] == "worker":
            return worker_phase(a.run_dir, a.shard, a.workers)
        return merge_phase(a.run_dir, a.job_id)

    phase = "plan" if argv and argv[0] == "plan" else "all"
    ap = _plan_parser(__doc__)
    args = ap.parse_args(argv[1:] if phase == "plan" else argv)
    if args.verify_manifests:
        return verify(args.training_manifests)
    n_cores = len(physical_cores())
    if args.workers is None:
        args.workers = max(1, n_cores // args.cores_per_plan)
    if args.workers * args.cores_per_plan > n_cores:
        ap.error(f"{args.workers} workers x {args.cores_per_plan} > {n_cores} physical cores")
    if not (args.candidate and args.baseline and args.branch):
        ap.error("--candidate, --baseline and --branch are needed (or --verify-manifests)")
    if args.shards < 1 or (phase == "all" and args.shards != 1):
        ap.error("--shards must be >= 1 (and 1 without the plan/worker/merge phases)")
    run_dir = (args.out or _default_run_dir(args.branch)).resolve()
    rc_ = plan_phase(args, run_dir)
    if phase == "plan" or rc_:
        return rc_
    # single-process path: plan + local worker + merge
    rc_ = worker_phase(run_dir, 0, args.workers)
    if rc_:
        return rc_
    return merge_phase(run_dir, args.job_id)


if __name__ == "__main__":
    sys.exit(main())
