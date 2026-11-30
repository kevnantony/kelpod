"""scripts/locked_eval.py in phases (plan -> worker shards -> merge): same rows however the plans
are sharded, and the merge refuses a missing, duplicate, unexpected or tampered shard result.
No Slurm and no real pipeline: a fake interpreter returns the ground-truth graph (candidate) or
nothing (baseline)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("locked_eval", ROOT / "scripts" / "locked_eval.py")
le = importlib.util.module_from_spec(spec)
sys.modules["locked_eval"] = le  # pool workers pickle run_task by module name
spec.loader.exec_module(le)

N_PLANS = 5


def _make_plan(tmp_path: Path, shards: int, name: str) -> Path:
    from kelpod.evaluation.synth import generate, save

    cand = tmp_path / "fake-cand"
    cand.write_text('#!/bin/sh\ncp "$GT_RESULT" "$4"\n')
    base = tmp_path / "fake-base"
    base.write_text("#!/bin/sh\nexit 0\n")  # no result file: scored as a crash
    for f in (cand, base):
        f.chmod(0o755)
    tasks = []
    for k in range(N_PLANS):
        d = save(generate(k + 1, 0.0), tmp_path / "items" / f"i{k}")
        graph = json.loads((d / "ground_truth.json").read_text())["graph"]
        graph["scale_source"] = "plan_scale"
        res = tmp_path / f"res{k}.json"
        res.write_text(json.dumps({"ok": True, "graph": graph, "runtime_s": 1.0}))
        for side, py in (("base", base), ("cand0", cand)):
            tasks.append({
                "split": "val-fake", "id": f"i{k}", "side": side, "python": str(py),
                "input": str(d / "plan.pdf"), "gt": str(d / "ground_truth.json"),
                "scoring": "metric", "args": [], "env": {"GT_RESULT": str(res)},
            })  # fmt: skip
    le.assign_shards(tasks, shards)
    info = {"worktree": "/w", "commit": "c" * 40, "python": "x", "python_project": ".",
            "args": [], "env": {}, "seed": None, "sha256": None, "checkpoint": None}  # fmt: skip
    body = {
        "version": 1, "kind": "smoke", "smoke": True, "branch": "eval/test",
        "log": str(tmp_path / name / "TEST_LOG.md"), "limit": None, "notes": [],
        "test_real_pages": 0,
        "splits": [{"split": "val-fake", "family": "val-synth", "kind": "synth"}],
        "sides": {"base": dict(info), "cand0": dict(info)},
        "pairs": [["cand0", "cand0", "base"]],
        "commits": {"base": "c" * 40, "cand0": "c" * 40, "cand0~": "c" * 40},
        "seed_commits": {"cand0": "c" * 40, "base": "c" * 40},
        "run_configs": {}, "cores_per_plan": 1, "shards": shards, "plan_job_id": "-",
        "tasks": tasks,
    }  # fmt: skip
    run = tmp_path / name
    run.mkdir()
    le._write_json_atomic(run / le.PLAN_FILE, {**body, "digest": le._digest(body)})
    return run


def _run(run: Path, shards: int) -> None:
    for k in range(shards):
        workers = max(1, min(2, len(le.physical_cores())))  # gate jobs may have 1 physical core
        assert le.worker_phase(run, k, workers) == 0


def _quality(run: Path) -> dict:
    rows = json.loads((run / "results.json").read_text())["plans"]
    for r in rows:
        r["panel"].pop("runtime_s", None)
    return {(r["split"], r["id"], r["side"]): r["panel"] for r in rows}


def test_sharded_equals_single_shard(tmp_path):
    one = _make_plan(tmp_path, 1, "one")
    three = _make_plan(tmp_path, 3, "three")
    _run(one, 1)
    _run(three, 3)
    assert le.merge_phase(one, "-") == 0
    assert le.merge_phase(three, "7") == 0
    assert _quality(one) == _quality(three)
    assert len(_quality(one)) == 2 * N_PLANS
    # all sides of a plan share a shard
    plan = le.load_plan(three)
    by_plan = {}
    for t in plan["tasks"]:
        by_plan.setdefault(t["id"], set()).add(t["shard"])
    assert all(len(s) == 1 for s in by_plan.values())
    assert len({t["shard"] for t in plan["tasks"]}) == 3
    # the log line carries the job ids; a second merge is refused (budget counted once)
    assert "merge 7, plan -, shards" in (tmp_path / "three" / "TEST_LOG.md").read_text()
    assert le.merge_phase(three, "7") == 2


def test_missing_shard_is_refused(tmp_path, capsys):
    run = _make_plan(tmp_path, 3, "m")
    _run(run, 3)
    le.shard_path(run, 1).unlink()
    assert le.merge_phase(run, "-") == 2
    assert "shard 1 missing" in capsys.readouterr().out
    assert not (tmp_path / "m" / "TEST_LOG.md").exists()


def test_unfinished_and_foreign_shard_are_refused(tmp_path):
    run = _make_plan(tmp_path, 2, "u")
    _run(run, 2)
    p = le.shard_path(run, 0)
    sh = json.loads(p.read_text())
    sh["complete"] = False
    p.write_text(json.dumps(sh))
    assert le.merge_phase(run, "-") == 2
    sh.update(complete=True, plan_digest="other")
    p.write_text(json.dumps(sh))
    assert le.merge_phase(run, "-") == 2


def test_duplicate_and_unexpected_results_are_refused(tmp_path, capsys):
    run = _make_plan(tmp_path, 2, "d")
    _run(run, 2)
    p = le.shard_path(run, 0)
    sh = json.loads(p.read_text())
    sh["rows"].append(sh["rows"][0])
    p.write_text(json.dumps(sh))
    assert le.merge_phase(run, "-") == 2
    assert "duplicate result" in capsys.readouterr().out
    # the same row copied into the wrong shard is a duplicate and misplaced too
    sh["rows"].pop()
    p.write_text(json.dumps(sh))
    q = le.shard_path(run, 1)
    s1 = json.loads(q.read_text())
    s1["rows"].append(sh["rows"][0])
    q.write_text(json.dumps(s1))
    assert le.merge_phase(run, "-") == 2
    out = capsys.readouterr().out
    assert "duplicate result" in out and "planned for" in out
    # an extra result file
    q.write_text(json.dumps({**s1, "rows": s1["rows"][:-1]}))
    le.shard_path(run, 7).write_text("{}")
    assert le.merge_phase(run, "-") == 2
    assert "unexpected result file" in capsys.readouterr().out


def test_modified_plan_is_refused(tmp_path):
    run = _make_plan(tmp_path, 1, "t")
    plan = json.loads((run / le.PLAN_FILE).read_text())
    plan["tasks"][0]["python"] = "/bin/true"
    (run / le.PLAN_FILE).write_text(json.dumps(plan))
    with pytest.raises(SystemExit):
        le.worker_phase(run, 0, 1)


def test_finished_shard_is_not_rerun(tmp_path):
    run = _make_plan(tmp_path, 1, "r")
    _run(run, 1)
    before = le.shard_path(run, 0).read_text()
    assert le.worker_phase(run, 0, 1) == 0
    assert le.shard_path(run, 0).read_text() == before
