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


# --- gate integrity: no PASS without a completed merge decision; tolerant scoring --------------


def _locked_plan(tmp_path, shards, name):
    """Same plan, but kind=locked so that the merge can decide PASS/FAIL."""
    run = _make_plan(tmp_path, shards, name)
    plan = json.loads((run / le.PLAN_FILE).read_text())
    plan.pop("digest")
    plan.update(kind="locked", smoke=False, branch="eval/test")
    le._write_json_atomic(run / le.PLAN_FILE, {**plan, "digest": le._digest(plan)})
    return run


def test_check_refuses_unfinished_runs(tmp_path, capsys):
    run = _make_plan(tmp_path, 2, "c")
    assert le.check_phase(run) == 2  # nothing ran
    _run(run, 2)
    assert le.check_phase(run) == 2  # shards done, merge never ran
    assert "merge did not finish" in capsys.readouterr().out
    le.shard_path(run, 1).unlink()
    assert le.check_phase(run) == 2
    assert "shard 1 missing" in capsys.readouterr().out


def test_check_after_merge_and_require_pass(tmp_path):
    smoke = _make_plan(tmp_path, 2, "s")
    _run(smoke, 2)
    assert le.merge_phase(smoke, "9") == 0
    assert le.check_phase(smoke) == 0
    assert le.check_phase(smoke, require_pass=True) == 1  # a smoke run is never a PASS
    dec = json.loads((smoke / le.DECISION_FILE).read_text())
    assert dec["log_line"] in (tmp_path / "s" / "TEST_LOG.md").read_text().splitlines()
    # a decision whose log line is missing from the log is refused
    (tmp_path / "s" / "TEST_LOG.md").write_text("| other |\n")
    assert le.check_phase(smoke) == 2


def test_failed_merge_decision_file_absent_means_no_pass(tmp_path):
    run = _locked_plan(tmp_path, 1, "l")
    _run(run, 1)
    (run / le.DECISION_FILE).write_text("{}")  # forged / stale file
    assert le.check_phase(run, require_pass=True) == 2


def _fake_sbatch(tmp_path):
    d = tmp_path / "bin"
    d.mkdir(exist_ok=True)
    sb = d / "sbatch"
    sb.write_text("#!/bin/sh\necho 4242\nexit 0\n")  # submits nothing, reports success
    sb.chmod(0o755)
    return d


def _slurm(tmp_path, run):
    import os
    import subprocess

    env = {**os.environ, "PATH": f"{_fake_sbatch(tmp_path)}:{os.environ['PATH']}"}
    return subprocess.run(
        [str(ROOT / "scripts" / "locked_eval_slurm.sh"), "--shards", "2", "--run-dir", str(run),
         "--", "--branch", "eval/test"],
        env=env, capture_output=True, text=True, check=False,
    )  # fmt: skip


def test_slurm_script_refuses_when_merge_never_ran(tmp_path):
    """All jobs 'failed', sbatch --wait still said 0: the script must not exit 0."""
    run = _make_plan(tmp_path, 2, "z")
    r = _slurm(tmp_path, run)
    assert r.returncode != 0, r.stderr
    _run(run, 2)  # shards finished but the merge job was cancelled
    assert _slurm(tmp_path, run).returncode != 0
    assert le.merge_phase(run, "1") == 0  # merge done: files now prove it
    assert _slurm(tmp_path, run).returncode == 0


def test_failing_plan_is_a_crash_not_a_shard_failure(tmp_path, monkeypatch):
    run = _make_plan(tmp_path, 1, "f")
    real = le.run_task

    def boom(t):
        raise RuntimeError("evaluator bug")

    monkeypatch.setattr(le, "run_task", boom)
    monkeypatch.setattr(
        le, "ProcessPoolExecutor", __import__("concurrent.futures").futures.ThreadPoolExecutor
    )
    monkeypatch.setattr(le, "_pin_worker", lambda *a: None, raising=True)
    sh = json.loads((run / le.PLAN_FILE).read_text())
    assert sh["tasks"]
    assert le.worker_phase(run, 0, 1) == 0
    rows = json.loads(le.shard_path(run, 0).read_text())["rows"]
    assert len(rows) == len(sh["tasks"]) and all(r["panel"]["crash"] == 1.0 for r in rows)
    assert all("evaluator error" in r["error"] for r in rows)
    monkeypatch.setattr(le, "run_task", real)


def _tweak_result(tmp_path, k, fn):
    p = tmp_path / f"res{k}.json"
    d = json.loads(p.read_text())
    fn(d["graph"])
    p.write_text(json.dumps(d))


def test_extra_candidate_field_is_scored_and_reported(tmp_path):
    ref = _make_plan(tmp_path, 1, "ref")
    _run(ref, 1)
    assert le.merge_phase(ref, "-") == 0
    run = _make_plan(tmp_path, 1, "x")
    _tweak_result(tmp_path, 0, lambda g: [r.update(zz_future_field=False) for r in g["rooms"]])
    _tweak_result(tmp_path, 1, lambda g: g.update(brand_new_top=1))
    _run(run, 1)
    assert le.merge_phase(run, "-") == 0
    res = json.loads((run / "results.json").read_text())
    note = [n for n in res["meta"]["notes"] if "dropped before scoring" in n]
    assert len(note) == 1 and "rooms[].zz_future_field" in note[0] and "brand_new_top" in note[0]
    # only the plans with extras differ in rows; every panel is as scored without the extra fields
    a, b = _quality(ref), _quality(run)
    assert a == b


def test_invalid_result_is_a_per_plan_crash(tmp_path):
    run = _make_plan(tmp_path, 1, "i")
    _tweak_result(tmp_path, 2, lambda g: g["rooms"][0].update(polygon="not a polygon"))
    _run(run, 1)
    assert le.merge_phase(run, "-") == 0
    rows = {
        (r["id"], r["side"]): r for r in json.loads((run / "results.json").read_text())["plans"]
    }
    bad = rows[("i2", "cand0")]
    assert bad["panel"]["crash"] == 1.0 and "invalid result" in bad["error"]
    assert rows[("i1", "cand0")]["panel"]["crash"] == 0.0


def test_report_has_diagnostic_aggregates(tmp_path):
    """The report gets a diagnostic section (cand = GT graph, base = crash); numbers are shares,
    nothing per plan, and removing the diagnostics from the rows changes no other number."""
    run = _make_plan(tmp_path, 2, "diag")
    _run(run, 2)
    assert le.merge_phase(run, "-") == 0
    res = json.loads((run / "results.json").read_text())
    d = res["diagnostics"]["cand0"]["val-fake"]
    assert d["base"]["fail_any"]["crash"] == 1.0
    assert d["base"]["fail_correct_closed"] == 1.0
    assert d["cand"]["fail_any"]["crash"] == 1.0  # the fake run writes no IFC: ifc_fail
    assert d["cand"]["fail_only"]["crash"] == 1.0
    assert d["base"]["scale_source"]["no result"] == 1.0
    assert d["cand"]["fail_correct_closed"] == 0.0
    assert d["cand"]["scale_source"]["plan_scale"] == 1.0
    assert d["cand"]["scale_error"]["median"] == 0.0
    assert d["cand"]["area_bins"]["<1%"] == 1.0
    assert d["delta"]["fail_any"]["not_closed"] == -1.0
    md = (run / "comparison.md").read_text()
    assert "diagnostic aggregates (reported only" in md
    assert "fails ONLY: room count mismatch" in md
    assert "i0" not in md.split("diagnostic aggregates")[1]  # no per-plan listing
    # old shard results without diagnostic fields: section says so, other numbers identical
    old = _make_plan(tmp_path, 2, "old")
    _run(old, 2)
    for k in range(2):
        p = le.shard_path(old, k)
        sh = json.loads(p.read_text())
        for r in sh["rows"]:
            r.pop("diag")
        p.write_text(json.dumps(sh))
    assert le.merge_phase(old, "-") == 0
    assert "not available" in (old / "comparison.md").read_text()
    assert _quality(old) == _quality(run)
    assert res["deltas"] == json.loads((old / "results.json").read_text())["deltas"]


def test_failure_reasons_are_separated():
    from kelpod.evaluation.diagnostics import failed_conditions, side_aggregate

    ok = {
        "closed": 1.0,
        "room_count_error": 0.0,
        "total_area_error": 0.01,
        "crash": 0.0,
        "ifc_fail": 0.0,
    }
    area = dict(ok, total_area_error=0.05)
    iou = dict(ok)
    both = dict(ok, closed=0.0, room_count_error=0.25)
    assert failed_conditions(ok, {"min_iou": 0.9}) == set()
    assert failed_conditions(area, {"min_iou": 0.9}) == {"total_area"}
    assert failed_conditions(iou, {"min_iou": 0.8}) == {"room_iou"}
    assert failed_conditions(both, {"min_iou": 0.9}) == {"not_closed", "room_count"}
    ok, area, both = (dict(p, correct_closed=c) for p, c in ((ok, 1.0), (area, 0.0), (both, 0.0)))
    agg = side_aggregate(
        [(ok, {"min_iou": 0.9}), (area, {"min_iou": 0.9}), (both, {"min_iou": 0.9})]
    )
    assert agg["fail_any"]["total_area"] == pytest.approx(1 / 3)
    assert agg["fail_only"]["total_area"] == pytest.approx(1 / 3)
    assert agg["fail_only"]["not_closed"] == 0.0 and agg["fail_any"]["not_closed"] == pytest.approx(
        1 / 3
    )
    assert agg["fail_correct_closed"] == pytest.approx(2 / 3)
    assert side_aggregate([(ok, None)]) is None
