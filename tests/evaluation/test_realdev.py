"""real-dev split and promotion rule b (docs/EVAL_PROTOCOL.md §4): scorer, rule, manifest, and a
phased run with a fake interpreter (no Slurm, no real pipeline)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

from kelpod.evaluation import realdev, splits, stats
from kelpod.evaluation.panel import METRICS
from kelpod.evaluation.stats import Delta, REALDEV_EPS, real_dev_gain
from kelpod.evaluation.synth import generate, save

ROOT = Path(__file__).resolve().parents[2]
if "locked_eval" in sys.modules:  # pool workers pickle run_task by module name: one module
    le = sys.modules["locked_eval"]
else:
    spec = importlib.util.spec_from_file_location(
        "locked_eval", ROOT / "scripts" / "locked_eval.py"
    )
    le = importlib.util.module_from_spec(spec)
    sys.modules["locked_eval"] = le
    spec.loader.exec_module(le)


def _label_from(graph: dict, plans: bool = False) -> dict:
    """A label JSON (px, y down) that agrees exactly with ``graph`` (metres, y up)."""
    s, h = graph["m_per_px"], graph["image_height_px"]
    nodes = {n["id"]: n for n in graph["nodes"]}

    def px(x, y):
        return [x / s, h - y / s]

    return {
        "image": "x.png", "size": [graph["image_width_px"] if "image_width_px" in graph else h, h],
        "m_per_px": s,
        "walls": [{"p": px(nodes[w["start"]]["x"], nodes[w["start"]]["y"]),
                   "q": px(nodes[w["end"]]["x"], nodes[w["end"]]["y"]), "t": 5} for w in graph["walls"]],
        "spaces": [{"name": r.get("name") or "r", "kind": "room", "seed": [0, 0],
                    "polygon": [px(x, y) for x, y in r["polygon"]]} for r in graph["rooms"]],
        "plans": [],
    }  # fmt: skip


def _gt_graph(seed: int = 1) -> dict:
    return json.loads(
        (save(generate(seed, 0.0), Path(f"/tmp/rd-{seed}")) / "ground_truth.json").read_text()
    )["graph"]


# ------------------------------------------------------------------ scorer


def test_scorer_perfect_and_empty(tmp_path):
    from kelpod.contracts import PlanGraph

    g = _gt_graph()
    lab = _label_from(g)
    pred = PlanGraph.model_validate(g)
    s = realdev.score_graph(pred, lab, None)
    assert s["room_iou"] > 0.99 and s["room_iou_free"] > 0.99
    assert s["closure"] == 1.0 and s["room_count_error"] == 0.0 and s["scale_error"] < 1e-6
    # a prediction at half the scale: IoU at its own scale drops, scale-free IoU stays
    h = json.loads(json.dumps(g))  # the same plan, metres and m_per_px both halved
    h["m_per_px"] = g["m_per_px"] / 2
    for n in h["nodes"]:
        n["x"], n["y"] = n["x"] / 2, n["y"] / 2
    for r in h["rooms"]:
        r["polygon"] = [[x / 2, y / 2] for x, y in r["polygon"]]
    half = PlanGraph.model_validate(h)
    s2 = realdev.score_graph(half, lab, None)
    assert (
        abs(s2["scale_error"] - 0.5) < 1e-6 and s2["room_iou_free"] > 0.99 and s2["room_iou"] < 0.9
    )
    assert realdev.realdev_panel([], lab, None, runtime_s=None, ifc_ok=None)["crash"] == 1.0
    p = realdev.realdev_panel([pred], lab, None, runtime_s=2.0, ifc_ok=None)
    assert p["crash"] == 0.0 and p["ifc_fail"] is None and set(p) == set(realdev.REALDEV_METRICS)


def test_sheet_plan_selection():
    """labels of a sheet are restricted to the requested plan; the best fitting graph is scored."""
    g = _gt_graph()
    lab = _label_from(g)
    for r in lab["spaces"]:
        r["plan"] = 2
    gt = realdev.labels_to_m(lab, 2)
    assert len(gt["rooms"]) == len(g["rooms"])
    assert realdev.labels_to_m(lab, 3)["rooms"] == []


# ------------------------------------------------------------------ rule b


def _panel(iou, clo):
    return {"room_iou": iou, "closure": clo}


def test_real_dev_gain_rule():
    base = {"a": _panel(0.5, 0.8), "b": _panel(0.3, 1.0)}
    better = {"a": _panel(0.6, 1.0), "b": _panel(0.3, 1.0)}
    assert real_dev_gain(better, base)[0]
    ok, detail = real_dev_gain(base, base)  # identical: no IoU improvement
    assert not ok and "NOT met" in detail
    # closure already 1.0 everywhere: IoU gain alone passes, closure rise is not required
    flat1 = {"a": _panel(0.5, 1.0)}
    assert real_dev_gain({"a": _panel(0.6, 1.0)}, flat1)[0]
    # closure falling on the mean (or on an item) fails
    assert not real_dev_gain({"a": _panel(0.9, 0.9)}, flat1)[0]
    worse_item = {"a": _panel(0.9, 1.0), "b": _panel(0.3 - 2 * REALDEV_EPS, 1.0)}
    ok, detail = real_dev_gain(worse_item, base)
    assert not ok and "b (" in detail
    # a drop within the tolerance is float noise, not "worse"
    noise = {"a": _panel(0.6, 1.0), "b": _panel(0.3 - REALDEV_EPS / 2, 1.0)}
    assert real_dev_gain(noise, base)[0]
    # a gain below the tolerance is not a gain
    tiny = {"a": _panel(0.5 + REALDEV_EPS / 2, 0.8), "b": _panel(0.3, 1.0)}
    assert not real_dev_gain(tiny, base)[0]
    assert not real_dev_gain({"a": _panel(0.9, 1.0)}, base)[0]  # item sets differ
    assert not real_dev_gain({"a": _panel(0.9, None), "b": _panel(0.3, 1.0)}, base)[0]


def _delta(metric, d, lo, hi):
    return Delta(metric, 10, 0.5, 0.5 + d, d, lo, hi)


def test_decide_rule_b_replaces_gain_rules_but_keeps_rule_3():
    kinds = {"test-synth": {"correct_closed": (1, "rate")}}
    fams = {"test-synth": "test-synth", "real-dev": "real-dev"}
    flat = {"test-synth": {"correct_closed": _delta("correct_closed", 0.0, -0.01, 0.01)}}
    base = {"a": _panel(0.5, 0.8)}
    good = {"a": _panel(0.7, 1.0)}
    dec = stats.decide(flat, kinds, primary="primary", p95_cand={}, families=fams,
                       rule_b={"cand": good, "base": base})  # fmt: skip
    assert dec.passed and dec.promotion_rule == "b"
    by = {r.rule[0]: r for r in dec.rules}
    assert by["2"].passed is None and by["4"].passed is None and by["b"].passed
    # same data, default rule: no gain on a primary split, so no pass
    assert not stats.decide(flat, kinds, primary="primary", p95_cand={}, families=fams).passed
    # a regression on a test split still blocks rule b
    bad = {"test-synth": {"correct_closed": _delta("correct_closed", -0.1, -0.15, -0.05)}}
    dec = stats.decide(bad, kinds, primary="primary", p95_cand={}, families=fams,
                       rule_b={"cand": good, "base": base})  # fmt: skip
    assert not dec.passed
    # no real-dev gain: not promotable even with no regression
    dec = stats.decide(flat, kinds, primary="primary", p95_cand={}, families=fams,
                       rule_b={"cand": base, "base": base})  # fmt: skip
    assert not dec.passed


def test_real_dev_is_not_part_of_rule_3():
    kinds = {"real-dev": {"runtime_s": (-1, "runtime")}}
    deltas = {
        "real-dev": {"runtime_s": Delta("runtime_s", 6, 1.0, 3.0, 2.0, 1.0, 3.0, True, "median")}
    }
    dec = stats.decide(
        deltas, kinds, primary="primary", p95_cand={}, families={"real-dev": "real-dev"}
    )
    assert dec.rules[1].passed  # rule 3 ignores the real-dev family


# ------------------------------------------------------------------ manifest, splits


def test_manifest_items_and_verify(tmp_path, monkeypatch):
    root = tmp_path / "real"
    (root / "labels").mkdir(parents=True)
    (root / "a.jpg").write_bytes(b"img-a")
    (root / "sheet.jpg").write_bytes(b"img-s")
    (root / "labels/a.json").write_text(json.dumps({"plans": []}))
    (root / "labels/sheet.json").write_text(
        json.dumps({"plans": [{"n": 1, "labelled": False}, {"n": 2, "labelled": True},
                              {"n": 3, "labelled": True}]})
    )  # fmt: skip
    m = realdev.build_manifest(
        root, {"a.jpg": "labels/a.json", "sheet.jpg": "labels/sheet.json"}, created="t", note="n"
    )
    m["data_dir"] = str(root)
    assert m["family"] == "real-dev" and m["label_source"].startswith("agent")
    items = realdev.expand_items(m)
    assert [i["id"] for i in items] == ["a.jpg", "sheet.jpg#plan2", "sheet.jpg#plan3"]
    assert [i["all_plans"] for i in items] == [False, True, True]
    assert splits.verify_manifest(m) == []
    (root / "labels/a.json").write_text(json.dumps({"plans": [], "x": 1}))  # label tampered
    assert any("hash mismatch" in p for p in splits.verify_manifest(m))


def test_committed_manifest_is_frozen_with_label_hashes():
    m = json.loads((ROOT / "eval/manifests/real-dev.json").read_text())
    assert m["status"] == "frozen" and m["family"] == "real-dev" and m["kind"] == "real-labelled"
    labels = [i for i in m["items"] if i.get("role") == "label"]
    images = [i for i in m["items"] if i.get("role") != "label"]
    assert len(labels) == len(images) == 5
    assert all(len(i["sha256"]) == 64 for i in m["items"])
    assert sum(len(i["plans"]) for i in images) == 6  # Tafel 71 counts 2 labelled sub-plans


def test_rule_b_adds_real_dev_to_the_default_splits(tmp_path):
    m = {"split": "real-dev", "status": "frozen", "family": "real-dev", "kind": "real-labelled",
         "data_dir": str(tmp_path), "items": []}  # fmt: skip
    default, _ = le.available_splits({"real-dev": m}, None)
    assert [s["split"] for s in default] == ["fresh"]
    b, _ = le.available_splits({"real-dev": m}, None, "b")
    assert [s["split"] for s in b] == ["fresh", "real-dev"]


# ------------------------------------------------------------------ phased run, fake interpreter


def _rule_b_plan(tmp_path: Path, cand_good: bool, name: str) -> Path:
    cand = tmp_path / "fake-cand"
    cand.write_text('#!/bin/sh\ncp "$GT_RESULT" "$4"\n')
    base = tmp_path / "fake-base"
    base.write_text('#!/bin/sh\ncp "$GT_RESULT_BASE" "$4" 2>/dev/null || exit 0\n')
    for f in (cand, base):
        f.chmod(0o755)
    tasks = []
    for k in range(3):
        d = save(generate(k + 1, 0.0), tmp_path / "items" / f"i{k}")
        graph = json.loads((d / "ground_truth.json").read_text())["graph"]
        graph["scale_source"] = "plan_scale"
        res = tmp_path / f"res{k}.json"
        res.write_text(json.dumps({"ok": True, "graph": graph, "runtime_s": 1.0}))
        lab = tmp_path / f"lab{k}.json"
        lab.write_text(json.dumps(_label_from(graph)))
        for split, side, py in (("test-fake", "base", base), ("test-fake", "cand0", cand),
                                ("real-dev", "base", base), ("real-dev", "cand0", cand)):  # fmt: skip
            env = {"GT_RESULT": str(res)}
            if split == "test-fake" or not cand_good:  # baseline equals the candidate there
                env["GT_RESULT_BASE"] = str(res)
            t = {"split": split, "id": f"i{k}", "side": side, "python": str(py),
                 "input": str(d / "plan.pdf"), "gt": str(d / "ground_truth.json"),
                 "scoring": "metric", "args": [], "env": env}  # fmt: skip
            if split == "real-dev":
                t.update(gt=None, label=str(lab), plan=None)
            tasks.append(t)
    le.assign_shards(tasks, 1)
    info = {"worktree": "/w", "commit": "c" * 40, "python": "x", "python_project": ".",
            "args": [], "env": {}, "seed": None, "sha256": None, "checkpoint": None}  # fmt: skip
    body = {
        "version": 1, "kind": "locked", "smoke": False, "rule": "b", "branch": "exp/x",
        "log": str(tmp_path / name / "TEST_LOG.md"), "limit": None, "notes": [],
        "test_real_pages": 0,
        "splits": [{"split": "test-fake", "family": "test-synth", "kind": "synth"},
                   {"split": "real-dev", "family": "real-dev", "kind": "real-labelled"}],
        "sides": {"base": dict(info), "cand0": dict(info)},
        "pairs": [["cand0", "cand0", "base"]],
        "commits": {"base": "c" * 40, "cand0": "d" * 40},
        "seed_commits": {"cand0": "d" * 40, "base": "c" * 40},
        "run_configs": {}, "cores_per_plan": 1, "shards": 1, "plan_job_id": "-", "tasks": tasks,
    }  # fmt: skip
    run = tmp_path / name
    run.mkdir()
    le._write_json_atomic(run / le.PLAN_FILE, {**body, "digest": le._digest(body)})
    return run


def _go(run: Path) -> tuple[int, dict]:
    assert le.worker_phase(run, 0, max(1, min(2, len(le.physical_cores())))) == 0
    rc = le.merge_phase(run, "-")
    return rc, json.loads((run / le.DECISION_FILE).read_text())


def test_rule_b_run_passes_when_real_dev_improves(tmp_path):
    rc, dec = _go(_rule_b_plan(tmp_path, True, "good"))  # baseline crashes on real-dev only
    assert rc == 0 and dec["decision"] == "PASS" and dec["rule"] == "b"
    line = dec["log_line"]
    assert "[rule b]" in line and "| PASS |" in line
    md = (tmp_path / "good" / "comparison.md").read_text()
    assert "promotion rule b" in md and "real-dev" in md and "b real-dev improves" in md


def test_rule_b_run_fails_when_real_dev_is_unchanged(tmp_path):
    rc, dec = _go(_rule_b_plan(tmp_path, False, "same"))  # identical sides everywhere
    assert rc == 1 and dec["decision"] == "FAIL" and dec["rule"] == "b"
    assert "[rule b]" in dec["log_line"]
    assert "NOT met" in (tmp_path / "same" / "comparison.md").read_text()


def test_metric_sets_do_not_clash():
    assert not set(realdev.REALDEV_METRICS) - {"room_iou", "room_iou_free", "closure", "scale_error",
        "pred_rooms", "gt_rooms", "ifc_fail", "crash", "runtime_s", "room_count_error"}  # fmt: skip
    assert "room_iou" in METRICS


def test_rule_b_covers_test_synth_v2_and_skips_the_retired_split(tmp_path):
    mk = lambda name, status: {  # noqa: E731
        "split": name, "status": status, "family": "test-synth", "kind": "synth",
        "data_dir": str(tmp_path), "items": [],
    }  # fmt: skip
    rd = {"split": "real-dev", "status": "frozen", "family": "real-dev", "kind": "real-labelled",
          "data_dir": str(tmp_path), "items": []}  # fmt: skip
    manifests = {"test-synth": mk("test-synth", "retired"),
                 "test-synth-v2": mk("test-synth-v2", "frozen"), "real-dev": rd}  # fmt: skip
    names = [s["split"] for s in le.available_splits(manifests, None, "b")[0]]
    assert "test-synth-v2" in names and "real-dev" in names and "test-synth" not in names
