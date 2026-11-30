"""Diagnostic aggregates of a locked/val run: WHY correct-closed fails, scale-source mix and the
distribution of the area and scale errors, per split and side with the candidate-baseline delta.

Reported only. No decision rule reads them (docs/EVAL_PROTOCOL.md §4/§5). Inputs are the per-plan
panel and ``diag`` dict the runner already has; output is aggregates (shares, quantiles), never a
per-plan listing."""

from __future__ import annotations

import math

from .panel import CORRECT_AREA_ERROR, CORRECT_ROOM_IOU

CONDITIONS = {
    "not_closed": "not closed",
    "room_iou": f"some GT room IoU < {CORRECT_ROOM_IOU}",
    "room_count": "room count mismatch",
    "total_area": f"total area error > {CORRECT_AREA_ERROR:.0%}",
    "crash": "crash / IFC failure (IFC failure alone does not fail correct-closed)",
}
SCALE_SOURCES = ("dimensions", "plan_scale", "scale_bar", "other", "no result")
AREA_BINS = (
    ("<1%", 0.0, 0.01),
    ("1-3%", 0.01, 0.03),
    ("3-10%", 0.03, 0.10),
    (">10%", 0.10, math.inf),
)
"""Bins are [lo, hi). A plan at exactly 3 % lands in 3-10 % (still passes the <= 3 % condition)."""


def failed_conditions(panel: dict, diag: dict) -> set[str]:
    """The correct-closed conditions this plan fails (empty for a plan that meets all)."""
    out = set()
    if panel.get("crash") or panel.get("ifc_fail"):
        out.add("crash")
    if not panel.get("closed"):
        out.add("not_closed")
    iou = diag.get("min_iou")
    if iou is None or iou < CORRECT_ROOM_IOU:
        out.add("room_iou")
    cnt = panel.get("room_count_error")
    if cnt is None or cnt != 0:
        out.add("room_count")
    area = panel.get("total_area_error")  # None on scale-free splits: no area condition
    if area is not None and area > CORRECT_AREA_ERROR:
        out.add("total_area")
    return out


def _quantile(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    v = sorted(vals)
    k = (len(v) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def _dist(vals: list[float]) -> dict:
    return {
        "n": len(vals),
        "median": _quantile(vals, 0.5),
        "p90": _quantile(vals, 0.9),
        "p99": _quantile(vals, 0.99),
    }


def side_aggregate(items: list[tuple[dict, dict | None]]) -> dict | None:
    """Aggregates over one side's plans; ``None`` if the runner results carry no diagnostic
    fields (runs made before they existed)."""
    n = len(items)
    if not n or any(d is None for _, d in items):
        return None
    fails = [failed_conditions(p, d) for p, d in items]
    mix = dict.fromkeys(SCALE_SOURCES, 0.0)
    for _, d in items:
        s = d.get("scale_source")
        mix[s if s in SCALE_SOURCES else "no result" if s is None else "other"] += 1 / n
    area = [p["total_area_error"] for p, _ in items if p.get("total_area_error") is not None]
    scale = [d["scale_err"] for _, d in items if d.get("scale_err") is not None]
    return {
        "n": n,
        "fail_any": {c: sum(c in f for f in fails) / n for c in CONDITIONS},
        "fail_only": {c: sum(f == {c} for f in fails) / n for c in CONDITIONS},
        "fail_correct_closed": sum(not p.get("correct_closed") for p, _ in items) / n,
        "scale_source": mix,
        "area_error": _dist(area),
        "area_bins": {
            b: (sum(lo <= a < hi for a in area) / len(area) if area else None)
            for b, lo, hi in AREA_BINS
        },
        "scale_error": _dist(scale),
    }


def _delta(c, b):
    return None if c is None or b is None else c - b


def diagnostic_aggregates(kind: str, cand: list, base: list) -> dict | None:
    """Per split: aggregates of both sides over the shared plans and Δ = candidate - baseline.
    Proxy/sealed splits have no ground truth, so no diagnostics."""
    if kind in ("proxy", "sealed", "real-labelled"):
        return None
    c, b = side_aggregate(cand), side_aggregate(base)
    if c is None or b is None:
        return None
    delta = {
        "fail_any": {k: c["fail_any"][k] - b["fail_any"][k] for k in CONDITIONS},
        "fail_only": {k: c["fail_only"][k] - b["fail_only"][k] for k in CONDITIONS},
        "scale_source": {k: c["scale_source"][k] - b["scale_source"][k] for k in SCALE_SOURCES},
        "area_bins": {k: _delta(c["area_bins"][k], b["area_bins"][k]) for k, _, _ in AREA_BINS},
        **{
            key: {k: _delta(c[key][k], b[key][k]) for k in ("median", "p90", "p99")}
            for key in ("area_error", "scale_error")
        },
    }  # fmt: skip
    return {"cand": c, "base": b, "delta": delta}


def _p(v, signed=False):
    if v is None:
        return "–"
    return f"{v:+.1%}" if signed else f"{v:.1%}"


def diagnostics_markdown(d: dict | None) -> list[str]:
    if d is None:
        return [
            "_diagnostic aggregates: not available (no ground truth, or the run predates them)_",
            "",
        ]
    c, b, dl = d["cand"], d["base"], d["delta"]
    lines = [
        "_diagnostic aggregates (reported only, no decision rule reads them; shares of all plans "
        "of the split; area error is capped at 100 %)_",
        "",
        "| diagnostic | baseline | candidate | Δ |",
        "|---|---|---|---|",
    ]
    for key, title in (("fail_any", "fails"), ("fail_only", "fails ONLY")):
        for k, text in CONDITIONS.items():
            lines.append(
                f"| {title}: {text} | {_p(b[key][k])} | {_p(c[key][k])} | {_p(dl[key][k], True)} |"
            )
    lines.append(
        f"| fails correct-closed (any condition) | {_p(b['fail_correct_closed'])} | "
        f"{_p(c['fail_correct_closed'])} | "
        f"{_p(c['fail_correct_closed'] - b['fail_correct_closed'], True)} |"
    )
    for k in SCALE_SOURCES:
        lines.append(
            f"| scale_source {k} | {_p(b['scale_source'][k])} | {_p(c['scale_source'][k])} | "
            f"{_p(dl['scale_source'][k], True)} |"
        )
    for k, _, _ in AREA_BINS:
        lines.append(
            f"| total area error {k} | {_p(b['area_bins'][k])} | {_p(c['area_bins'][k])} | "
            f"{_p(dl['area_bins'][k], True)} |"
        )
    for key, title in (("area_error", "total area error"), ("scale_error", "scale error (rel.)")):
        for q in ("median", "p90", "p99"):
            lines.append(
                f"| {title} {q} | {_p(b[key][q])} | {_p(c[key][q])} | {_p(dl[key][q], True)} |"
            )
    lines.append("")
    return lines
