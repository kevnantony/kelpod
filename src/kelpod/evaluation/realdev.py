"""Scorer and manifest of the frozen ``real-dev`` split (``docs/EVAL_PROTOCOL.md`` §2, §4 rule b).

``real-dev`` is a handful of real historic / web plans with AGENT-made labels (rooms, walls,
scale), stored outside git (licences unchecked). It is not a benchmark: it is the temporary
real-plan gate of rule b, until test-real has at least 40 human-corrected pages.

The scorer is a port of ``scripts/dev/realdev_score.py`` of ``exp/historic-v3`` (per plan
Hungarian room IoU after a translation-only alignment, closure, room count, scale error), made to
work on the graphs that ``locked_runner.py`` writes.

Label JSON (pixel coordinates of the original image, y down)::

    {"image": "x.jpg", "size": [w, h], "m_per_px": 0.02,
     "walls": [{"p": [x, y], "q": [x, y], "t": px, "plan": n?}],
     "spaces": [{"name": "Küche", "kind": "room"|"exterior", "polygon": [[x, y], ...], "plan": n?}],
     "plans": [{"n": 2, "labelled": true, ...}]}        # sheets only
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from shapely.geometry import Polygon

from kelpod.evaluation.metrics import closure_metrics
from kelpod.evaluation.splits import sha256_file

GRID = 0.1  # m per cell for the translation search
ERROR_CAP = 1.0
REAL_ROOT = "~/kelpod-data/real"

# metric -> (direction, kind), same conventions as panel.METRICS
REALDEV_METRICS: dict[str, tuple[int, str]] = {
    "room_iou": (+1, "score"),  # at the scale the pipeline reports (what a user gets)
    "room_iou_free": (+1, "score"),  # at the label scale (geometry only, scale-free)
    "closure": (+1, "rate"),  # share of predicted rooms that are valid closed polygons
    "room_count_error": (-1, "error"),
    "scale_error": (-1, "error"),
    "crash": (-1, "rate"),
    "ifc_fail": (-1, "rate"),
    "runtime_s": (-1, "runtime"),
    "pred_rooms": (0, "info"),  # reported, never gates
    "gt_rooms": (0, "info"),
}


# ---------------------------------------------------------------- labels


def labels_to_m(lab: dict, plan: int | None = None) -> dict:
    """Label JSON (px, y down) -> metres, y up. ``plan`` restricts to one plan of a sheet."""
    s, h = lab["m_per_px"], lab["size"][1]

    def f(p):
        return (p[0] * s, (h - p[1]) * s)

    walls = [(f(w["p"]), f(w["q"])) for w in lab["walls"] if plan in (None, w.get("plan"))]
    rooms = [
        Polygon([f(p) for p in sp["polygon"]])
        for sp in lab["spaces"]
        if sp["kind"] == "room"
        and len(sp.get("polygon", [])) >= 3
        and plan in (None, sp.get("plan"))
    ]
    return {"walls": walls, "rooms": [r for r in rooms if r.is_valid and r.area > 0]}


def graph_to_m(graph, factor: float = 1.0) -> dict:
    nodes = {n.id: (n.x * factor, n.y * factor) for n in graph.nodes}
    walls = [(nodes[w.start], nodes[w.end]) for w in graph.walls]
    rooms = [Polygon([(x * factor, y * factor) for x, y in r.polygon]) for r in graph.rooms]
    return {"walls": walls, "rooms": [p for p in rooms if p.is_valid and p.area > 0]}


def _raster(walls, ox, oy, shape):
    m = np.zeros(shape, np.float32)
    for p, q in walls:
        a = (int((p[0] - ox) / GRID), int((p[1] - oy) / GRID))
        b = (int((q[0] - ox) / GRID), int((q[1] - oy) / GRID))
        cv2.line(m, a, b, 1.0, 3)
    return m


def best_shift(pred: dict, gt: dict) -> tuple[float, float]:
    """Translation (m) that maps pred onto gt: cross-correlation of wall rasters."""
    if not pred["walls"] or not gt["walls"]:
        return 0.0, 0.0
    allp = [p for w in pred["walls"] + gt["walls"] for p in w]
    ox, oy = min(p[0] for p in allp) - 1, min(p[1] for p in allp) - 1
    hx, hy = max(p[0] for p in allp) + 1, max(p[1] for p in allp) + 1
    shape = (min(int((hy - oy) / GRID) + 2, 4000), min(int((hx - ox) / GRID) + 2, 4000))
    g, pr = _raster(gt["walls"], ox, oy, shape), _raster(pred["walls"], ox, oy, shape)
    ys, xs = np.nonzero(pr)
    if len(xs) == 0:
        return 0.0, 0.0
    t = pr[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    gp = np.pad(g, ((t.shape[0],) * 2, (t.shape[1],) * 2))  # the template may hang over the border
    res = cv2.matchTemplate(gp, t, cv2.TM_CCORR)
    iy, ix = np.unravel_index(int(np.argmax(res)), res.shape)
    return (ix - t.shape[1] - xs.min()) * GRID, (iy - t.shape[0] - ys.min()) * GRID


def room_iou(pred_rooms: list[Polygon], gt_rooms: list[Polygon]) -> float:
    """Mean IoU over the GT rooms, Hungarian assignment; unmatched GT rooms count 0."""
    if not gt_rooms or not pred_rooms:
        return 0.0
    m = np.zeros((len(gt_rooms), len(pred_rooms)))
    for i, g in enumerate(gt_rooms):
        for j, p in enumerate(pred_rooms):
            u = g.union(p).area
            m[i, j] = g.intersection(p).area / u if u > 0 else 0.0
    r, c = linear_sum_assignment(-m)
    return float(m[r, c].sum() / len(gt_rooms))


def _aligned_iou(graph, gt: dict, factor: float) -> float:
    from shapely.affinity import translate

    pred = graph_to_m(graph, factor)
    dx, dy = best_shift(pred, gt)
    return room_iou([translate(p, dx, dy) for p in pred["rooms"]], gt["rooms"])


def score_graph(graph, lab: dict, plan: int | None) -> dict:
    """Metrics of one predicted graph against one labelled plan of ``lab``."""
    gt = labels_to_m(lab, plan)
    factor = graph.image_height_px / lab["size"][1]  # prediction page px per original px
    ratio = graph.m_per_px * factor / lab["m_per_px"]  # predicted / labelled metres per px
    rep = closure_metrics(graph)
    return {
        "room_iou": _aligned_iou(graph, gt, 1.0),
        "room_iou_free": _aligned_iou(graph, gt, 1.0 / ratio if ratio > 0 else 1.0),
        "closure": float(rep.room_closure),
        "room_count_error": min(
            abs(len(graph.rooms) - len(gt["rooms"])) / max(len(gt["rooms"]), 1), ERROR_CAP
        ),
        "scale_error": min(abs(ratio - 1.0), ERROR_CAP),
        "pred_rooms": float(len(graph.rooms)),
        "gt_rooms": float(len(gt["rooms"])),
    }


def crash_panel() -> dict[str, float | None]:
    return {"room_iou": 0.0, "room_iou_free": 0.0, "closure": 0.0, "room_count_error": 1.0,
            "scale_error": 1.0, "crash": 1.0, "ifc_fail": 1.0, "runtime_s": None,
            "pred_rooms": 0.0, "gt_rooms": None}  # fmt: skip


def realdev_panel(
    graphs: list, lab: dict, plan: int | None, *, runtime_s: float | None, ifc_ok: bool | None
) -> dict[str, float | None]:
    """Panel of one real-dev item. ``graphs`` are all plans the pipeline found on the page (a
    sheet gives several); the one that best fits the labelled plan geometrically (scale-free
    IoU) is scored, as in ``realdev_score.py``. No graph = crash."""
    if not graphs:
        return crash_panel()
    best = max((score_graph(g, lab, plan) for g in graphs), key=lambda s: s["room_iou_free"])
    return {**best, "crash": 0.0, "ifc_fail": None if ifc_ok is None else float(not ifc_ok),
            "runtime_s": runtime_s}  # fmt: skip


# ---------------------------------------------------------------- manifest


def build_manifest(real_root: Path, images: dict[str, str], *, created: str, note: str) -> dict:
    """Frozen manifest: image hashes, label hashes, items (``images``: relative image path ->
    relative label path). Images are never copied into the repo."""
    items = []
    for img, label in images.items():
        lab = json.loads((real_root / label).read_text())
        plans = [p["n"] for p in lab.get("plans", []) if p.get("labelled")] or [None]
        items.append({"id": img, "sha256": sha256_file(real_root / img), "label": label,
                      "plans": plans, "label_source": "agent"})  # fmt: skip
        items.append({"id": label, "sha256": sha256_file(real_root / label), "role": "label",
                      "label_source": "agent"})  # fmt: skip
    return {
        "manifest_version": 1, "split": "real-dev", "status": "frozen", "kind": "real-labelled",
        "family": "real-dev", "created_utc": created, "data_dir": REAL_ROOT,
        "label_source": "agent (Claude), not human-corrected", "note": note,
        "n_items": len(items), "items": items,
    }  # fmt: skip


def expand_items(manifest: dict) -> list[dict]:
    """Scored items of a real-dev manifest: one per labelled plan (a sheet counts each of its
    labelled sub-plans)."""
    from kelpod.evaluation.splits import split_data_dir

    d = split_data_dir(manifest)
    rows = []
    for it in manifest["items"]:
        if it.get("role") == "label":
            continue
        for n in it["plans"]:
            rows.append({
                "id": it["id"] if n is None else f"{it['id']}#plan{n}",
                "input": d / it["id"], "gt": None, "label": str(d / it["label"]), "plan": n,
                "all_plans": len(it["plans"]) > 1 or n is not None,
            })  # fmt: skip
    return rows
