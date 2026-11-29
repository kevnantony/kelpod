"""Experiment D on the 3 private historic plans: main vs. VLM side, with the VLM answers from the
LOCAL Gemma 4 run (scripts/vlm_local/, converted with to_cache.py). Nothing leaves the cluster.

Scores against the agent-made labels in ~/kelpod-data/real/user-feedback-2026-11-24/labels:
room IoU at label scale (pred rooms mapped back to image px; fit corrections ignored, so this is
approximate), scale error vs. the label's m/px, room counts, named rooms.

    KELPOD_SEG_CHECKPOINT=~/kelpod-models/kelpod-seg/v1-s1/model.onnx \
        uv run python scripts/vlm_historic.py
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

DATA = Path("~/kelpod-data/real/user-feedback-2026-11-24").expanduser()
LOCAL_CACHE = Path("~/kelpod-runs/vlm-reader/local-cache").expanduser()
OUT = Path(__file__).resolve().parents[1] / "runs" / "vlm" / "historic.json"


def score(res, label: dict, orig_wh: tuple[int, int], page_wh: tuple[int, int]) -> dict:
    from shapely.geometry import Polygon

    g = res.graph
    f = orig_wh[0] / page_wh[0]  # page px -> original px
    preds = []
    for r in g.rooms:
        pts = [(x / g.m_per_px * f, (page_wh[1] - y / g.m_per_px) * f) for x, y in r.polygon]
        p = Polygon(pts)
        if p.is_valid and p.area > 0:
            preds.append(p)
    rooms = [s for s in label["spaces"] if s.get("kind") == "room"]
    ious = []
    for s in rooms:
        lp = Polygon(s["polygon"])
        best = 0.0
        for p in preds:
            inter = lp.intersection(p).area
            if inter:
                best = max(best, inter / lp.union(p).area)
        ious.append(best)
    return {
        "n_rooms_pred": len(g.rooms),
        "n_rooms_label": len(rooms),
        "named_pred": sum(1 for r in g.rooms if r.name),
        "room_iou_mean": sum(ious) / len(ious) if ious else None,
        "scale_err": (g.m_per_px * page_wh[0] / orig_wh[0]) / label["m_per_px"] - 1.0,
        "scale_source": g.scale_source,
        "closure": g.report.node_closure if g.report else None,
        "vlm_issues": [i for i in (g.report.issues if g.report else []) if i.startswith("VLM")],
    }


def main() -> int:
    from PIL import Image

    from kelpod import clean
    from kelpod.pipeline import convert

    rows = []
    for lab in sorted((DATA / "labels").glob("*.json")):
        label = json.loads(lab.read_text())
        img = DATA / label["image"]
        orig = Image.open(img).size
        page = clean.run(img)[0]
        for side in ("main", "vlm"):
            os.environ.pop("KELPOD_VLM", None)
            if side == "vlm":
                os.environ.update(KELPOD_VLM="1", KELPOD_VLM_OFFLINE="1", KELPOD_VLM_PROMPT="v1",
                                  KELPOD_VLM_CACHE=str(LOCAL_CACHE))  # fmt: skip
            t0 = time.perf_counter()
            res = convert(img, None)
            row = {"plan": img.name, "side": side, "seconds": round(time.perf_counter() - t0, 1),
                   **score(res, label, orig, (page.width, page.height))}  # fmt: skip
            print(json.dumps(row, ensure_ascii=False))
            rows.append(row)
    OUT.write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
