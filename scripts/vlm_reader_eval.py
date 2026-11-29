"""Experiment D: how well does the VLM *read* plans? (reading only, no geometry)

Scores each (plan, image variant, prompt) reading against the synthetic ground truth
(val-synth: room names, stamped areas, dimension values, overall size) or against agent-made
reference labels for the DIN web plans. API calls run concurrently; the client enforces the
KISSKI limits and caches every answer, so reruns are free.

    source ~/.config/kelpod/kisski.env
    uv run python scripts/vlm_reader_eval.py --synth 30 --din --variants native up2 tiles \
        --prompts v1 v2 --out ~/kelpod-runs/vlm-reader/reader-eval
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIN_DIR = Path("~/kelpod-data/real/din-web-2026-11-24").expanduser()
REFS = Path("~/kelpod-runs/vlm-reader/refs/din-web.json").expanduser()


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", (s or "").lower())
    return "".join(c for c in s if c.isalpha())


def synth_items(n: int, offset: int = 0) -> list[dict]:
    from kelpod.evaluation.splits import split_data_dir

    m = json.loads((ROOT / "eval/manifests/val-synth.json").read_text())
    d = split_data_dir(m)
    out = []
    for it in m["items"][offset : offset + n]:
        gt = json.loads((d / it["id"] / m["gt_file"]).read_text())
        out.append({"id": it["id"], "input": d / it["id"] / m["input_file"], "ref": synth_ref(gt)})
    return out


def synth_ref(gt: dict) -> dict:
    g = gt["graph"]
    nodes = {n["id"]: (n["x"], n["y"]) for n in g["nodes"]}
    xs0, xs1, ys0, ys1 = [], [], [], []
    for w in g["walls"]:
        (ax, ay), (bx, by), h = nodes[w["start"]], nodes[w["end"]], w["thickness_m"] / 2
        xs0.append(min(ax, bx) - h)
        xs1.append(max(ax, bx) + h)
        ys0.append(min(ay, by) - h)
        ys1.append(max(ay, by) + h)
    ann = gt["annotations"]
    return {
        "overall_width_m": max(xs1) - min(xs0),
        "overall_depth_m": max(ys1) - min(ys0),
        "rooms": [[r.get("name"), r.get("stamp_area_m2")] for r in g["rooms"]],
        "exterior": [],
        "n_rooms": len(g["rooms"]),
        "dims_m": [a["value"] for a in ann if a["kind"] == "dimension" and a.get("value")],
    }


def din_items() -> list[dict]:
    refs = json.loads(REFS.read_text())
    return [
        {"id": k, "input": DIN_DIR / k, "ref": v} for k, v in refs.items() if not k.startswith("_")
    ]


def multiset_match(pred: list[float], ref: list[float], tol=0.006) -> int:
    left = sorted(ref)
    hits = 0
    for p in sorted(pred):
        j = next((i for i, r in enumerate(left) if abs(r - p) <= max(tol, 0.005 * r)), None)
        if j is not None:
            hits += 1
            left.pop(j)
    return hits


def score(rd, ref: dict) -> dict:
    row: dict = {"ok": rd.ok, "error": rd.error, "seconds": round(rd.seconds, 1),
                 "cached": rd.cached}  # fmt: skip
    if not rd.ok:
        return row
    for k in ("overall_width_m", "overall_depth_m"):
        want, got = ref.get(k), getattr(rd, k)
        row[k + "_err"] = (abs(got / want - 1) if got else 1.0) if want else None
    ref_rooms = [r for r in ref.get("rooms", []) if r[0]]
    pred = rd.interior_rooms()
    names = Counter(norm(n) for n, _ in ref_rooms)
    pc = Counter(norm(r.name) for r in pred)
    hit = sum((names & pc).values())
    row["room_name_recall"] = hit / len(ref_rooms) if ref_rooms else None
    row["room_name_precision"] = hit / len(pred) if pred and ref_rooms else None
    areas = [a for _, a in ref_rooms if a]
    row["room_area_recall"] = (
        multiset_match([r.area_m2 for r in pred if r.area_m2], areas, tol=0.011) / len(areas)
        if areas else None
    )  # fmt: skip
    row["n_rooms_pred"] = len(pred)
    row["n_rooms_ref"] = ref.get("n_rooms")
    ext_ref = ref.get("exterior", [])
    if ext_ref:
        ext_pred = Counter(norm(r.name) for r in rd.rooms if r.exterior)
        row["exterior_recall"] = sum(
            (Counter(norm(n) for n, _ in ext_ref) & ext_pred).values()
        ) / len(ext_ref)
    dims = ref.get("dims_m")
    if dims:
        vals = [d.value_m for d in rd.dimensions]
        m = multiset_match(vals, dims)
        row["dim_recall"] = m / len(dims)
        row["dim_precision"] = m / len(vals) if vals else 0.0
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", type=int, default=0)
    ap.add_argument("--synth-offset", type=int, default=0)
    ap.add_argument("--din", action="store_true")
    ap.add_argument("--variants", nargs="+", default=["native"])
    ap.add_argument("--prompts", nargs="+", default=["v1"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", type=Path, default=Path("~/kelpod-runs/vlm-reader/reader-eval"))
    a = ap.parse_args()
    from kelpod.vlm.client import budget_state
    from kelpod.vlm.reading import read_plan, vlm_image

    items = (din_items() if a.din else []) + synth_items(a.synth, a.synth_offset)
    images = {it["id"]: vlm_image(it["input"]) for it in items}
    jobs = [(it, v, p) for it in items for v in a.variants for p in a.prompts]
    out = a.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)

    def run(job):
        it, v, p = job
        rd = read_plan(images[it["id"]], variant=v, prompt=p)
        row = {"id": it["id"], "variant": v, "prompt": p, **score(rd, it["ref"])}
        return row

    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        rows = list(ex.map(run, jobs))
    with open(out / "rows.jsonl", "a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"{len(rows)} readings in {time.time() - t0:.0f} s; budget {budget_state()}")
    keys = ["ok", "overall_width_m_err", "overall_depth_m_err", "room_name_recall",
            "room_name_precision", "room_area_recall", "dim_recall", "dim_precision",
            "exterior_recall", "seconds"]  # fmt: skip
    groups: dict = {}
    for r in rows:
        grp = ("din" if not r["id"].startswith("s") or r["id"].endswith((".jpg", ".png"))
               else "synth")  # fmt: skip
        groups.setdefault((grp, r["variant"], r["prompt"]), []).append(r)
    lines = ["| set | variant | prompt | n | " + " | ".join(keys) + " |",
             "|---" * (4 + len(keys)) + "|"]  # fmt: skip
    for (grp, v, p), rs in sorted(groups.items()):
        cells = []
        for k in keys:
            vals = [float(r[k]) for r in rs if r.get(k) is not None]
            if k.endswith("_err"):
                cells.append(
                    f"med {statistics.median(vals):.3f}, <=1% {sum(x <= 0.01 for x in vals)}/{len(vals)}"
                    if vals else "-"
                )  # fmt: skip
            else:
                cells.append(f"{statistics.mean(vals):.2f}" if vals else "-")
        lines.append(f"| {grp} | {v} | {p} | {len(rs)} | " + " | ".join(cells) + " |")
    md = "\n".join(lines)
    print(md)
    (out / f"summary-{int(time.time())}.md").write_text(md + "\n")
    if a.din:
        for r in rows:
            if r["id"] in {it["id"] for it in din_items()}:
                print(json.dumps(r))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
