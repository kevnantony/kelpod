"""Dev-only stress test of the scale step: OCR dimension values are corrupted in constructed ways
on dev plans (hard proxy), the same pickled page/segmentation/OCR goes through the geometry step
of two code trees, and the panel is compared.

    python scripts/scale_stress.py dump --data DIR --n 40 --out PKLDIR     (branch tree: OCR)
    python scripts/scale_stress.py run  --pkl PKLDIR --out RESULT.json     (any tree)
"""
from __future__ import annotations

import argparse, json, pickle, random
from pathlib import Path

import numpy as np

SCENARIOS = ["clean", "slip30", "factor40", "bias_all"]


def corrupt(ann, scenario: str, seed: int):
    rng = random.Random(seed)
    dims = [d.model_copy() for d in ann.dimensions]
    if scenario == "slip30":  # unit slip on 30 % of the labels (cm read as m and the like)
        for d in dims:
            if rng.random() < 0.3:
                d.value_m *= rng.choice([10.0, 0.1, 100.0])
    elif scenario == "factor40":  # 40 % misread by arbitrary factors (digit drops/swaps)
        for d in dims:
            if rng.random() < 0.4:
                d.value_m *= rng.choice([0.5, 0.7, 1.4, 2.0])
    elif scenario == "bias_all":  # every label off by one common factor (wrong global unit scale)
        f = rng.choice([1.25, 0.8])
        for d in dims:
            d.value_m *= f
    return ann.model_copy(update={"dimensions": dims})


def dump(a):
    from kelpod import clean, ocr, segment
    from kelpod.runconfig import default_segment_backend, resolve_checkpoint
    items = sorted(Path(a.data).expanduser().glob("h*"))[: a.n]
    backend = default_segment_backend()
    segmenter = (segment.LearnedSegmenter(weights=resolve_checkpoint().path)
                 if backend == "learned" else segment.get_segmenter(backend))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for it in items:
        page = clean.run(it / "plan.pdf", dpi=200.0, plan_scale=100.0)[0]
        seg = segmenter.segment(page)
        ann = ocr.run(page, backend="rapidocr")
        pickle.dump((it.name, str(it), page, seg, ann), (out / f"{it.name}.pkl").open("wb"))
        print(it.name, flush=True)


def run(a):
    from kelpod import geometry
    from kelpod.contracts import PlanGraph
    from kelpod.evaluation.panel import plan_panel
    res = []
    for f in sorted(Path(a.pkl).glob("*.pkl")):
        name, d, page, seg, ann = pickle.load(f.open("rb"))
        gt = PlanGraph.model_validate(json.loads((Path(d) / "ground_truth.json").read_text())["graph"])
        for sc in SCENARIOS:
            g = geometry.run(page, seg, corrupt(ann, sc, hash(name) % 1000))
            p = plan_panel(g, gt)
            res.append({"id": name, "scenario": sc, "m": g.m_per_px, "src": g.scale_source,
                        "cc": p["correct_closed"], "area": p["total_area_error"]})
    Path(a.out).write_text(json.dumps(res))
    for sc in SCENARIOS:
        r = [x for x in res if x["scenario"] == sc]
        print(sc, len(r), "correct_closed %.3f" % np.mean([x["cc"] for x in r]),
              "total_area_err %.4f" % np.mean([x["area"] for x in r]))


ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["dump", "run"])
ap.add_argument("--data"); ap.add_argument("--n", type=int, default=40)
ap.add_argument("--out"); ap.add_argument("--pkl")
a = ap.parse_args()
dump(a) if a.cmd == "dump" else run(a)
