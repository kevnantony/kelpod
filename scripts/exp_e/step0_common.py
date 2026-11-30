"""Shared item list and paths of experiment E step 0 (restore before segmentation)."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs" / "exp-e" / "step0"
REAL = Path.home() / "kelpod-data/real"
HIST = REAL / "user-feedback-2026-11-24"
N_SYNTH = 150  # first N plans of the val-synth manifest (val only, never test)

REAL_ITEMS = {
    "efh-erdgeschoss-550": REAL / "din-web-2026-11-24/efh-erdgeschoss-550.jpg",
    "positionsplan-fig134": REAL / "din-web-2026-11-24/positionsplan-fig134.png",
    "villa-garten-vorhof": HIST / "villa-garten-vorhof.jpg",
    "bauernhaeuser-oberbayern-1900-tafel71": HIST / "bauernhaeuser-oberbayern-1900-tafel71.jpg",
    "villa-gundel-drempelgeschoss": HIST / "villa-gundel-drempelgeschoss.jpg",
}
METHODS = ["raw", "nlm_unsharp", "adaptive_close", "realesrgan_anime6b", "realesrgan_x4plus"]
SEEDS = {1: "~/kelpod-models/kelpod-seg/v1-s1/model.onnx", 2: "~/kelpod-models/kelpod-seg/v1-s2/model.onnx"}


def items(n_synth: int = N_SYNTH) -> list[dict]:
    out = [{"split": "real", "id": k, "input": str(v), "gt": None} for k, v in REAL_ITEMS.items()]
    m = json.loads((ROOT / "eval/manifests/val-synth.json").read_text())
    assert m["split"].startswith("val"), m["split"]
    d = Path(m["data_dir"]).expanduser()
    for it in m["items"][:n_synth]:
        out.append({"split": "val-synth", "id": it["id"], "input": str(d / it["id"] / m["input_file"]),
                    "gt": str(d / it["id"] / m["gt_file"])})
    return out
