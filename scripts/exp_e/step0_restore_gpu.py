"""GPU job (torch venv ~/kelpod-models/restore/venv): Real-ESRGAN x4 on the cleaned pages, then
INTER_AREA downscale back to the page size (so pixel coordinates and labels are unchanged).
    python step0_restore_gpu.py MODEL [--limit N]    MODEL in realesrgan_anime6b | realesrgan_x4plus
Writes runs/exp-e/step0/img/<MODEL>/<id>.png and timing to img/<MODEL>/timing.json."""
import argparse
import importlib.util
import json
import time
from pathlib import Path

import cv2
import torch

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("rrdbnet", ROOT / "src/kelpod/restore/rrdbnet.py")
rr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rr)

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--only", nargs="*")
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
step0 = ROOT / "runs/exp-e/step0"
out = step0 / "img" / a.model
out.mkdir(parents=True, exist_ok=True)
net = rr.load(a.model, Path.home() / "kelpod-models/restore", dev)
files = sorted((step0 / "clean").glob("*.png"))
if a.only:
    files = [f for f in files if f.stem in a.only]
if a.limit:
    files = files[: a.limit]
t0, times = time.time(), {}
for f in files:
    g = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
    t1 = time.time()
    up = rr.upscale_gray(net, g, dev)
    if dev == "cuda":
        torch.cuda.synchronize()
    times[f.stem] = {"s": round(time.time() - t1, 3), "shape": list(g.shape)}
    cv2.imwrite(str(out / f.name), cv2.resize(up, (g.shape[1], g.shape[0]), interpolation=cv2.INTER_AREA))
    if f.stem.startswith(("villa", "bauern", "efh", "position")):  # private x4 output: keep out of git, runs/ only
        cv2.imwrite(str(out / f"x4_{f.name}"), up)
json.dump({"device": dev, "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else None,
           "total_s": round(time.time() - t0, 1), "n": len(files), "per_image": times},
          open(out / ("timing.json" if not a.limit and not a.only else "timing_partial.json"), "w"), indent=1)
print("done", len(files), round(time.time() - t0, 1), "s on", dev)
