"""Experiment E step 2: restyle labelled synthetic training pages into realistic-looking scans with
an open diffusion model (Stable Diffusion 1.5 img2img + ControlNet lineart), for TRAINING ONLY.

Generated images never reach inference or a user. Labels are the source page's labels, unchanged;
a page is kept only if the generated image still matches them (alignment filter below), so a
model trained on it learns real-looking appearance, not invented geometry.

Per page:
1. downscale the clean page by ``--scale`` (mimics low-resolution scans), round to multiples of 64;
2. img2img at ``strength`` with the inverted page as the ControlNet lineart condition and a random
   prompt from PROMPTS (never the held-out test style; see docs/exp-e/step2.md);
3. back to the label size (bicubic), grayscale;
4. alignment filter, measured against the SOURCE page and its label map:
   * wall_recall: fraction of label wall pixels (class 1, eroded 1 px) that are ink in the source
     and still ink in the output;
   * new_ink: fraction of output ink pixels farther than 3 px from any source ink (hallucination);
   * new_thick: thick strokes outside label walls that were not thick in the source / wall area;
   * tile_new_max: worst 64 px tile of new ink;
   kept iff all four pass their thresholds (calibrated by eye on 24 probe pages, docs/exp-e/step2.md).
   Known gap: a thin door leaf redrawn as a double line right on the source line passes.

Runs in the separate venv ~/kelpod-runs/exp-e/venv-diff (torch cu124, diffusers 0.31, transformers 4.46.3) on a GPU:
    python scripts/exp_e/step2_restyle.py --src ~/kelpod-data/train/synth --out DIR --start 0 --n 50
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np

SD = "stable-diffusion-v1-5/stable-diffusion-v1-5"
CN = "lllyasviel/control_v11p_sd15_lineart"
IPA = "h94/IP-Adapter"  # Apache-2.0; style (not structure) from a real public scan

# Appearance prompts. Kept deliberately generic (paper, ink, scan); the held-out test style
# (see EVAL_PROTOCOL / the eval branch defining it) is excluded in docs/exp-e/step2.md.
PROMPTS = [
    "old scanned architectural floor plan, black ink line drawing on off-white paper, low resolution scan, jpeg artifacts",
    "historic german building plan drawing, ink on paper, scanned archive document, slight blur, paper texture",
    "scanned technical drawing of a house floor plan, thick ink lines, uneven scan lighting, grainy",
    "archive scan of a hand drawn floor plan, ink lines, paper grain, small stains, soft focus",
]
NEG = "color photo, 3d render, furniture, people, text watermark, perspective, shading"


def ink(gray: np.ndarray) -> np.ndarray:
    """Binary ink mask (adaptive threshold, robust to uneven paper)."""
    g = cv2.GaussianBlur(gray, (3, 3), 0)
    return cv2.adaptiveThreshold(g, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 15).astype(bool)


def alignment(src: np.ndarray, out: np.ndarray, lab: np.ndarray) -> dict:
    si, oi = ink(src), ink(out)
    walls = cv2.erode((lab == 1).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    near = cv2.dilate(si.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    ref = walls & si  # wall pixels that are ink in the source (hatched / outlined walls are not solid)
    # 2 px tolerance: SD's VAE (8x latent) moves thin lines by a pixel or two after the round trip
    oi2 = cv2.dilate(oi.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    rec = float(oi2[ref].mean()) if ref.any() else 0.0
    new = float((oi & ~near).sum() / max(oi.sum(), 1))
    # local hallucination checks (a global average hides a single invented wall stub):
    # thick strokes (survive a 5x5 opening) that are neither label walls nor thick in the source,
    # relative to the label wall area; and the worst 64 px tile of new ink.
    k5 = np.ones((5, 5), np.uint8)
    thick_o = cv2.morphologyEx(oi.astype(np.uint8), cv2.MORPH_OPEN, k5).astype(bool)
    thick_s = cv2.dilate(cv2.morphologyEx(si.astype(np.uint8), cv2.MORPH_OPEN, k5), np.ones((9, 9), np.uint8))
    wall_zone = cv2.dilate((lab == 1).astype(np.uint8), np.ones((9, 9), np.uint8))
    nt = thick_o & ~thick_s.astype(bool) & ~wall_zone.astype(bool)
    new_thick = float(nt.sum() / max((lab == 1).sum(), 1))
    newmap = (oi & ~near).astype(np.float32)
    t = 64
    hh, ww = (newmap.shape[0] // t) * t, (newmap.shape[1] // t) * t
    tiles = newmap[:hh, :ww].reshape(hh // t, t, ww // t, t).mean(axis=(1, 3))
    return {"wall_recall": round(rec, 4), "new_ink": round(new, 4), "new_thick": round(new_thick, 4),
            "tile_new_max": round(float(tiles.max()), 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--scale", type=float, nargs=2, default=[0.45, 0.7], help="downscale range")
    ap.add_argument("--strength", type=float, nargs=2, default=[0.35, 0.6])
    ap.add_argument("--cn-scale", type=float, default=0.9)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--min-recall", type=float, default=0.88)
    ap.add_argument("--max-new-ink", type=float, default=0.06)
    ap.add_argument("--max-new-thick", type=float, default=0.15)
    ap.add_argument("--max-tile-new", type=float, default=0.12)
    ap.add_argument("--keep-rejected", action="store_true")
    ap.add_argument("--style-dir", type=Path, default=None,
                    help="real public scans used as IP-Adapter style references (never test pages)")
    ap.add_argument("--ip-scale", type=float, nargs=2, default=[0.5, 0.8])
    a = ap.parse_args()

    import torch
    from diffusers import ControlNetModel, StableDiffusionControlNetImg2ImgPipeline, UniPCMultistepScheduler
    from PIL import Image

    cn = ControlNetModel.from_pretrained(CN, torch_dtype=torch.float16, variant="fp16")
    pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
        SD, controlnet=cn, torch_dtype=torch.float16, variant="fp16", safety_checker=None,
        requires_safety_checker=False)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    refs = sorted(a.style_dir.glob("*.jpg")) + sorted(a.style_dir.glob("*.png")) if a.style_dir else []
    if refs:
        pipe.load_ip_adapter(IPA, subfolder="models", weight_name="ip-adapter_sd15.safetensors")
    pipe = pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)

    imgs = sorted(a.src.glob("*_img.png"))[a.start:a.start + a.n]
    a.out.mkdir(parents=True, exist_ok=True)
    log = open(a.out / f"log_{a.start:06d}.jsonl", "a")
    for p in imgs:
        stem = p.name[: -len("_img.png")]
        if (a.out / f"{stem}_img.png").exists():
            continue
        seed = int(hashlib.sha256(stem.encode()).hexdigest()[:8], 16)
        rng = random.Random(seed)
        src = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        lab = cv2.imread(str(p.with_name(stem + "_lab.png")), cv2.IMREAD_GRAYSCALE)
        h, w = src.shape
        s = rng.uniform(*a.scale)
        sw, sh = max(64, round(w * s / 64) * 64), max(64, round(h * s / 64) * 64)
        small = cv2.resize(src, (sw, sh), interpolation=cv2.INTER_AREA)
        init = Image.fromarray(small).convert("RGB")
        cond = Image.fromarray(255 - small).convert("RGB")
        strength = rng.uniform(*a.strength)
        prompt = rng.choice(PROMPTS)
        kw, ref_name, ips = {}, None, 0.0
        if refs:
            rp = rng.choice(refs)
            ref_name, ips = rp.name, rng.uniform(*a.ip_scale)
            r = cv2.imread(str(rp))
            rh, rw = r.shape[:2]
            c = min(rh, rw, 768)
            y0, x0 = rng.randint(0, rh - c), rng.randint(0, rw - c)
            kw["ip_adapter_image"] = Image.fromarray(cv2.cvtColor(r[y0:y0 + c, x0:x0 + c], cv2.COLOR_BGR2RGB))
            pipe.set_ip_adapter_scale(ips)
        t0 = time.time()
        g = torch.Generator("cuda").manual_seed(seed)
        res = pipe(prompt, negative_prompt=NEG, image=init, control_image=cond, strength=strength,
                   num_inference_steps=a.steps, controlnet_conditioning_scale=a.cn_scale,
                   guidance_scale=6.0, generator=g, **kw).images[0]
        dt = time.time() - t0
        out = cv2.cvtColor(np.array(res), cv2.COLOR_RGB2GRAY)
        out = cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC)
        m = alignment(src, out, lab)
        keep = (m["wall_recall"] >= a.min_recall and m["new_ink"] <= a.max_new_ink
                and m["new_thick"] <= a.max_new_thick and m["tile_new_max"] <= a.max_tile_new)
        rec = {"stem": stem, "scale": round(s, 3), "strength": round(strength, 3), "prompt": PROMPTS.index(prompt),
               "style_ref": ref_name, "ip_scale": round(ips, 3), "cn_scale": a.cn_scale,
               "seconds": round(dt, 2), "keep": keep, **m}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if keep or a.keep_rejected:
            d = a.out if keep else a.out / "rejected"
            d.mkdir(exist_ok=True)
            cv2.imwrite(str(d / f"{stem}_img.png"), out)
            if keep:
                cv2.imwrite(str(d / f"{stem}_lab.png"), lab)
                meta = json.loads(p.with_name(stem + ".json").read_text())
                meta.update({"source": "synth_diff", "restyle": rec})
                (d / f"{stem}.json").write_text(json.dumps(meta))


if __name__ == "__main__":
    main()
