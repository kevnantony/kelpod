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
   * wall_recall: fraction of label wall pixels (class 1, eroded 1 px) that are ink in the output;
   * new_ink: fraction of output ink pixels farther than 3 px from any source ink (hallucination);
   kept iff wall_recall >= --min-recall and new_ink <= --max-new-ink.

Runs in the separate venv ~/kelpod-runs/exp-e/venv-diff (torch cu124, diffusers 0.31) on a GPU:
    python scripts/exp_e/step2_restyle.py --src ~/kelpod-data/train/synth --out DIR --start 0 --n 50
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np

SD = "stable-diffusion-v1-5/stable-diffusion-v1-5"
CN = "lllyasviel/control_v11p_sd15_lineart"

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
    rec = float(oi[walls].mean()) if walls.any() else 0.0
    new = float((oi & ~near).sum() / max(oi.sum(), 1))
    return {"wall_recall": round(rec, 4), "new_ink": round(new, 4)}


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
    ap.add_argument("--min-recall", type=float, default=0.85)
    ap.add_argument("--max-new-ink", type=float, default=0.08)
    ap.add_argument("--keep-rejected", action="store_true")
    a = ap.parse_args()

    import torch
    from diffusers import ControlNetModel, StableDiffusionControlNetImg2ImgPipeline, UniPCMultistepScheduler
    from PIL import Image

    cn = ControlNetModel.from_pretrained(CN, torch_dtype=torch.float16, variant="fp16")
    pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
        SD, controlnet=cn, torch_dtype=torch.float16, variant="fp16", safety_checker=None,
        requires_safety_checker=False)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)

    imgs = sorted(a.src.glob("*_img.png"))[a.start:a.start + a.n]
    a.out.mkdir(parents=True, exist_ok=True)
    log = open(a.out / f"log_{a.start:06d}.jsonl", "a")
    for p in imgs:
        stem = p.name[: -len("_img.png")]
        if (a.out / f"{stem}_img.png").exists():
            continue
        seed = int.from_bytes(stem.encode()[-8:], "little") % (2**31)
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
        t0 = time.time()
        g = torch.Generator("cuda").manual_seed(seed)
        res = pipe(prompt, negative_prompt=NEG, image=init, control_image=cond, strength=strength,
                   num_inference_steps=a.steps, controlnet_conditioning_scale=a.cn_scale,
                   guidance_scale=6.0, generator=g).images[0]
        dt = time.time() - t0
        out = cv2.cvtColor(np.array(res), cv2.COLOR_RGB2GRAY)
        out = cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC)
        m = alignment(src, out, lab)
        keep = m["wall_recall"] >= a.min_recall and m["new_ink"] <= a.max_new_ink
        rec = {"stem": stem, "scale": round(s, 3), "strength": round(strength, 3), "prompt": PROMPTS.index(prompt),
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
