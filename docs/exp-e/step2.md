# Experiment E step 2: diffusion restyling of synthetic plans, for training only

_Branch exp/restore-read-verify. Started 2026-11-30 (CET). Everything here is synthetic training
data unless a row is marked **real**._

## Rule

Generated images are training inputs only. They never reach inference or a user; the model that
would ship is an ordinary segmenter that sees only the user's scan. Labels always come from the
synthetic generator (exact), never from the diffusion model. Solid / poché walls are not used until
the held-out-style retirement (decision 1, Kevin 2026-11-30) is merged into main; the new held-out
style is not imitated.

## What exists (checked 2026-11-30)

- **WAFFLE** (Ganz et al., 2024, arXiv 2412.00955) trains a ControlNet on CubiCasa5k layout maps
  for in-the-wild floor plans; its diffusion-based wall segmentation beat a ResNet baseline
  (IoU 0.632 vs. 0.488 on their benchmark). Closest prior work; it uses diffusion as the
  segmenter, not as a training-data generator.
- **ScribbleGen** (arXiv 2311.17121): ControlNet-conditioned generated training images for
  segmentation. Warns that naive synthetic augmentation can *hurt*, so a control run is needed.
- **Active-learning ControlNet guidance** (arXiv 2503.09221) and the ISPRS 2026 paper (SD + LoRA +
  ControlNet for aerial building data) follow the same idea for other domains.
- **CUT** (Park et al. 2020, arXiv 2007.15651; synthetic-to-real refinement in Imbusch et al.,
  CASE 2022): unpaired translation trained on unlabelled real images. Not tried here (needs its
  own training; the paper itself notes deformations and hallucinations at full resolution).
- No work found that restyles labelled floor plans into historic-scan appearance while keeping the
  labels and checking the alignment. That combination is what this step builds.

## Method (built)

`scripts/exp_e/step2_restyle.py` (venv `~/kelpod-runs/exp-e/venv-diff`: torch 2.6 cu124,
diffusers 0.31, transformers 4.46.3), per synthetic training page:
1. downscale to 0.4-0.65 of the 200-dpi page (low-resolution scan), multiples of 64;
2. Stable Diffusion 1.5 img2img, strength 0.7-0.8, guidance 6, 20 UniPC steps;
   ControlNet v1.1 lineart (scale 0.7) on the inverted page keeps the line geometry;
   IP-Adapter (scale 0.5-0.8) takes the appearance from a random 768 px crop of one of 59 real
   public scans (LABW Staatsarchiv Ludwigsburg K 412 IV, CC BY 4.0, `labw-commons/preview-fl`,
   reserved for this and excluded from test-real); a generic prompt (ink on paper, scan);
3. back to the label size, grayscale;
4. **alignment filter** against the source page and its label map; all must pass:
   - `wall_recall` >= 0.88: source wall ink still ink in the output (2 px tolerance, because the
     VAE moves thin lines by a pixel or two);
   - `new_ink` <= 0.06: share of output ink farther than 3 px from any source ink;
   - `new_thick` <= 0.15: thick strokes outside the label walls that were not thick in the source,
     relative to the wall area (catches invented wall stubs);
   - `tile_new_max` <= 0.12: worst 64 px tile of new ink (a global mean hides one local stub).
   Thresholds calibrated by eye on 24 probe pages. **Known gap:** a thin door leaf redrawn as a
   double line right on the source line passes all four checks (seen once in the probe).

Training (`scripts/exp_e/step2_train.sbatch`): fine-tune each main checkpoint (learned-v1 seed 1
and 2, `best.pth`) for 12k iterations, lr 3e-4, with the learned-v1 mix plus `synth_diff` at 0.25.
**Control:** the same fine-tune without `synth_diff`, so a gain cannot come from extra training.

## Probe and sweep (synthetic, measured)

| Setting (12-20 pages each) | Look | Pass global filter |
|---|---|---|
| ControlNet 0.9, strength 0.35-0.6, no style ref | clean low-res re-render, text garbled | (old metric, not comparable) |
| ControlNet 0.9, strength 0.6 / 0.75 / 0.9 | still a clean re-render at every strength | 0 / 0 / 0 (strict metric without tolerance) |
| + IP-Adapter, strength 0.75, ControlNet 0.6 | pencil / aged drawing look, varied hatching | 9 / 12 |
| + IP-Adapter, strength 0.9, ControlNet 0.5 | strong look, walls drift | 0 / 12 |
| + IP-Adapter, strength 0.9, ControlNet 0.75 | strong look | 5 / 12 |

Full run (synth_v1 seeds, 3000 attempts): 1146 kept (38 %). Failing checks (a page can fail
several): tile_new_max 1368, new_ink 1134, new_thick 385, wall_recall 329.

Visual audit of 8 random kept pages from the full run: walls aligned with the labels on 8/8;
room text garbled on all (irrelevant for the segmentation labels, but these pages must never be
used to train OCR); 1 page with an invented stair symbol between furniture (not a wall).
Realism is moderate: lighter pencil-like strokes and texture, no paper tone (grayscale).

## Results

_Pending: generation array 132383, controls 132395/132396, fine-tunes with synth_diff, then
evaluation (5 real plans + 150 val-synth, both seeds, via step 0's runner)._

## Slurm jobs

| Job | Why | Request | Expected | Measured |
|---|---|---|---|---|
| 132362 | probe, 20 pages | 1 GPU, 4 CPU, 40 min | < 0.2 GPU-h | failed at import (~1 min) |
| 132364 | probe again | same | < 0.2 GPU-h | 1.5 min, 0.03 GPU-h (V100, 2.4 s/page) |
| 132366-68 | strength sweep, 12 pages each | 1 GPU each, 20 min | 0.15 GPU-h | ~3 min each, ~0.15 GPU-h |
| 132376-78 | IP-Adapter sweep | 1 GPU each, 20 min | 0.15 GPU-h | ~3-4 min each, ~0.2 GPU-h |
| 132383 (array 0-9) | generate 3000 attempts from synth_v1 | 1 GPU, 4 CPU, 50 min each | 3.6 GPU-h | 9-15 min per task, ~2.1 GPU-h (from file times; sacct down); 1146 of 3000 kept (38 %) |
| 132467/132468 | fine-tune s1/s2 with synth_diff | ampere A6000, 16 CPU, 3 h | 0.6 GPU-h each | pending |
| 132395/132396 | control fine-tune s1/s2 (no synth_diff) | ampere A6000, 16 CPU, 3 h | 0.6 GPU-h each | running |
