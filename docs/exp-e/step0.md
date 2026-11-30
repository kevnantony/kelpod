# Experiment E, step 0: restoration before segmentation (cheap probe)

Status: probe finished. Real = the 5 real plans (not a benchmark, see caveats). Synthetic = val-synth.
Nothing here is a promotion claim; no test split was touched. Written 2026-12-01.

## 1. What exists (from my own knowledge, cut-off mid-2026; no web search was run, so check links)

| Candidate | Licence | Note |
|---|---|---|
| Real-ESRGAN (Wang et al. 2021), `RealESRGAN_x4plus` | BSD-3 | general photo SR, x4; https://github.com/xinntao/Real-ESRGAN |
| Real-ESRGAN `x4plus_anime_6B` | BSD-3 | 6-block RRDB trained on anime/line art; the closest "line-art" official variant |
| Real-ESRGAN `realesr-animevideov3`, `realesr-general-x4v3` | BSD-3 | small SRVGGNet variants, not tried |
| SwinIR (real-world SR) | Apache-2.0 | transformer SR, heavier; not tried |
| waifu2x, APISR, AnimeSR, "line-art" fine-tunes | MIT / mixed | anime-oriented; APISR is GPL-3 or similar, not tried |
| Classical: non-local means, adaptive threshold + morphological closing, unsharp mask | OpenCV, Apache-2.0 | baselines: does a network add anything? |

Chosen (cheapest first): (1) `nlm_unsharp`, (2) `adaptive_close` (both classical), (3) Real-ESRGAN anime_6B,
(4) Real-ESRGAN x4plus. SwinIR and the others were skipped (no blocker: Real-ESRGAN weights installed in minutes;
skipped for time, and the result below does not suggest more SR variants would change the picture).
All are in `CREDITS.md`. Weights in `~/kelpod-models/restore/` (not git).

## 2. How it works (code)

- `src/kelpod/restore/` : `classical.py`, `rrdbnet.py` (RRDBNet re-implemented for inference, torch only),
  `support.py` (ink-support check), `__init__.py` (`restored_page`).
- `kelpod.pipeline.convert(restore=...)`, default off. Env: `KELPOD_RESTORE=<classical name>` or
  `KELPOD_RESTORE_IMAGE=<path of a restored gray image>`; `KELPOD_SUPPORT=1` also reports support for the raw run.
  The restoration is applied to the **cleaned page** (200 dpi, already deskewed), so pixel coordinates are identical
  by construction. SR is x4 then INTER_AREA back to page size (labels stay valid). The restored image replaces only
  the page the segmenter sees (ink re-binarised with the pipeline's own `clean_image(deskew=False)`).
  **OCR, dimension reading, scale and geometry always use the original cleaned page** (so stamps and dimensions are read
  from the original). The restored page is never an output.
- Ink-support check (hard rule): for every wall segment found on the restored image, the share of its centreline
  samples that lie within 3 px (dilated, elliptical) of ink in the original cleaned page (`support_center`, length-weighted
  per plan), plus a band variant (all pixels of the wall's thickness, `support_band`, more lenient for outline walls).
  A wall is flagged below 0.5; a plan is flagged below 0.8. The raw run's own walls are also checked (calibration:
  what support looks like with no restoration).
- Scripts: `scripts/exp_e/step0_common.py|prep|restore_gpu|run|report.py`, sbatch files `step0_*.sbatch`.
  Outputs under `runs/exp-e/step0/` (gitignored: cleaned pages, restored images, rows, logs, `report.md`).
  Private historic plans and any derived images stay there; only numbers are in this file.

## 3. Real plans (real; 2 seeds; agent labels for the 3 historic plans)

"Room IoU" is the scorer's mean Hungarian IoU with the pipeline's own scale (oracle-scale value in brackets).
Wall F1 likewise. Scale error is the same for all methods (scale comes from the plan scale / dimensions, not from the
segmentation): villa-garten-vorhof 36.6 %, villa-gundel 68.4 %, tafel71 90.8 %.
Support = `support_center` (band variant in `runs/.../report.md`). `*` = below 0.8.

| plan | method | seed | rooms found (gt) | closure | room IoU (oracle) | wall F1 (oracle) | support centre | walls |
|---|---|---|---|---|---|---|---|---|
| villa-garten-vorhof | raw | 1 / 2 | 11 / 9 (19) | 0.75 / 0.50 | 0.07 (0.41) / 0.03 (0.29) | 0.24 (0.86) / 0.24 (0.84) | 0.94 / 0.96 | 139 / 188 |
| | nlm_unsharp | 1 / 2 | 12 / 8 | 0.86 / 0.36 | 0.07 (0.42) / 0.03 (0.21) | 0.24 (0.87) / 0.23 (0.83) | 0.94 / 0.95 | 150 / 164 |
| | adaptive_close | 1 / 2 | 6 / 1 | 0.67 / 0.0 | 0.02 (0.19) / 0.00 (0.05) | 0.22 (0.81) / 0.24 (0.62) | 0.89* / 0.91 | 156 / 125 |
| | realesrgan_anime6b | 1 / 2 | 9 / 11 | 0.62 / 0.89 | 0.05 (0.32) / 0.07 (0.40) | 0.21 (0.83) / 0.23 (0.86) | 0.96 / 0.96 | 131 / 197 |
| | realesrgan_x4plus | 1 / 2 | 13 / 13 | 1.0 / 0.70 | 0.07 (0.51) / 0.03 (0.42) | 0.23 (0.87) / 0.24 (0.87) | 0.96 / 0.95 | 165 / 221 |
| villa-gundel-drempelgeschoss | raw | 1 / 2 | 1 / 0 (7) | 1.0 / 0.0 | 0.04 (0.04) / 0.00 | 0.19 (0.35) / 0.21 (0.38) | 0.79* / 0.76* | 15 / 11 |
| | nlm_unsharp | 1 / 2 | 1 / 0 | 1.0 / 0.0 | 0.04 / 0.00 | 0.19 (0.47) / 0.21 (0.45) | 0.79* / 0.78* | 12 / 14 |
| | adaptive_close | 1 / 2 | 1 / 0 | 1.0 / 0.0 | 0.01 (0.04) / 0.00 | 0.18 (0.45) / 0.21 (0.39) | 0.78* / 0.75* | 20 / 17 |
| | realesrgan_anime6b | 1 / 2 | 1 / 0 | 1.0 / 0.0 | 0.04 (0.05) / 0.00 | 0.17 (0.40) / 0.17 (0.45) | 0.79* / 0.76* | 15 / 11 |
| | realesrgan_x4plus | 1 / 2 | 1 / 0 | 1.0 / 0.0 | 0.04 / 0.00 | 0.19 (0.36) / 0.17 (0.42) | 0.78* / 0.76* | 12 / 10 |
| bauernhaeuser tafel71 (plans 2 and 3 scored on one graph; 7 and 6 gt rooms) | all 5 | 1 / 2 | 0 / 0 | 0.0 | 0.00 | 0.20-0.29 (0.18-0.21) | raw 0.92 / 0.98; nlm 0.85* / 0.90; adaptive 0.67* / 0.52*; anime 0.91 / 0.98; x4plus 0.98 / 0.98 | 3 (adaptive 9 / 23) |
| efh-erdgeschoss-550 (DIN, no labels) | raw | 1 / 2 | 1 / 1 | 1.0 | - | - | 0.97 / 0.92 | 26 / 24 |
| | nlm_unsharp | 1 / 2 | 1 / 1 | 1.0 | - | - | 0.97 / 0.94 | 21 / 20 |
| | adaptive_close | 1 / 2 | 3 / 4 | 1.0 | - | - | 0.96 / 0.92 | 37 / 45 |
| | realesrgan_anime6b | 1 / 2 | 2 / 1 | 1.0 | - | - | 0.97 / 0.95 | 19 / 27 |
| | realesrgan_x4plus | 1 / 2 | 1 / 1 | 1.0 | - | - | 0.96 / 0.96 | 19 / 22 |
| positionsplan-fig134 (DIN, no labels) | raw | 1 / 2 | 0 / 0 | 0.0 | - | - | 0.61* / 0.52* | 17 / 20 |
| | nlm_unsharp | 1 / 2 | 1 / 0 | 1.0 / 0.0 | - | - | 0.60* / 0.60* | 26 / 17 |
| | adaptive_close | 1 / 2 | 0 / 0 | 0.0 | - | - | 0.52* / 0.50* | 14 / 36 |
| | realesrgan_anime6b | 1 / 2 | 0 / 0 | 0.0 | - | - | 0.67* / 0.54* | 12 / 22 |
| | realesrgan_x4plus | 1 / 2 | 0 / 0 | 0.0 | - | - | 0.64* / 0.54* | 24 / 20 |

(The two DIN plans have no wall-length/room labels, so only rooms, closure, walls, support are given; the DIN plans'
scale source is not changed by restoration since OCR/dimensions come from the original.)

Reading (real, 5 plans, 2 seeds; not a benchmark):
- No restorer turns "0 rooms" into "some rooms" in a way that survives the second seed. tafel71 stays at 0 rooms for
  every method and seed. villa-gundel stays at 1/0 rooms (seed 1 / 2) for every method. fig134: only `nlm_unsharp` seed 1 gets
  1 room, seed 2 gets 0 (a seed flip, not a gain).
- The best-looking effect is villa-garten-vorhof under Real-ESRGAN x4plus: 13 rooms for both seeds (raw 11 / 9) and the
  oracle-scale room IoU 0.51 / 0.42 (raw 0.41 / 0.29). Seed noise on this plan is as large as the raw-to-restored change
  (raw alone moves 11 to 9 rooms between seeds). One plan, one restorer; treat as a lead to re-check, not a result.
- `adaptive_close` (hard binarisation) is worst: fewer rooms on villa-garten-vorhof (6 / 1), many more walls on tafel71 (9 / 23
  instead of 3) with low support (0.52 to 0.67), so it would be rejected by the ink-support rule.
- Ink support: the networks do not lower support (anime_6B / x4plus: within +-0.1 of raw on every plan, often higher);
  the classical methods do (`adaptive_close`: tafel71 seed 2 0.52 vs raw 0.98, villa-garten-vorhof seed 1 0.89 vs 0.94;
  `nlm_unsharp` tafel71 seed 1 0.85 vs 0.92). The low values (0.5 to 0.8) are on plans whose raw walls are already weakly supported (fig134, villa-gundel: thin double-line
  walls, so the centreline falls between the two lines, which the 3 px tolerance does not bridge; the band variant is
  0.84 to 0.91 on villa-gundel). So the check is calibrated against the raw run, and the 0.8 plan threshold flags even
  un-restored plans; use "restored minus raw" support as the gate (largest drop here -0.46, `adaptive_close` on tafel71,
  seed 2) rather than the absolute value.

## 4. val-synth (synthetic, n = 150 plans = first 150 of the manifest, paired by plan, same seed, learned-v1)

Means with the paired difference to raw in brackets. Full table: `runs/exp-e/step0/report.md`.

| seed | method | correct_closed | closed | room IoU | wall F1 | edit cost |
|---|---|---|---|---|---|---|
| 1 | raw | 0.973 | 0.987 | 0.979 | 0.998 | 0.607 |
| 1 | nlm_unsharp | 0.970 (-0.007) | 0.985 | 0.981 (+0.001) | 0.998 | 0.474 (-0.053) |
| 1 | adaptive_close | 0.960 (-0.013) | 0.967 | 0.977 (-0.002) | 0.999 | 0.613 (+0.007) |
| 1 | realesrgan_anime6b | 0.973 (0.000) | 0.987 | 0.980 (0.000) | 0.999 | 0.553 (-0.053) |
| 1 | realesrgan_x4plus | 0.960 (-0.013) | 0.973 | 0.977 (-0.002) | 0.998 | 0.620 (+0.013) |
| 2 | raw | 0.967 | 0.980 | 0.978 | 0.999 | 0.647 |
| 2 | nlm_unsharp | 0.980 (+0.013) | 0.993 | 0.980 (+0.002) | 0.999 | 0.527 (-0.120) |
| 2 | adaptive_close | 0.973 (+0.007) | 0.993 | 0.980 (+0.002) | 0.998 | 0.613 (-0.033) |
| 2 | realesrgan_anime6b | 0.973 (+0.007) | 0.987 | 0.979 (+0.001) | 0.999 | 0.547 (-0.100) |
| 2 | realesrgan_x4plus | 0.980 (+0.014) | 0.993 | 0.981 (+0.003) | 0.999 | 0.561 (-0.095) |

Bootstrap 95 % CIs of the paired differences (2000 resamples) include 0 for correct_closed and room IoU in almost all
cells, and for edit cost in all but anime_6B seed 2. Correct-closed changes by 0 to 3 plans out of 150 either way.
Verdict: **no regression beyond noise** on val-synth (only 150 synthetic plans, clean; it says nothing about real scans).
Mean support is 0.93 to 0.94 for every method, no synthetic plan below 0.8.
Caveat: `edit_cost` changes are driven by a handful of plans (3 to 6 better / 0 to 2 worse per cell).

## 5. Conclusion for step 0

On 5 real plans (2 DIN web, 3 historic) off-the-shelf SR / restoration before segmentation does not make the pipeline
read the plans it cannot read now (tafel71, villa-gundel, fig134 remain at 0 to 1 rooms). One lead: Real-ESRGAN x4plus
on villa-garten-vorhof (more rooms and higher oracle IoU for both seeds), within seed noise of a single plan. The classical
`nlm_unsharp` is as good as the networks on every plan, so a network adds nothing demonstrated here. Everything is cheap
(GPU 0.1 to 0.3 h for 155 pages), so the idea can be re-tested in step 1 as one candidate among several, with the support
check as gate. Not tried: SwinIR, other line-art models, SR at higher working resolution (here the SR output is
downsampled back to the page size, which discards much of the SR gain on small plans; segmenting the x4 image at a
rescaled DPI is an idea, unbuilt), fine-tuning the segmenter on restored images.

## 6. Slurm jobs (every job; agent node has no sacct: `sacct` fails (slurmdbd down), so times come from my per-plan
`runtime_s` and the job's own timing file)

| Job | Why | Request | Expected | Measured |
|---|---|---|---|---|
| 132301 | clean + render 155 pages | 1 CPU, 4 G, 30 min | 0.1 CPU h | 2 min 1 s = 0.03 CPU h |
| 132302 (array 0-59) | raw, nlm_unsharp, adaptive_close x 2 seeds x 10 chunks, CPU pipeline | 60 x (1 CPU, 4 G, 40 min) | 2.6 CPU h (from one small smoke plan: 6 s/plan) | about 8.1 CPU h of pipeline time (mean 29 s/plan on the 1300x1500 synth pages, 5x my estimate; I sized from a small real plan, a sizing error). Task 20 (nlm s1 chunk 0, with the real plans) produced no output within the 40 min limit; rerun below |
| 132363 | GPU smoke, 8 pages | 1 GPU (volta), 2 CPU, 16 G, 1 h | 0.01 GPU h | cancelled after ~3 min: torch 2.15 wheel needs a newer driver than 12.4, fell back to CPU. Fixed with torch 2.6+cu124 |
| 132369 | GPU smoke, 8 pages, anime_6B | same | 0.01 GPU h | 29.6 s inside job (V100 PCIE): 2.1 to 2.9 s per 1300x1500 page, 10 s for the 3500x2044 plan |
| 132379 | anime_6B, 155 pages | 1 GPU, 2 CPU, 16 G, 1 h | 0.12 GPU h (155 x 2.7 s) | 391.7 s = 0.11 GPU h (V100 PCIE) |
| 132380 | x4plus, 155 pages | same | 0.4 GPU h (23 vs 6 blocks) | 971.6 s = 0.27 GPU h (V100 SXM3) |
| 132399 (array 0-19) | anime_6B pipeline x 2 seeds x 10 chunks | 20 x (1 CPU, 4 G, 40 min) | 2.5 CPU h | about 2.4 CPU h |
| 132447 (array 0-19) | x4plus pipeline | same | 2.5 CPU h | about 2.0 CPU h; task 16 incomplete (13 of 16 plans), rerun below |
| 132470, 132471 | reruns of the two failed tasks | 1 CPU | - | cancelled within seconds (I re-submitted with a longer limit) |
| 132472 (task 20), 132473 (task 16) | reruns with --time 2 h | 1 CPU, 4 G, 2 h each | 0.4 CPU h each | finished (16 and 15 rows; about 0.4 CPU h each) |

Total: about 13 CPU h of pipeline time + 0.4 GPU h + 0.4 CPU h of cleaning/smoke. No job idled or waited on input; the
two failures were killed by the 40 min limit or the node (cause not diagnosed; the logs are empty). The agent node ran
only one single-plan smoke test (21 s).

## 7. Caveats

- 5 real plans (3 with agent-made labels), 2 seeds: a probe, not a benchmark. Room counts jump by +-2 between seeds on
  the same image.
- The restoration works on the cleaned 200 dpi page and the output is brought back to page size, so SR is used as
  a denoiser here, not as extra resolution.
- The hard rule is implemented as a measurement (support fraction per plan, flagged walls listed in the row JSON of the
  raw/restored run), not yet as an automatic reject in the pipeline: a restored page that fails the check is still segmented,
  the report says so. Step 1 should turn it into a gate.
- `val-synth` first 150 plans only; no test split was used.
