# Experiments

Hypothesis, change, data, GPU hours (with justification), results, decision. Append only.

## restore-read-verify: experiment E (2026-11-30, branch exp/restore-read-verify, not gated, in progress)

- **Idea (Kevin, refined):** get real low-quality plans into the style the segmenter handles without
  letting a generative model invent geometry. Step 0 restoration before segmentation; step 1
  dimensions-first geometry with candidate selection and a per-plan confidence; step 2 diffusion
  restyling of synthetic plans for training only; step 3 test-real pre-annotation tooling.
  Running summary: `EXP_E_REPORT.md`; per-step write-ups: `docs/exp-e/step{0,1,2,3}.md`.
- **Base:** main 38b724a + exp/vlm-reader (experiment D reader, merged) + dev scorer from
  exp/historic-v3 (`scripts/dev/realdev_score.py`, agent labels on the 3 historic plans).
- **Slurm jobs (why / request / expected / measured):** listed per step in `docs/exp-e/step*.md`
  and summarised here when measured.
  - 132362 step 2 restyle probe: 20 synthetic train pages through SD 1.5 + ControlNet lineart, to
    measure s/page and the alignment filter's keep rate before sizing the real generation.
    1 GPU (ampere/volta), 4 CPU, 40 min limit; expected < 0.2 GPU-h. Failed at import
    (transformers too new for diffusers 0.31), ~1 min.
  - 132364 the same probe after pinning transformers 4.46.3: measured 1.5 min wall on a V100
    (~2.4 s/page, 20 pages) = 0.03 GPU-h. All 20 rejected by a buggy recall metric (fixed).
  - 132366-132368 strength sweep 0.6 / 0.75 / 0.9 (12 pages each, ControlNet lineart only): output
    stays a clean low-res re-render at every strength; ~3 min each, 0.15 GPU-h total.
  - 132376-132378 IP-Adapter style references (59 public LABW scans, CC BY 4.0, reserved for this
    and excluded from test-real) x strength/ControlNet scale: realistic pencil/aged look at
    strength 0.75, ControlNet 0.6 (9/12 pass the global filter); 4.3 s/page; 0.15 GPU-h total.
  - 132383 generation array 10 x 300 synth_v1 pages (strength 0.7-0.8, ControlNet 0.7,
    IP-Adapter 0.5-0.8) into ~/kelpod-data/train/synth_diff; sized from 4.3 s/page:
    expected 3.6 GPU-h (10 x ~22 min, 50 min limit each).

## baseline-v2-diag (2026-11-30, branch exp/baseline-v2-diag = main, diagnostic locked run)

- **Purpose:** baseline-v2 is closed on ~89 % but correct-closed on only 68-70 % of held-out-style
  plans, and dev data does not reproduce it (scale-robust). The new report-only diagnostic
  aggregates (eval/diagnostic-aggregates) show which correct-closed condition fails, the
  scale_source mix and the area/scale error distributions, as aggregates only.
- **Run:** main vs main through promotion_check.sh --slurm (logged in TEST_LOG like every locked
  run; it fails rule 2 by design). No per-item inspection. CPU only: ~4000 runs, shards on
  pascal,volta,ampere (~60-70 CPU-h).
- **Result (Slurm 132206, aggregates only; FAIL by design, identical code Δ correct-closed
  +0.1 pp):** test-synth (held-out style): correct-closed fails for 32.7 %; per condition not closed
  11.3 %, a room IoU < 0.85 19.0 %, room count 9.0 %, **total area error > 3 % 25.0 %**; failing
  ONLY on area: 11.7 % (largest single cause). Scale error median 0.1 % (p90 0.6 %), but total
  area error median 1.1 % (dev 0.2 %), 3-10 %: 19.7 %, > 10 %: 5.3 %. scale_source dimensions
  92 %, plan_scale 6 %. test-ood-resplan: area error > 3 % on 98.7 % (median 6.3 %), scale error
  median 0.0 %. **Conclusion:** area is lost in geometry (wall faces / thickness / room polygons),
  not in scale; likely heavier line weights or fills make walls measure thicker. Next:
  exp/wall-faces.

## scale-robust (2026-11-30, branch exp/scale-robust, hypothesis refuted, closed)

- **Hypothesis:** baseline-v2 is closed on 89 % but correct-closed on only 68-70 % of held-out-style
  plans (mean total area error 3.1-3.6 %) because dimension OCR degrades with unseen fonts, so the
  metric scale is off.
- **Dev evidence (val-synth 200, hard proxy with unseen non-held-out fonts 100):** median scale
  error 0.05 %, none > 1 %; closed-but-incorrect plans: 2 and 3, almost none from area. Not
  reproduced; the held-out gap has another cause (unknown: only aggregates may be seen).
- **Built anyway:** chain decoding on by default (ported from din-web-v2), confidence-weighted
  scale consensus, unit-slip repair, room-stamp arbitration. Stress test (corrupted OCR on 40
  proxy plans): with a common-factor misread on all labels correct-closed 0.025 (main) -> 0.775.
- **Val smoke:** val-synth correct-closed 0.980 -> 0.990; OOD unchanged; rule 3 flags
  ext_wall_length_error 0.0001 -> 0.0002 and gross_volume_error 0.0002 -> 0.0003 (relative +34-49 %
  on near-zero values; chain decoding moves exterior lengths ~0.02 %). Not gated; closed.
- **Protocol observation for the founders:** relative tolerances flag changes on near-zero error
  metrics that are irrelevant in absolute terms. Not changed by the agent (it would favour the
  branch that just failed on it).
- **Next:** eval/diagnostic-aggregates (report failure-reason and scale aggregates in locked runs).

## collaborator docs (2026-11-30, branch docs/collaborator-onboarding, docs only)

- **Why:** Arsha joins as a collaborator; she needs contribution rules (`AGENTS.md`), a history of
  what was done and failed (`docs/PROGRESS.md`) and a setup guide whose commands were run
  (`docs/SETUP.md`). No pipeline, model or evaluation change; nothing is promoted or merged.
- **Job:** Slurm 131967 `kelpod-docs`, 2 CPUs, 8 GB, no GPU, on a compute node (not the login
  node). Expected: under 1 CPU-h (one fresh clone, `uv sync`, two test runs, a few conversions).
  Measured: about 0.3 CPU-h of CPU time (cgroup `cpu.stat` of the job when the files were
  finished: 0.277 CPU-h; both test runs took 2 min 37 s and 5 min 35 s wall on the 2 CPUs); 0 GPU-h.
- **Checked:** every command in SETUP.md from a fresh clone (details at the end of that file).

## historic-v3 gate (2026-11-30): INVALID run, false PASS (eval bug), not promoted

- exp/historic-v3 (historic-v2 on baseline-v2; door-gap bridging + close_free_ends with one area
  gate; scale bars, sheet splitting, exterior spaces) passed val smoke without rule-3 flags. Real
  dev (3 historic plans, agent labels): Tafel 71 plan 2 room IoU 0.00 -> 0.73, plan 3 0.00 ->
  0.37, Gundel 0.04 -> 0.37, villa 0.07 -> 0.07.
- Gate attempts: 130886 failed in pytest (a new eval test assumed >= 2 physical cores; fixed on
  eval/test-workers-cores, merged). 130888 (--slurm): **all 16 shards crashed** because the scorer
  validates candidate results with main's strict PlanGraph and the branch adds `Room.exterior`;
  the merge job never ran, yet the gate printed **"PASS"** (locked_eval_slurm.sh returned 0).
  No decision, no TEST_LOG line, budget not used. **Not promoted.**
- Fixing both eval bugs on eval/gate-integrity (PASS only with a completed merge decision and a new
  TEST_LOG line; tolerant scoring of new optional result fields). Then rerun the historic-v3 gate.
- **Locked run 1 of 2 (2026-11-30, job 130932, valid; dropped field `rooms[].exterior`): FAIL.**
  Neutral on the protocol splits, as expected: primary correct-closed +0.3 / +0.4 pp (CI incl. 0),
  room IoU -0.007 / -0.001, edit cost +1 %; seed 1 flags room_count_error on fresh. Its gains are
  on real historic plans, which no frozen split contains. One locked run left; not rerun until the
  founders decide how real-plan gains are promoted (README question).

## ood-geometry -> PROMOTED as baseline-v2 (2026-11-29)

- **Change:** close dangling wall ends (snap <= 0.40 m; extend along the wall up to 3.0 m) only if
  the closure is needed to close a room ring (leave-one-out on enclosed area); joins must not bend
  the wall. Diagnosis on val-resplan: most open rooms came from partitions stopping 1-3 m short or
  T-junctions 8-30 cm short. CPU only (val smoke 2 x 2.2 h on a full node; gate 4.2 h).
- **Locked run 1 (Slurm 130739), worse seed s2:** test-synth correct-closed 0.537 -> 0.630
  (+9.3 pp [+6.0, +12.7]), edit cost -12.9 %; fresh 0.605 -> 0.690 (+8.5 pp), edit cost -20.7 %;
  test-ood room IoU CubiCasa 0.126 -> 0.184, ResPlan 0.626 -> 0.698, Swiss 0.557 -> 0.634
  (correct-closed on test-ood stays ~0); primary room IoU +0.057 [+0.050, +0.064]; no rule-3
  regression; runtime unchanged. Rules 1-6 pass. **Promoted: main = baseline-v2.**

## vlm-reader: experiment D, a VLM reads the plan (2026-11-29, branch exp/vlm-reader, not gated)

- **Hypothesis:** a vision-language model is good at the semantics that break on real plans (room
  stamps, dimension values and units, overall size, exterior spaces, several drawings per sheet)
  and bad at pixel positions. Used as the *reader*, with CV still the *geometer*, it should close
  more plans correctly.
- **Literature check (web, snippets only, not verified in full):**
  - AECV-Bench 2026: VLMs reach ~0.95 on text/OCR QA in drawings but only 0.40-0.55 on symbol
    counting.
  - Zero-shot room-area estimation by VLMs is clearly below image analysis.
  - FloorplanVLM 2026 is a trained (not zero-shot) model.
  - 2026 work on LLM-guided parsing pairs YOLO walls with an LLM room graph.
  - Consistent message: use VLMs for text and semantics, not coordinates.
- **Change (all behind `KELPOD_VLM=1` / `convert(vlm=True)`; off = main's behaviour):**
  - `src/kelpod/vlm/`: Gemma 4 31B (`gemma-4-31b-it`) via KISSKI, cached (model, prompt hash,
    image hash), key limits enforced in the client.
  - Prompt v1, and prompt v2 (stricter room definition plus dimension chains); JSON output.
  - The reading is used for:
    - crop to the main drawing;
    - drop OCR dimensions the VLM never read;
    - scale from the overall size if both extents fit the CV walls within 4 %;
    - add or correct room stamps;
    - drop closed areas labelled only as exterior;
    - a closure search over 24 looser gap/junction tolerances, keeping the variant that closes the
      most stamped rooms (base parameters win ties).
- **Reading alone (`scripts/vlm_reader_eval.py`):**
  - val-synth 200, synthetic, v2, native: overall width/depth within 1 % on 200/200; room names
    1.00; stamped areas 1.00; dimension values recall 0.86, precision 0.97.
  - v1 vs v2 (20 plans): dimension recall 0.59 vs 0.86. 2x upscale: no gain.
  - Real DIN web plans (agent labels by eye; not ground truth):

    | plan | native v1 | native v2 | up2 v2 | tiles v2 |
    |---|---|---|---|---|
    | Positionsplan: overall 10.50 x 14.70 m | exact | exact | exact | exact |
    | Positionsplan: dim recall / precision | 0.58 / 0.95 | 0.88 / 0.88 | 0.85 / 0.90 | 0.97 / 0.43 |
    | efh: room names found (of 11) | 8 | 8 | 8 | 8 |
    | efh: stamped areas right (of 10) | 5 | 5 | 4 | 5 |
    | efh: exterior (2 terraces) | 2/2 | 2/2 | 2/2 | 2/2 |

    efh total dimensions are illegible at 550 px ("13?0"; the VLM reads 13.80 x 13.69 m, the
    outermost chain sums to 13.17 m), so there is no scale reference for efh.
  - Latency: median 52 s, p95 72 s, max 109 s per request; median 1.1k prompt / 2.5k completion
    tokens.
- **Pipeline per plan, main (detached worktree at a885e7e) vs. VLM side (same harness as
  locked_eval, offline from the cache, learned-v1):**
  - Plans where either side was killed by the node (SIGBUS, exit -7, transient, on both sides, 1-2
    per job) are excluded pairwise.

    | run (val-synth, synthetic) | n | correct-closed main -> vlm (better/worse) | edit cost | room IoU |
    |---|---|---|---|---|
    | all parts, seed 1 (job 130758) | 200 | 0.945 -> 0.980 (7/0) | 0.780 -> 0.535 | 0.972 -> 0.980 |
    | all parts, seed 1, rerun (130780) | 198 | 0.944 -> 0.980 (7/0) | 0.788 -> 0.540 | 0.972 -> 0.980 |
    | all parts, seed 2 (130781) | 199 | 0.920 -> 0.950 (6/0) | 0.894 -> 0.709 | 0.963 -> 0.971 |
    | ablation: no search (130777) | 200 | 0.945 -> 0.945 (0/0) | 0.780 -> 0.780 | 0.972 -> 0.972 |
    | ablation: no dimension filter (130776) | 199 | 0.945 -> 0.980 (7/0) | 0.784 -> 0.538 | 0.972 -> 0.980 |
    | ablation: dimension filter + search only (130778) | 200 | 0.945 -> 0.980 (7/0) | 0.780 -> 0.535 | 0.972 -> 0.980 |
    | ablation: search only, OCR stamps (130773) | 198 | 0.944 -> 0.980 (7/0) | 0.788 -> 0.540 | 0.972 -> 0.980 |
    | ablation: search only, OCR stamps, rerun with both sides in one job (130782) | 200 | 0.945 -> 0.980 (7/0) | 0.780 -> 0.535 | 0.972 -> 0.980 |

  - Real DIN web plans (both sides, seed 1 and seed 2):
    - efh: 0 rooms both sides with seed 1. With seed 2: main 1 unnamed room, footprint
      5.8 x 6.4 m (1:100 guess, wrong); VLM side 0 rooms, scale from the VLM, footprint
      13.7 x 12.7 m, 44 walls, 9 components.
    - Positionsplan: 0 rooms on both sides, both seeds. Scale from OCR dimensions, about right on
      both (43.6 mm/px vs ~43.7 measured by hand). The VLM's 10.50 x 14.70 m was rejected because
      the raw CV wall extent includes the legend hatching.
  - Pipeline runtime without the API call: +5 s (seed 1, contended node), +0.1 s (seed 2). With
    the API call: +~52 s per plan, which fails the +25 % rule unless it is run concurrently.
- **Attribution:** all closure gains on synthetic plans come from the closure search, and OCR
  stamps alone drive it equally well. The VLM-specific constraints change nothing measurable on
  synthetic plans (OCR already reads them well). On the 2 real plans the CV walls are too broken
  for any constraint to close rooms.
- **Jobs (CPU, ampere / volta; expected vs measured):**
  - Sizing assumption: 2 sides x 202 plans at 10-25 s per run, about 1.5-2.5 CPU-h per full run.
    Measured 70-200 s per run on shared nodes (8-24 pipeline CPU-h per full run, 10-25 CPU-h
    allocated). The underestimate came from node contention: up to 5 of these jobs were on one
    node.
  - 130751: failed at once (`/usr/bin/time` missing).
  - 130752-57: cancelled before they started (worker count / missing results).
  - 130759-61: ablations invalid (`sbatch --export` split the comma list, so `KELPOD_VLM_PARTS`
    held only its first item); about 18 CPU-h wasted, results moved to `runs/vlm/invalid/`.
  - Valid jobs: 130758, 130773, 130774, 130776-78, 130780-82. In total about 100 CPU-h allocated,
    about 85 pipeline CPU-h used.
- **API use:** 289 own requests on 2026-11-29 (cap 800/day, 400/hour), 0 x 429. Every answer is
  cached in `~/kelpod-runs/vlm-reader/cache` (outside the repo; DIN plan licences are unchecked).
- **Local model for the 3 private historic plans:**
  - `google/gemma-4-31B-it` (Apache-2.0, 59 GB bf16) downloaded to `~/kelpod-models` (job
    130744).
  - The A100s here have 40 GB, and the V100s lack torch kernels, so the setup is 2x RTX A6000
    with tensor parallel and vLLM nightly cu129 (the driver supports CUDA 12.4).
  - Failed setup attempts: 130745-48, 130770-72, 130775, 130749 (CUDA 13 wheel); together under
    0.05 GPU-h.
  - The bf16 job 130779 (2 GPUs, ~5 h queue) was cancelled. 130790 ran instead on **one** A6000
    with weights quantised to fp8 on load (Marlin W8A16; differs slightly from the API's bf16).
    Expected 0.3-0.5 GPU-h; measured 0.2 GPU-h (5 min load + 6 x ~50 s). Failed attempts 130788
    (KV cache at 16k context) and 130789 (FlashInfer sampler JIT needs nvcc) used about 0.15 GPU-h.
  - Readings (prompt v1, all 6 parse):
    - Tafel 71: 9 drawings found on the sheet, 10-11 room names.
    - Villa: 12 rooms and 3 exterior spaces (Garten ...).
    - Gundel: 5 rooms and 2 Altane (exterior).
    - No overall size or scale value on any of them (the scale bars carry no numbers).
  - **Pipeline, real, agent labels (room IoU at label scale; fit corrections ignored, so
    approximate), main -> VLM (this worktree, flag off -> on, seed 1):**

    | plan | rooms (label) | named rooms | room IoU | scale error | note |
    |---|---|---|---|---|---|
    | villa-garten-vorhof | 5 -> 8 (19) | 3 -> 7 | 0.20 -> 0.26 | -37 % both | the VLM stamps drive the closure search (5 -> 7 named rooms closed) |
    | Tafel 71 | 0 -> 0 (13) | 0 -> 0 | 0.00 -> 0.00 | -91 % both | **crop failure**: the VLM's main-plan bbox kept 0 of 9 wall pieces |
    | villa-gundel | 0 -> 0 (7) | 0 -> 0 | 0.00 -> 0.00 | -68 % both | no closed rooms to work with |

    On the villa the VLM content matters: OCR read only 3 stamps there. The bbox crop is unsafe
    with rough VLM positions and should be guarded (e.g. only when the crop keeps most CV walls).
- **Decision:** not promoted, and not a candidate in this form. One real plan (villa) gains from the
  VLM stamps. The API adds ~50 s per plan and the
  measured gain does not depend on the VLM. Follow-up idea, not built: `exp/stamp-closure-search`,
  the same search triggered by OCR stamps without the VLM, through the protocol. For real plans,
  wall detection is the bottleneck. The VLM reading is ready to use as a constraint once walls
  close; ideas left untested: VLM chains as fit constraints, VLM overlay critique.

## learned-v2 results (2026-11-29, branch exp/learned-v2 @ b78b5e6)

- **Dev proxies (synthetic; baseline-v1 s1/s2 -> learned-v2 s1/s2), job 129107:** hard proxy end to
  end correct-closed 0.89/0.87 -> 0.97/0.95, edit cost 1.41/1.54 -> 0.80/0.94, room IoU
  0.951/0.948 -> 0.974/0.967; mask mean IoU (wall/window/door) 0.941-0.943 -> 0.952-0.954 on both
  proxies; room-count match 0.955-0.985 -> 0.99-1.0.
- **Val smoke (job 129106): no numbers.** The splits were passed comma-joined (`--splits
  a,b,c`); the script expects space-separated names and skipped them as unknown. ~16 CPU-h wasted.
- **Locked gate:** Slurm 130694 cancelled after 45 min: 8 workers ran at 8.9 s/run, i.e. ~9.9 h for
  4000 runs, too close to its 10 h limit (no TEST_LOG line written, budget not used). Resubmitted
  as 130703 with a full node (32 CPUs = 16 workers / 96 GB, <= 14 h; expected ~5 h).
  Original plan: 16 CPUs / 48 GB, <= 10 h; expected ~4.5-6 h
- **Locked run 1 of 2 (Slurm 130703, 4 h on 16 workers): FAIL.** Worse seed s2: primary (test-ood
  pooled + fresh) correct-closed -2.9 pp [-4.6, -1.1]; fresh 0.55 -> 0.45 (s2) / 0.58 -> 0.53 (s1);
  test-synth (held-out style) 0.537 -> 0.480 (s1) / 0.60 -> 0.577 (s2... per pair, see log);
  edit cost -3 % on test-ood; room IoU +0.01. Rule 3 also flags area/envelope errors on test-synth
  for s2. **Not promoted.** Lesson: both dev proxies (+6-8 pp) pointed the wrong way: wider
  train-only styles do not transfer to the held-out style; the proxies must be replaced by
  something that predicts the test style (or the held-out style question settled, see README).
- **Protocol flaw found:** test-ood-swiss runtime p95 is ~193 s for the *baseline itself* (whole
  storeys of 20-30 rooms), so the absolute "p95 < 180 s" check fails every candidate on that split.
  Fix on eval/p95-baseline: the absolute limit applies where the baseline meets it; the relative
  +25 % rule still applies everywhere.: test-synth 300 +
  test-ood 500 + fresh 200, 2 paired seeds each side). Justification: the dev proxies show a clear
  gain for both seeds; same architecture and inference path, so runtime should be unchanged.

## ocr-fast (2026-11-25, branch exp/ocr-fast, negative result, closed)

- **Hypothesis:** OCR (~85 % of per-plan runtime on 1 core) can be made >= 40 % faster without
  accuracy loss, buying headroom under the +25 % runtime rule.
- **Profile (1 core, val-synth s200003):** 11.9 s OCR = detector 8.2 s (8 calls, ~0.65-0.9 s/MP),
  recognition 2.3 s, dimension parsing 0.8 s, line removal 0.2 s.
- **Tried (val-synth dev, 12-30 plans):** detect on a downscaled page (896-1800 px): 30-60 % faster
  but dimension recall -3 to -12 pp (superscript mm digits lost); one whole-page detector call: no
  gain; skipping boxes before recognition: no gain; 90-degree pass only on leftover ink: recall
  0.50. No change kept; 0 GPU-h.
- **Untried ideas:** per-plan detector scale from measured text height; downscaled detection plus
  full-resolution re-detection around superscripts; a text-line detector trained on our plan style.

## historic-v2 (2026-11-25, branch exp/historic-v2 @ b8d363c, not gated)

- **Change (on baseline-v1):** historic-plans (scale bars, interior dimensions, sheet splitting,
  historic room names, exterior spaces) + din-web-v2 fixes + door-gap bridging in solid walls
  (`geometry/doorgap.py`: collinear same-thickness ends or a perpendicular wall behind; 0.55-1.3 m
  gaps become doors, up to 2.6 m bridged as wall; kept only if the closed-room count rises).
  Chain OCR decoding switched back to greedy by default (it shifted exterior lengths ~0.05 %).
- **Real, 3 plans (agent-made labels; room IoU at label scale), main -> branch:** Tafel 71 plan 2
  0.00 -> 0.72, plan 3 0.00 -> 0.55, villa 0.17 -> 0.41, Gundel 0.00 -> 0.25. Scale error Tafel
  91 % -> 1.9 %, Gundel 68 % -> 5 %, villa 37 % -> 50 % (scale bar without numbers; learned walls
  read ~2x too thick).
- **Val-synth smoke (200, synthetic):** seed 1 unchanged (correct-closed 0.945, no rule-3 flag);
  seed 2 flags that also appear for baseline-v1 itself as candidate (control job 128920), i.e.
  caused by comparing candidate seed 2 with the baseline's seed 1 (eval flaw, see below).
- **Promotion problem:** the gains are on real plans; the protocol has no real-plan split yet, and
  the synthetic splits are neutral by design, so rule 2 cannot pass. Asked the founders (README).
- **Eval flaw found:** locked_eval runs the baseline with its first declared seed only; with a
  2-seed baseline, candidate seed k must be paired with baseline seed k. Fix on an eval/* branch.

## learned-fast -> PROMOTED as baseline-v1 (2026-11-25)

- **Change:** learned-v1 U-Net (2 seeds) as the default segmenter; whole-page ONNX inference at
  0.65x scale instead of 1024 px tiles (network ~35 s -> ~3 s per page on 1 core). 0 GPU-h (no
  retraining). CPU jobs: Slurm 128900 (val smoke, 9 CPUs, ~1 h), 128901 (gate, 9 CPUs, ~2.5 h).
- **Val-synth (200, synthetic):** correct-closed 0.720 -> 0.945 (s1) / 0.920 (s2); edit cost
  -81 % / -79 %; runtime +21 % / +20 %.
- **Locked run 1 (test-synth 300 held-out style + fresh 200, synthetic), worse seed s2:**
  correct-closed fresh 0.305 -> 0.600 (+29.5 pp [+21.5, +37.5]), test-synth 0.267 -> 0.537;
  room IoU +0.135; door recall +0.13; edit cost -62 to -72 %; runtime median +18 to +28 %
  (s1 fresh +27.7 % [+21.3, +35.3]: point estimate above +25 %, not flagged because the CI is not
  entirely above). Rules 1-6 pass. **Promoted: main = baseline-v1.**
- **Caveat:** the checkpoints live outside git (~/kelpod-models); the sandbox falls back to the
  classical segmenter until the weights are published (needs the founders' OK; training data
  includes CubiCasa5k, CC BY-NC).

## din-web-v2 (2026-11-25, branch exp/din-web-v2, locked run 1 of 2: FAIL on door recall only)

- **Change vs din-web-plans:** footprint guard fixed (in the partial-footprint case only wall and
  window networks that border the footprint and total >= 3 m are kept; loose stubs such as
  dimension extension lines dropped). Root cause found on one val plan (s200009, open outline).
- **Val-synth (200, synthetic), main -> branch:** correct-closed 0.720 -> 0.725, room IoU 0.9401 ->
  0.9443, edit cost -3.7 %, ext wall length error +4.9 % (not flagged), door recall 0.961 -> 0.959.
- **Locked run (test-synth 300 + fresh 200, synthetic):** correct-closed +2.0 pp [-0.3, +4.3]
  (test-synth), +3.0 pp [+1.0, +5.5] (fresh, primary): rules 2 and 4 pass. Rule 3 fails: door
  recall Δ CI [-3.3, -1.1] pp (test-synth) and [-4.5, -1.3] pp (fresh). **Not promoted.**
- **Fix (4be979b):** opening-to-wall attach tolerance 0.3 m (GeometryParams.opening_wall_tol_m);
  the chain-decoded dimension fit can move a thin wall >0.2 m from its detected door gap. Val-synth
  door recall -0.1 pp [-0.3, 0]. Disclosure (agent): while looking for its run folder it listed the
  per-plan ids of the locked run directory once; not used for any decision.
- **Locked run 2 of 2 (2026-11-25):** rule 3 now passes (door recall test-synth -2.0 pp
  [-3.2, -0.9], fresh -1.9 pp [-3.9, 0.0]; runtime +5-7 %). Rule 2 FAILS: fresh correct-closed
  +1.5 pp [-1.0, +4.0] (test-synth +2.3 pp [0.0, +5.0]); room IoU +0.009 [-0.004, +0.021].
  **Not promoted; branch budget used, branch closed.** The gain is real but small; the run-to-run
  difference on fresh (+3.0 vs +1.5 pp) shows its noise. Parts (upscaling, footprint guard,
  attach tolerance, chain OCR) can return inside a branch with a new idea.
- **CPU job for exp/learned-fast:** Slurm 128900, 9 CPUs / 24 GB, <= 4 h, val-synth smoke for both
  seeds vs main (needs its own node so runtime is not distorted by the din-web locked run).

## historic-plans (2026-11-24, branch exp/historic-plans @ d4ef811, includes din-web-plans; not gated)

- **Change:** scale-bar detection (`geometry/scalebar.py`), interior dimension arrows
  (`ocr/interior.py`), sheet splitting (`clean/sheets.py`, `pipeline.convert_all`), historic room
  names, exterior spaces (Garten, Vorhof, Altan, ...) flagged and left out of the IFC.
- **Labels:** the 3 user plans, labelled by the agent from overlays (+-5 px, not an expert),
  outside git. The scale-bar tick value (1 m) was assumed with these plans in view.
- **Real, 3 plans (room IoU / wall F1), main+din-web -> branch, classical:** villa 0.02/0.16 ->
  0.07/0.32; Gundel 0.31/0.59 -> 0.30/0.55; Tafel 71 plan 2 0.23/0.27 -> 0.18/0.41, plan 3
  0.14/0.23 -> 0.29/0.71. Scale error 59 % -> 1-2 % on villa and Tafel.
- **Same branch with the learned v1 segmenter (seed 1, ONNX), measured by the lead:** wall F1
  villa 0.70, Gundel 0.46, Tafel 0.97 / 0.84; room IoU 0.19 / 0.12 / 0.46 / 0.50. The learned model
  finds the walls; rooms stay open (dangling ends at door gaps in solid walls).
- **Synthetic guard:** benchmark seeds 300-319 at degrade 0.5 unchanged; val-synth smoke (40) flags
  ext_wall_length_error (inherited from din-web, being fixed on exp/din-web-v2).
- **Next:** rebase on exp/din-web-v2 once fixed; learned segmenter + door-gap closing in solid
  walls; then gate.

## learned-v1 (2026-11-24, branch exp/learned-v1, not yet run through the gate)

- **Change:** U-Net ResNet-34 retrained with train-only style and degradation randomisation (held-out
  options guarded by a test), synth_v1 / swiss_v1 / resplan_v1 renders, CubiCasa5k; learned is the
  default backend on the branch (no silent fallback); ONNX export.
- **GPU:** kseg-v1-s1 1.86 GPU-h, kseg-v1-s2 1.65 GPU-h (ampere; expected ~4 GPU-h total).
- **Val-synth (200, synthetic):** both seeds correct-closed 0.985 (classical 0.720), edit cost
  0.435, room IoU 0.982, wall F1 0.999. Runtime about 81-84 s per plan under load in the eval job,
  against about 49 s for classical on the same node.
- **Blocker:** protocol rule 3 tolerates at most +25 % runtime, so the current model cannot be
  promoted however accurate it is. Next: `exp/learned-fast` (faster CPU inference: int8 ONNX,
  lower inference resolution, lighter encoder) before the locked run. The runtime rule itself is a
  decision for the founders (asked in README), not changed by the agent.

## din-web-plans (2026-11-24, branch exp/din-web-plans @ 2430913, includes ocr-chainsum; FAIL)

- **Change:** effective-resolution estimate from glyph height + Lanczos/unsharp upscaling of
  low-res inputs, footprint-filter guard, thin double-line wall detector (`segment/pairs.py`,
  used only when classical does not close), plus the ocr-chainsum OCR changes.
- **Real web plans (dev, no labels):** efh 0 -> 5 rooms (not the real rooms), 1 component, scale
  from dimensions; Positionsplan 0 -> 5 rooms (one merged), 1 component. Neither plan correct.
- **Locked run 1 of 2 (2026-11-24 18:09, test-synth 300 + fresh 200, synthetic):** primary (fresh)
  correct-closed +0.005 [-0.010, +0.020]; room IoU +0.047 [+0.025, +0.071] (rule 2 passes via the
  IoU alternative, rule 4 passes); rule 3 FAILS: door precision -3 to -6 pp, edit cost +11 to +24 %,
  exterior wall length error +16 to +69 % on both splits. **Not promoted.**
- **Next:** a new branch with the regression found and fixed on dev/val data only (which component
  costs doors and envelope length), keeping the room IoU gain.

## ocr-chainsum (2026-11-24, branch exp/ocr-chainsum @ 9fe1219, not promoted)

- **Hypothesis:** joint decoding of Maßketten (n-best readings from RapidOCR's CTC output, chain
  sums, pixel spans, shared ticks; CP-SAT) raises dimension recall/precision and, through the
  dimension fit, closure and area accuracy.
- **Data:** synthetic dev seeds 200000-200049 (tuning), 200050-200099 (held-out dev), frozen
  val-synth (200). No test or sealed data looked at. CPU only, 0 GPU-h.
- **Results (val-synth, synthetic, main -> branch):** dimension precision 0.803 -> 0.878, recall
  0.708 -> 0.793, linked to the right span 0.530 -> 0.775; correct-closed 0.720 -> 0.725, room IoU
  0.9401 -> 0.9443, edit cost 4.14 -> 4.00. Runtime +20-26 % per plan (OR-Tools import + solve).
  Real web plan (550 px): area stamps fixed (`2091mF` -> 20,91 m²), chain decoding falls back
  (too few consistent labels at that resolution).
- **Decision:** not run through the locked evaluation. The end-to-end gain on val is far below the
  promotion bar (+3 pp correct-closed, or edit cost -10 %, or room IoU +0.02), so a locked run
  would only spend budget. Kept as the OCR base for `exp/din-web-plans` (cm chains with raised mm
  digits, low-resolution web plans), which will be promoted together if it clears the bar.

## finetune-unet-v0 (2026-11-23, branch claude/kelpod-mvp-fa1abc, training/)

- **Hypothesis:** a 5-class U-Net (background, wall, window, door, room interior; ImageNet
  ResNet-34 encoder, segmentation_models_pytorch) fine-tuned on synth + Swiss Dwellings / ResPlan
  re-rendered in DIN style + CubiCasa5k, followed by the deterministic vectoriser in
  `kelpod.segment.learned`, beats the classical segmenter at heavy degradation (classical at
  degrade 1.0: wall recall 0.94, door recall 0.81, room recall 0.72, synthetic) and the zero-shot
  CubiCasa5k model.
- **Data:** synth default style seeds 1,000,000-1,003,999 (4000 pages); Swiss Dwellings train
  sites (held out by site ID, crc32(site) % 10 in {0, 1} = test/val), up to 3000 floors; ResPlan
  train split, up to 3000; CubiCasa5k official train split (4200). Manifests in
  `training/manifests/`.
- **GPU jobs:**
  - `kseg-r34` (ampere, 1 GPU, 30k iterations x batch 16 at 512 px): expected 2-4 GPU hours.
    Justification: the one fine-tuning run the brief asks for; a ResNet-34 U-Net is small enough
    to also run on the CPU in the pipeline.
  - Evaluation runs on CPUs (pascal partition for free cores; GPU not used, runtime measured on
    CPU): 0 GPU hours of compute, ~1-3 h allocation each.
- **GPU hours used:** training job 128281, 1.01 GPU h (RTX A6000); evaluation jobs 128282,
  128297, 128312, 128313 CPU-only (GPU hidden), roughly 3-4 h of GPU allocation, no GPU compute.
- **Results** (dev/synthetic numbers, not a locked evaluation; details in `training/README.md`):
  - Synth test seeds 100000-100049, after geometry, closed share classical / zero-shot CubiCasa5k
    / fine-tuned: degrade 0.5: 0.88 / 0.36 / 1.00; degrade 1.0: 0.70 / 0.16 / 1.00. Room IoU at
    degrade 1.0: 0.937 / 0.892 / 0.980; door recall 0.950 / 0.993 / 1.000.
  - val-synth (frozen, 200, eval-branch panel), classical vs fine-tuned: correct-closed 0.720 vs
    0.980, edit cost 4.14 vs 0.45, wall F1 0.988 vs 0.999, room IoU 0.940 vs 0.982.
  - Held-out dataset pages (mask level), room IoU classical / zero-shot / fine-tuned: Swiss (by
    site) 0.31 / 0.68 / 0.97; ResPlan test 0.60 / 0.54 / 0.98; CubiCasa5k test (100, real Finnish
    raster plans, in-domain for the zero-shot model) 0.20 / 0.84 / 0.86.
  - CPU runtime of the segmentation step: fine-tuned 3.4-5.4 s per page (single process,
    8 threads) vs classical 0.3-0.5 s.
  - Found and fixed on the way: a vectoriser sliver bug (door next to a perpendicular wall face);
    with oracle class maps, 12/12 dev plans now close after geometry.
- **Caveats:** no real German plans; Swiss/ResPlan are re-rendered in our default style; the
  test-synth held-out style (other fonts, hatching, line weights, damage) was never seen in
  training, so a drop there is likely; one training seed only (rule 5 needs two before promotion).
- **Decision:** the learned backend is available as `backend="learned"` (checkpoint via
  `KELPOD_SEG_CHECKPOINT`). The default stays `classical`. Making `learned` the default is a
  separate experiment (`exp/<name>` branch, second training seed), promoted only via
  `docs/EVAL_PROTOCOL.md`.

## learned-v1 (2026-11-24, branch exp/learned-v1)

- **Hypothesis:** the learned backend (U-Net r34; val-synth correct-closed 0.980 vs classical
  0.720, dev numbers) generalises much better to unseen drawing styles (test-synth's held-out
  style) and to real scans if it is trained with strong style and degradation randomisation; with
  that it can replace classical as the default segmentation backend.
- **Change:** training-only renderer/degrader `training/kelpod_train/{style_v1,render_v1,degrade_v1}.py`:
  hatching variants (45° at 1.3-3.0 mm, 30°, 60°, 0°, double 45°, dashed 45°, stipple, none),
  wall outline on/off, per-element line weights (scale 0.85-1.35), door symbols (arc, leaf only,
  double, sliding, rectangle leaf, dashed arc, gap), window symbols (1-4 lines, frame, sill),
  13 train fonts, clutter (furniture, stairs, axis grid, notes, stamps, title block, north
  arrow), own damage profiles (pencil, ink bleed, bleed-through, paper texture, letterpress),
  selected Augraphy effects (MIT), scan geometry (wobble, page curl, perspective), scan dpi
  150-600, JPEG Q 20-95. **Held out and never sampled:** every option flagged held-out in
  `kelpod.evaluation.synth.styles` (fonts URW Gothic, Nimbus Sans Narrow, Nimbus Mono, Hershey
  duplex/complex; hatching 135° dense 1.0 mm, cross, solid; line weights 0.7 and 1.6; damage
  diazo, photocopy, faded), plus their families/look-alikes (see `style_v1` docstring);
  enforced by `check_not_heldout` at sampling time and by `tests/training/test_style_v1.py`.
  Pipeline: `learned` becomes the default backend (checkpoint from `kelpod-run.toml`, ONNX via
  onnxruntime, no torch in the main env), failing clearly if no checkpoint is available.
- **Data:** existing r34 sources (synth default style 4000, Swiss 1859, ResPlan 2000,
  CubiCasa5k 4200) plus style-randomised re-renders: synth geometry seeds 1,100,000-1,105,999
  (6000), Swiss Dwellings train sites (up to 3000 floors, same site hold-out), ResPlan train
  (3000). Dev-val: synth_v1 seeds 910,000-910,059, Swiss val sites re-rendered (47). Data is
  CPU-built (this node + pascal CPU jobs, no GPU requested).
- **GPU jobs (planned):**
  - `kseg-v1-s1`, `kseg-v1-s2` (ampere, 1 GPU each, ResNet-34 U-Net, 40k iterations x batch 16
    at 512 px, seeds 1 and 2): expected ~2 GPU-h each (r34: 24k iterations = 1.01 GPU-h, plus
    5 val sets every 2000 iterations), time limit 6 h, checkpoint + resume every 2000
    iterations. Justification: rule 5 requires two training seeds; one model of the size that
    already runs on the CPU in the pipeline. Total expected ~4 GPU-h.
- **Selection:** val only (dev-val sets above, frozen val-synth via `kelpod_train.val_synth`).
  test-synth / test-ood / sealed data are not looked at.

## learned-fast (2026-11-25, branch exp/learned-fast = exp/learned-v1 + main)

- **Hypothesis:** the learned-v1 pipeline fails the +25 % runtime rule (EVAL_PROTOCOL §3) only
  because of how the network is run; whole-page inference and a lower inference resolution bring it
  under the rule without retraining and without losing correct-closed.
- **Change (`src/kelpod/segment/learned.py`):** `LearnedSegmenter` runs the whole page in one pass
  (`tile=2048`, was 1024 px tiles with 128 px overlap = about 2.3x the page area at 1300x1400 px)
  and shrinks the page by `infer_scale=0.65` (INTER_AREA) before the network, bilinear logits back
  to page size. Same weights (v1-s1, v1-s2 ONNX), no retraining: **0 GPU-h**, no Slurm job.
  Final `kelpod-run.toml` lists both seeds (sha256, all `training/manifests/*.json`);
  `locked_eval.py --verify-manifests`: 7 manifests, 0 overlaps.
- **Network only, 1 core (4 pages, fp32 ONNX, IoU vs fp32 full scale, wall/window/door/room):**
  whole page 1.0: 6.8 s; 0.75: 4.5 s (0.991/0.970/0.961/0.997); 0.65: 3.1 s (0.980/0.951/0.938/
  0.996); 0.5: 1.9 s (0.927/0.918/0.874/0.988). 1024 px tiles at 1.0: 35 s on the same loaded node.
  Dynamic int8 quantisation (`quantize_dynamic`): no result after more than 10 minutes on 1 page
  set, killed (ORT's int8 convolutions are far slower on this CPU); static int8 not tried.
- **Per-step runtime, 1 core, 5 val-synth plans, mean s/plan (node load was 14-20, so absolute
  numbers vary 2x between sessions; compare only within one session):** classical total 13.1
  (clean 0.4, segment 0.5, OCR 11.5, export 0.7); learned before (tiles 1024, 1.0, earlier loaded
  session) segment 28.0 of 58.4 total vs classical 23.9; learned whole page 1.0: segment 7.4, total
  20.7 (1.58x classical). OCR was **not** slower in the learned pipeline: 12.2 s vs 11.5 s in the
  same session; the earlier 27.9 vs 21.2 s came from the node load (jobs run concurrently).
- **Dev val-synth, first 40 plans, eval-branch panel via `kelpod_train.val_synth` (8 workers x 1
  thread, synthetic):** correct-closed 1.000 for v1-s1 and v1-s2 at both 0.75 and 0.65.
- **Smoke run (`locked_eval.py --splits val-synth --smoke --limit 40`, 8 workers x 1 core, run
  `20261124-233408_exp-learned-fast`, synthetic):** correct-closed baseline 0.900, cand0 (seed 1)
  0.950, cand1 (seed 2) 0.950 (one failed plan s200001, 4 of 5 rooms; the dev panel scored it
  correct, a difference between the two panels not yet explained); median runtime baseline 42.7 s,
  cand0 50.1 s (+17.3 %), cand1 51.1 s (+19.6 %, CI +9.9 to +36.4 %); p95 59.3 s vs 66.7 / 67.2 s.
  Smoke has no promotion decision. The +25 % rule is met on the point estimate with ~6 pp margin
  only; the 200-plan val number for both seeds at scale 0.65 was **not** run (40 plans only).
- **Decision:** keep scale 0.65. Next: val-synth 200 plans for both seeds at 0.65 before the lead's
  locked run. A lighter encoder (ResNet-18) was not trained; it is the fallback if the real
  locked-run runtime exceeds +25 %.

## ood-geometry (exp/ood-geometry): close dangling wall ends

Why: on val-swiss / val-resplan wall F1 is 0.88 / 0.96 but closed 0.00 / 0.11 and room recall 0.51 / 0.68.
Diagnosis on 20 val-resplan plans (dangling wall ends of the baseline, 56 ends in 18 not-closed plans):
24 walls end free in open space 1-3 m from the next wall (partition stops where a door/opening was cut or
the plan is open-plan), 22 stop 8-30 cm short of the wall they should meet (T not closed), 9 short
free stubs (0.8-0.9 m). Open rooms are the main cause of low room recall: a room only exists when its
wall ring is closed. The GT itself is not always closed (resplan_1005: a 4 m partition with a free end;
Swiss floors: 40-100 free ends per floor), so `closed` on val-swiss stays near 0 by construction.
Fix (`geometry/graph.py: close_free_ends`, params `close_node_m` 0.40, `close_ray_m` 3.0): every dangling
end joins the nearest wall or wall end within 0.40 m, else is extended along its own direction to the
first wall within 3.0 m. Applied after spur/loose-piece clean-up, before rooms. Tests:
`tests/geometry/test_close_ends.py`.
Cost: it adds wall length that the GT does not have where a partition really ends freely: wall precision
-2.4 / -1.6 points and room precision -4.4 / -4.3 points on val-swiss / val-resplan (rule 3 would flag this).
Measured (val smoke, 2 seeds, main -> branch, seed 0): see the report of job 130726 (CPU, 32 cores, 2.2 h,
2000 runs). val-swiss room IoU 0.474 -> 0.651, recall 0.51 -> 0.70, closed 0 -> 0.06; val-resplan IoU 0.618
-> 0.758, recall 0.68 -> 0.83, closed 0.11 -> 0.45; val-synth correct_closed 0.945 -> 0.990;
correct_closed on swiss/resplan/cubicasa stays 0.00. Runtime unchanged (median +-2 %).
Not done (ideas): drop free stubs shorter than 1 m; ray limit by room size; non-axis walls; why swiss
`correct_closed` needs every room IoU >= 0.85.

### ood-geometry v2: gated closures (replaces the ungated version above)

The ungated version failed rule 3 (room precision -4, wall precision -2 points). Two causes found on 24 dev
plans: (1) joins to the nearest point of a *parallel* neighbouring wall bent walls sideways (wall F1 0.971 ->
0.959 with snaps alone); now a join must lie within ~17 degrees of the wall's own direction (lateral offset
<= max(5 cm, 0.3 x distance)). (2) long extensions that do not close a ring: a closure longer than 0.40 m is
kept only if leaving it out lowers the enclosed room area by more than 0.5 m2 (leave-one-out, longest
first; splitting a closed room does not count). Gaps up to 0.40 m are always joined. Design after the
evidence gate of exp/historic-v2 `doorgap.py` (read, not merged).
Measured: job 130732 (CPU, 32 cores, 2.2 h, 2000 runs), val smoke, seed 0, main -> branch: val-synth
correct_closed 0.945 -> 0.980; val-swiss room IoU 0.474 -> 0.553, recall 0.51 -> 0.60, room precision
0.853 -> 0.851; val-resplan IoU 0.618 -> 0.705, recall 0.68 -> 0.78, closed 0.11 -> 0.16, precision
0.969 -> 0.956; no rule-3 flag on any split, both seeds. Gains are smaller than the ungated version (IoU
+0.09 instead of +0.14/+0.18); the ungated extra recall came mostly from splitting rooms.
