# Hand-over: MVP milestone 1 (plan to closed IFC on 3 sample plans)

Read `KELPOD_CONTEXT.md`, `CLAUDE.md` and `docs/ARCHITECTURE.md` first. Work on branch
`claude/kelpod-mvp-fa1abc`; commit and push about once an hour; `main` only by promotion (`docs/EVAL_PROTOCOL.md`).

## DECISIONS (Kevin, 2026-11-30 23:40 CET): answers to the README questions

These answer the open founders' questions; update the README "Questions for you" block accordingly.
1. **Retire the held-out synthetic test style** (solid / poché walls with cross-hatching), as
   EVAL_PROTOCOL §7 allows. On an `eval/*` branch: define a new held-out style (e.g. other fonts,
   damage profiles, paper ageing; NOT solid walls), freeze a new test-synth, record the old one as
   retired, and from then on allow solid walls and hatching in training. Gate it like the other
   eval changes (integrity gate, `--no-eval` where it applies), merge, then re-baseline main
   on the new test-synth (one locked main-vs-main run) so later comparisons are fair.
2. **Real-plan gains: both routes.**
   - (b) now: a candidate may be promoted when the locked run shows **no regression** on the
     synthetic and dataset test splits (the existing no-regression rules, not the gain rules) AND
     it improves the real dev plans (room IoU and closure on the 5 real plans, agent labels),
     with no real dev plan getting worse. Implement as an explicit, logged rule in
     EVAL_PROTOCOL.md on an `eval/*` branch; promotions under it are tagged and say so in
     TEST_LOG. Then `exp/historic-v3` may use its one remaining locked run under that rule.
   - (a) in parallel: build test-real (experiment E step 3 below): tools pre-annotate real pages,
     a person corrects them. When test-real has >= 40 human-corrected pages, it replaces rule (b).
3. **Kevin's historic plans may go to the KISSKI API** (see section D privacy line). Pilot plans:
   still no.

These eval changes are the main agent's job (it owns the evaluation). Experiment E below runs in
its own agent job.

## Experiment E runs in its own agent job (Kevin, 2026-11-30): restore, read, verify

Idea from Kevin, refined: get real, low-quality plans into the style our segmenter handles, without
letting a generative model invent geometry. Unbuilt; every step is measured before it is trusted.
Separate Slurm agent job `kelpod-exp-e` (script `~/kelpod-jobs/exp-e-agent.sbatch`), worktree
`~/kelpod-wt/exp-e`, branch `exp/restore-read-verify`. **Main agent: do not start it yourself.**
- **Step 0 (cheap probe):** off-the-shelf super-resolution / restoration for line drawings (e.g.
  Real-ESRGAN, anime/line-art variants) before segmentation on the 2 DIN web plans and the 3
  historic plans; does 0 rooms become some rooms? Also on val-synth (no regression).
- **Step 1 (dimensions-first geometry):** wall positions come from the dimension chains (OCR +
  VLM via KISSKI, experiment D reader), the image decides only which segments exist and where the
  openings are; every room's area is checked against its stamp. Several candidates per plan (raw,
  restored, thresholds); keep the one that agrees best with the original pixels, the chains and
  the stamp areas; output that agreement as a per-plan confidence and list the mismatches.
- **Step 2 (diffusion for training data, not for inference):** turn clean synthetic plans with
  exact labels into realistic scans (low resolution, double-line walls, aged paper, stamps,
  handwriting) with an open image-to-image / diffusion model; retrain the segmenter on them.
  Never use a generated image at inference. Solid walls are allowed only once decision 1 has
  merged; never imitate the new held-out style. GPU via Slurm, sized and logged.
- **Step 3 (test-real tooling):** pre-annotate real pages with the pipeline + VLM, export them in
  a form a person can correct quickly, document how. Collecting >= 40 pages needs Kevin or the
  pilot; do not invent labels and call them human.
- Rules: no generated pixels in a model that goes to a user; a restored image may only be used if
  every wall in it has ink support in the original (pixel check); dimensions and room labels are
  always read from the original. Report honestly; 5 real plans are not a benchmark.

## NOW (Kevin, 2026-11-30 CET): collaborator docs for Arsha (do this next, docs only)

**Covered by a separate docs agent job (Slurm `kelpod-docs`, job 131967, 2 CPUs, no GPU, started
2026-11-30 on Kevin's request).** Main agent: do not start these documents yourself; check the
branch `docs/collaborator-onboarding` only when Kevin asks.

Kevin asked for three documents for his collaborator Arsha. Do the work yourself, on a new branch
`docs/collaborator-onboarding` made from origin/main in its own worktree `~/kelpod-wt/onboarding`.
Keep your other jobs running. Do not open a PR and do not merge; Kevin decides. Push the branch.

1. `AGENTS.md` at the repo root: rules for any coding agent or human who contributes, in plain
   words. Cover: what the repo is and what is current (presentation/ and KELPOD_CONTEXT.md,
   src/kelpod, deploy/streamlit, docs/); what to read first (KELPOD_CONTEXT.md, CLAUDE.md,
   docs/HANDOFF.md, docs/EVAL_PROTOCOL.md); branch rules (main only by promotion, exp/<name> in its
   own worktree, eval changes on eval/*, never weaken the evaluation); cluster rules (Slurm, justify
   each job in docs/EXPERIMENTS.md, no polling); the README status block; licences and CREDITS.md;
   privacy (no pilot customer name, no keys or tokens in any file, user plans not sent to external
   APIs without consent). End with a "How Arsha contributes" checklist and an empty section
   titled "Notes from Arsha" that she fills in.
2. `docs/PROGRESS.md`: what has been done so far, in order, from the start to today. Every number
   comes from docs/EXPERIMENTS.md, the eval logs or README status; if you cannot find a source for
   a number, leave it out. Label each result **real** or **synthetic**. Include what failed
   (learned-v2, the historic-v3 false PASS, the VLM reader's measured effect) and the current state
   of main (baseline-v2). State ideas as ideas, never as results. List the open decisions Kevin
   still has to make.
3. `docs/SETUP.md`: what Kelpod is in plain language (a scanned German floor plan in, a closed IFC
   model out, the pipeline steps), what is in the repo, and how a new person sets it up: uv, Python
   3.12, install, tests, a sample conversion, where the learned weights come from (Hugging Face
   kevinantony/kelpod-seg, checked against the sha256 in kelpod-run.toml), running the Streamlit
   sandbox locally, and the known pitfalls (libGL on Linux needs packages.txt; /tmp is not shared
   between Slurm nodes; secrets go in environment variables, never in files). Verify every command
   you write down: run the setup from a fresh clone in your scratch directory, not on the cluster
   login node, and write down only commands that actually worked.

Also update the README status block in the same commit (CLAUDE.md rule), then push the branch and
write Kevin a short report: branch name, the three files, what you ran to verify them, and anything
you could not verify. Kevin will check it before anything goes to main.

## Repo map and branches (Kevin, 2026-11-30 CET): a separate agent job, no deletions

Slurm `kelpod-repomap` (job 131969, branch `docs/repo-map`) writes `docs/BRANCHES.md` and
`docs/CLEANUP_PROPOSAL.md` for Arsha. It deletes nothing. Main agent: do not delete branches,
files or tags, and do not start a cleanup yourself; Kevin decides from the proposal.

Branch context for everyone (check each with git before you rely on it):
- `main`: the baseline, now `baseline-v2` (tags `baseline-v1`, `baseline-v2`). Only promotions and
  status commits land here.
- `claude/kelpod-mvp-fa1abc`: the deploy branch for the Streamlit sandbox (it tracks main); also
  the loop's working branch. Its `-autosave` twin is a snapshot backup, not work.
- `exp/<name>`: an experiment in its own worktree. Merged into main only if promoted; the
  unmerged ones with logged results (for example `exp/learned-v2`, `exp/historic-v3`,
  `exp/vlm-reader`) stay as records.
- `eval/<name>`: fixes to the evaluation itself, merged after an integrity gate.
- `docs/<name>`: documents only (`docs/collaborator-onboarding` for Arsha, `docs/repo-map`).
- Older experiment branches (for example `din-web`, `ocr-*`, `learned-*`, `historic-plans`) predate
  the current baseline; treat them as history.

## Experiment D runs in its own agent job (Kevin, 2026-11-29 15:00 CET)

Experiment D (VLM reader, section D below) did not start from the main loop, so it now runs as a
separate small agent job: Slurm `kelpod-vlm` (job 130740, 2 CPUs, 8 GB, no GPU; script
`~/kelpod-jobs/vlm-agent.sbatch`), worktree `~/kelpod-wt/vlm-reader`, branch `exp/vlm-reader`.
**Main agent: do not start experiment D yourself** and do not touch that branch or job. When
`.vlm-done` / `VLM_REPORT.md` appear on `exp/vlm-reader`, review the result like any experiment
and decide about promotion under the protocol.

**Speed (Kevin, 2026-11-29 15:05 CET): results faster, cluster use is fine when logged.**
- KISSKI: Kelpod has its own key now; experiment D uses the full limits (job 130742, restarted
  after a quoting bug killed 130741 at once).
- Locked runs take 4-5 h on one node while other pascal nodes idle. Next time a gate is needed,
  first split the locked evaluation into one Slurm job per split and seed (job array, all nodes
  that are free), then merge the tables; same plans, same code, same numbers, just in parallel.
  That is an eval change: do it on an `eval/*` branch, show identical numbers to a serial run on
  one small split, then merge it like the other eval fixes. Do not touch a gate that is running.
- Validation runs (2.4 h each today): same idea, one job per split.
- Submit the parallel shard jobs (locked and validation runs) with `-p pascal,volta,ampere` (CPU
  work only; Slurm picks whichever partition has room). On 2026-11-30 the historic-v3 gate queued
  on `pascal` (2 shards at a time) while volta and ampere had ~420 idle CPUs; Kevin's session moved
  the 8 queued shards there (partition only; same code and plans, so same numbers).

## Pause 2026-11-25 to 2026-11-28 (resumed 2026-11-29)

Resumed on 29 Nov: learned-v2 locked run FAIL (see EXPERIMENTS); eval fixes merged (gate budget
count, p95 limit only where the baseline meets it); exp/ood-geometry started.

### What was in flight at the pause (historical)

Kelpod is paused to free the agent and the GPUs for another project. The stop flag `.agent-stop`
is set and the cron watchdog is removed **on purpose**. Resume with `scripts/cockroach.sh start`.

**In flight at the pause (nothing else running):**
- `exp/learned-v2` (worktree ~/kelpod-wt/learned-v2, branch pushed @ 812b16d): U-Net retrained
  with wider train-only style randomisation, 2 seeds, 6.5 GPU-h; ONNX exported
  (~/kelpod-models/kelpod-seg/v2-s1, v2-s2), kelpod-run.toml updated. **No evaluation numbers yet.**
  Two CPU Slurm jobs were left queued/running (results will land in the worktree):
  - 129106 `lv2-smoke` (16 CPUs): locked_eval smoke, learned-v2 vs main (paired seeds) on
    val-synth + val-swiss + val-resplan + val-cubicasa. Log:
    `~/kelpod-wt/learned-v2/training/logs/lv2-smoke-129106.out`; tables under
    `~/kelpod-runs/locked/` (newest `*exp-learned-v2*` directory); it appends a line to that
    worktree's `eval/TEST_LOG.md` — do NOT commit that on the branch, move it to main's log.
  - 129107 `lv2-dev`: both seeds on the dev proxy (mask) and the hard proxy (mask + end to end).
    Log: `~/kelpod-wt/learned-v2/training/logs/lv2-dev-129107.out`; JSON under
    `~/kelpod-wt/learned-v2/training/runs/`. Baseline-v1 for comparison: proxy mask mean IoU
    0.942/0.943, hard proxy mask 0.941/0.943, hard end-to-end correct-closed 0.89/0.87.

**Next steps on resume:**
1. Read the two job outputs; log learned-v2 val numbers in docs/EXPERIMENTS.md.
2. If clearly better than baseline-v1 on val, run the locked gate as a Slurm job with `-c 16`
   (~4.5 h; primary split is now test-ood pooled + fresh).
3. Waiting on the founders (README "Questions"): how real-plan gains are promoted
   (`exp/historic-v2` is ready: Tafel 71 room IoU 0.00 -> 0.72 / 0.55, Gundel 0.00 -> 0.25, villa
   0.17 -> 0.41, real, agent labels); retiring the held-out poché/cross-hatch test style; publishing
   the model weights (CubiCasa5k CC BY-NC); the +25 % runtime rule; Streamlit deploy from main.
4. Leftover detached worktrees to remove: ~/kelpod-wt/base-main, learned-v2-base, snap-bcd01f1
   (and prune stale /tmp worktree entries with `git worktree prune`).

## Definition of done

The pipeline runs end to end on at least 3 synthetic sample plans, writes IFC files that IfcOpenShell
re-opens, the closure metric and runtime are reported honestly, and `uv run pytest` passes.

## Next up, right after the experiment in progress (user, 2026-11-24 13:35 CET)

The user wants these three set up and run by the agents here on pascal (not on the Mac). Finish
the experiment that is in progress (e.g. `exp/ocr-chainsum`), then do these, in parallel where
possible (Sonnet subagents, one per task):

### A. Make Kelpod work on real DIN 1356-1 plans from the web ("do the max you can")
The user tested a real, modern DIN-style plan from Google Images in the sandbox and the result was
bad. Files: `~/kelpod-data/real/din-web-2026-11-24/` (licence unchecked: keep out of the repo).
Worktree `~/kelpod-wt/din-web` on branch `exp/din-web-plans` (from main) is already created for it.
Measured with main on 2026-11-24 (default settings):
- `efh-erdgeschoss-550.jpg` (550 x 550 px, single-family house, ground floor): 23 walls, **0 rooms**,
  13 dangling ends, 4 components; the 16 dimension labels "disagree", so the scale was guessed.
- `positionsplan-fig134.png` (685 x 666 px, structural position plan): 18 walls, **0 rooms**.
Diagnosis (overlay of the classical segmenter on the first plan):
1. Walls are drawn as two thin parallel lines with an empty or lightly filled interior; the wall
   mask misses them and grabs furniture, stairs, the hatched terrace and text instead.
2. Very low resolution (a 24 cm wall is about 2 px). Upscale (Lanczos/bicubic) and sharpen (unsharp
   mask) before segmentation and OCR; consider super-resolution if justified.
3. OCR misreads centimetre chains with raised millimetre digits: "178⁵" read as "2865", "124⁵" as
   "1245". Detect the unit per plan (cm integers vs. m with comma), use chain sums (total = sum of
   parts) to correct digits, and read stamps like "20,91 m²" that came out as "2091".
4. 45-degree walls, bay shapes, lots of furniture and stair lines.
Do the most you can: wall detection from parallel line pairs (any angle), upscale + sharpen + OCR,
cm/superscript parsing with chain-sum checks, clutter suppression. Measure per plan before/after and
keep the synthetic benchmark from regressing; promote via the protocol. Report honestly in README.

### B. Keep the Streamlit sandbox in sync with main
The sandbox (https://kelpod.streamlit.app, code in `deploy/streamlit/`) currently installs kelpod
from a pinned commit (`requirements.txt`). Change it so the app imports kelpod from the repo
checkout it is deployed from (`sys.path` to `src/`, also for the worker subprocess via PYTHONPATH),
and `requirements.txt` lists only the third-party dependencies. Merge that into main (deploy-only
change, no pipeline change). After that, every push to main redeploys the sandbox automatically.
Note for the user in README: the Streamlit app must be switched to deploy from `main` once (the
user or the Mac session does that in the Streamlit UI; agents here cannot log in there).

### C. Collector for real DIN-style plan images
A draft is in `~/kelpod-drafts/collector/` (unfinished, untested; written on the Mac and stopped).
Finish it as `scripts/collect_plans.py` + `tests/collect/`: official APIs only, never HTML-scraping
Google or any CAPTCHA workaround: Openverse and Wikimedia Commons (no key, licences included) and
the Google Programmable Search JSON API (image search) only when `GOOGLE_CSE_KEY` and
`GOOGLE_CSE_CX` are set (100 free queries/day; the user would create the key). German queries
("Grundriss Erdgeschoss Bemaßung", "Bestandsplan Grundriss", "Grundriss DIN 1356", ...), polite
rate limits, robots.txt, a manifest with source, licence and URL per image, sha256 + dHash dedupe,
a cheap "is this a plan" filter. Run it as a small Slurm job (1 CPU) into `~/kelpod-data/web/`
(never into the repo), then use the plans that pass as a real dev set for task A (no ground truth:
report closure and visual checks; hand-label a few if useful).

### D. Experiment: a vision-language model reads the plan (user, 2026-11-28; queued, run after resume)

Idea from the user: use AI to *interpret* the plan instead of only training segmenters. (Driving a 3D
tool such as Blender MCP was considered and rejected: 3D extrusion and IFC export are already
deterministic and fast; the failures are in reading the 2D plan.) Unbuilt idea, to be measured.

Hypothesis: a vision-language model (VLM) is good at the *semantics* that break on real plans
(room stamps vs. dimensions, `178⁵` and `20,91 m²` in context, scale bars, several plans per sheet,
"Garten"/"Vorhof"/"Altan" are not rooms, which dimension belongs to which wall) but bad at exact
pixel positions. So use it as the reader, not the geometer:
1. VLM -> structured JSON per plan: plans on the sheet (bboxes), scale (bar or dimensions), rooms
   (name, stamped area, rough position), room adjacency, every dimension (value, unit, the walls or
   axes it spans), exterior spaces to exclude.
2. CV (classical / learned segmenter) gives precise line geometry as today.
3. The geometry step fits the CV walls to the VLM's dimensions and room list (scale, closure,
   room count and names as constraints), then IFC as today.
4. Optional: VLM checks an overlay of the result on the input and lists errors for one more pass.

Model (user's choice, 2026-11-29): **Gemma 4 31B** (`gemma-4-31b-it`) via the KISSKI / GWDG
Chat AI API (`https://chat-ai.academiccloud.de/v1`, OpenAI-compatible, image input). Why: in a
quick probe on 2026-11-29 (2 public plans, one call each, prompt asks for dimension chains and room
stamps as JSON) it was the only one of 9 models (KISSKI and L3S LLMHub) that returned complete
JSON: on the structural plan (Fig. 134) overall width and depth exact (10.50 x 14.70 m), top chain
2/5 (missed one 0.24 wall); on the DIN web plan (efh-erdgeschoss-550) all 11 room stamps with
areas, 13 s. The reasoning models (Qwen 3.5/3.6/3.8, Mistral Large 4, GLM 5.3) spent the
2500-token budget thinking and returned nothing; a rerun with a larger budget was in flight. L3S
LLMHub answered 503 / timed out that day. One probe on two plans is a smoke test, not a ranking.
- Key: `source ~/.config/kelpod/kisski.env` (sets `KISSKI_API_KEY`; file mode 600, never print,
  log or commit it). Since 2026-11-29 15:20 CET this is a key for Kelpod alone (no longer the
  DAISEC chatbot's), so experiment D may use the full KISSKI limits every day. Never use other keys.
- Limits per key: 10 requests / 10 s, 400 / hour, 800 / day. Cache every answer on disk keyed by
  (model, prompt hash, image hash) so reruns cost nothing; respect `retry-after` on 429.
- Use `temperature` 0, send the plan at its native resolution (also try a 2x upscale and tiles for
  low-res scans), keep the raw answers in the experiment folder.
- Privacy: public plans (DIN web plans, synthetic plans) and, since 2026-11-30, Kevin's uploaded
  historic plans (`~/kelpod-data/real/user-feedback-2026-11-24/`: Tafel 71, Gundel, villa) may go
  to the KISSKI API (Kevin's decision). Anything from the pilot customer still may not go to an
  external API without explicit consent.
- Still check first what exists (VLM floor-plan parsing papers/repos). Branch `exp/vlm-reader`.
Data: the 5 real plans (`~/kelpod-data/real/user-feedback-2026-11-24/` 3 historic,
`~/kelpod-data/real/din-web-2026-11-24/` 2 DIN web plans) plus val-synth for a regression check.
Measure per plan vs. main: rooms found / room IoU (agent labels where they exist), closure, scale
correct, runtime and cost per plan; report honestly (5 real plans are not a benchmark). Promote
only through the protocol.

## Queued, not urgent (user, 2026-11-24 13:15 CET): make Kelpod work on real historic plans

**Not a priority.** The user asked to keep working on what was in progress before (fine-tuning,
evaluation, continuous improvement) and to take this up afterwards, as one of the normal
improvement items. The measurements below stay valid.

The user uploaded three real German plans to the sandbox and the results were bad. When the current
work is done, improve Kelpod for this type of plan. Files (licence unchecked, keep them out of the
repo): `~/kelpod-data/real/user-feedback-2026-11-24/` (README.txt describes each).

Measured with the current pipeline (160 dpi, classical segmenter) on 2026-11-24:
- villa-garten-vorhof.jpg: 81 walls, 5 rooms, 3 components, 25 dangling ends, 25 loose pieces dropped.
- bauernhaeuser-oberbayern-1900-tafel71.jpg: 7 walls, 0 rooms, 7 openings not placed on any wall.
- villa-gundel-drempelgeschoss.jpg: 6 walls, 0 rooms, no dimension read.
- Scale fell back to "1:100 at the file's dpi" on all three: meaningless for web JPEGs.

What these plans have that our synthetic DIN-style plans do not (each is a work item):
1. Walls drawn solid black (poché) or as thin double lines with black pillars; no hatching.
2. Scale from a graphic scale bar (plans 1, 2) or from dimensions written INSIDE rooms with arrowheads
   and dotted lines (plan 3: "4,35", "3,00"); no outside Maßketten; unknown scan dpi.
3. Several plans on one sheet (plan 2: 7 floor plans, captions "ERDGESCHOSS", "I. STOCK", Fraktur
   text): detect and split plans, convert each (or let the user pick one).
4. Non-orthogonal walls: bay windows, octagonal rooms, curved stairs.
5. Clutter that is not walls: stairs, bathtubs, stoves, furniture, columns, garden/courtyard outlines.
6. Room names in capitals split across lines with hyphens ("SPEISE-/S.", "ANRICHTE-/Z."), old
   abbreviations (Schlafz., Fremdenz., Frühstz.); exterior spaces (Garten, Vorhof, Altan) are not rooms.
7. Low resolution (540-1024 px wide JPEGs).

How: research first (what handles solid-wall historic plans: CubiCasa5k-trained models, scale-bar
detection, plan-region detection). Then (a) add a "historic" style to the synthetic generator
(poché walls, scale bars, multi-plan sheets, interior dimension arrows, low res) and train/fine-tune
on it; (b) label these 3 plans by hand-assisted annotation (walls + rooms) as a tiny real-dev set
and report per-plan numbers before/after; (c) collect more openly licensed historic German plans
(Wikimedia Commons, LABW, Wien Museum) for real-dev. Use Sonnet subagents in parallel, GPUs via
Slurm as justified. Report honestly: these are 3 plans, not a benchmark. When something improves,
tell the user in README status which of the 3 plans now work.

## Status (keep this up to date; newest first)

- [x] Old LoRA-factory code deleted (it stays in git history).
- [x] Package skeleton, contracts (`src/kelpod/contracts.py`), pipeline, CLI.
- [x] Research first (rule: check what exists before building anything):
  docs/research/OPEN_SOURCE_SURVEY.md (2026-11-23). Key points: no open tool does scan to closed IFC;
  all published floor-plan weights are GPL or non-commercial; Hottgenroth has its own "Hott-KI" plan
  recognition (check in pilot interviews); keep the classical pipeline, IfcOpenShell, RapidOCR.
- [x] Modules, one subagent each (briefs in docs/AGENT_BRIEFS.md): clean, segment, ocr, geometry,
  export, evaluation. A first attempt was stopped part-way on 2026-11-23 when work moved to the
  server, so module folders may hold partial, untested WIP: review it, keep what is good.
  - [x] export: IFC4 + IFC2X3 via `ifcopenshell.api`, closed L-corners, openings, spaces, optional
    slab; re-open/validate/geometry checks; 21 tests (hand-built plans only). Open HottCAD questions
    (space boundaries, schema/view, wall height convention) go to the pilot.
  - [x] clean: pypdfium2/Pillow loaders (multi-page PDF/TIFF, DPI fallback 300), background
    flattening, profile deskew (max error 0.015° over ±10°), fold/stain suppression, Otsu plus
    faint-line rescue; ~0.7 s per A3 page at 200 dpi; 24 tests (own fixtures, not yet real scans).
  - [x] evaluation: seeded German-style synth generator (synth plans only, rectangular rooms),
    metrics (closure, Hungarian room IoU, wall F1 @10 cm, opening recall; best-of shift alignment),
    `scripts/benchmark.py`; 16 tests. First 10-plan run (modules still in flux): 10/10 ran,
    7/10 fully closed, room IoU 0.935, ~14 s/plan (OCR 80-90 %). Synthetic only.
  - [x] ocr: RapidOCR (bundled models, offline) on 0°/90° passes with line removal and 1600 px
    tiles; German number/BRH/area/room-name parsers; dimension-line and tick association with a
    page-wide px/m check. Synth seeds 0-4: dimension recall 72 % (precision 78 %), linked spans 88 %
    within 4 px of the ticks, 24/25 room names; 11-17 s per A3 page. 106 tests. Synthetic only.
  - [x] geometry: scale from dimension spans (fallback plan scale), 0/90/45° snapping, parallel
    clustering, gap bridging, extend/trim, T-splits, spur removal, least-squares fit to dimension
    chains (faces vs centrelines), shapely rooms, NetworkX checks; never raises. Simulated synth
    input: 100/100 closed at 1.5 px noise (room IoU 0.99), 75 % at 3 px; 3 % drawing error fixed to
    0.18 % area error. 41 tests. Synth window head aligned to 2.285 m (0.90 + 1.385).
  - [x] segment: classical baseline (wall mask, centreline vectorisation, thickness classes, door
    arcs / window lines in gaps, rooms as enclosed free space); `Segmenter` registry, stub learned
    backend; 12 tests. `tests/segment/synth_eval.py`, synth seeds 0-4 (degrade 0 and 0.5): wall
    recall 0.997, precision 1.00, doors/windows 1.00, rooms 1.00 recall, room IoU 0.97, ~0.3 s/page;
    seeds 5-9 at degrade 1.0: wall recall 0.94, door recall 0.81, room recall 0.72, room IoU 0.93.
    Synthetic only.
- [x] Integration: `kelpod convert` on 3 synthetic plans, `scripts/benchmark.py` report.
  When it works, also run `uv run python scripts/demo.py --seed N` (no `--ground-truth`) for the
  same 3 plans: it writes `out/demo/seed_N/viewer.html` (input plan next to the 3D IFC model; the
  viewer is done, see `src/kelpod/viz`). The user wants to see these. Known generator bug for the
  evaluation module: superscript millimetre digits (e.g. `36⁵`) render as empty boxes because the
  font lacks the glyphs; draw them as small raised digits instead. (Fixed: drawn as raised digits
  with both fonts, tested against an empty-box render.)
  Result (2026-11-23, pascal-node02 CPU): `kelpod convert` on synth seeds 0-2 writes IFC4 that
  re-opens; seeds 0 and 1 closed, seed 2 not (Küche not enclosed, 2 dangling wall ends).
  `scripts/benchmark.py --n 10 --degrade 0.5` (docs/results/benchmark_synth10_degrade05.md):
  10/10 ran, 8/10 fully closed (seeds 2 and 9 not), room IoU 0.923, room recall 0.938, wall F1
  0.997, doors 0.986, windows 0.958, 4.7 s/plan mean (OCR ~75 %). Demo viewers written to
  `out/demo/seed_{0000,0001,0002}/viewer.html` (git-ignored; regenerate with scripts/demo.py).
  Fixed: ONNX Runtime affinity-error spam under Slurm (rapidocr ignores per-module thread keys).
  Synthetic only.
- [x] Closure fixes in classical segment (2026-11-24, commit after a270ff2): held-out synth seeds
  100-129 (not tuned on), before -> after: degrade 0.5 closed 0.733 -> 0.800, room IoU 0.936 ->
  0.962; degrade 1.0 closed 0.067 -> 0.533, room IoU 0.774 -> 0.869 (docs/results/closurefix_*.md).
  Synthetic only; dev numbers, not a locked evaluation.
- [x] Fine-tune a state-of-the-art segmentation model (done 2026-11-24, e19fb69): ResNet-34 U-Net
  (smp) + deterministic vectoriser, `backend="learned"` / `kelpod convert --segment-backend learned`
  (checkpoint `~/kelpod-models/kelpod-seg/r34/model.pt` via KELPOD_SEG_CHECKPOINT; needs torch, the
  training env has it). 1.01 GPU h. Dev/val numbers, synthetic and re-rendered only: val-synth
  correct-closed classical 0.720 -> learned 0.980 (edit cost 4.14 -> 0.45); synth test seeds closed
  0.88/0.70 -> 1.00/1.00 at degrade 0.5/1.0; Swiss/ResPlan/CubiCasa5k room IoU 0.97/0.98/0.86.
  Zero-shot CubiCasa5k model clearly worse on our style. Classical stays default; switching is the
  first exp/* experiment (needs 2 training seeds, test-synth held-out style unmeasured, and
  locked_eval must be able to pass a checkpoint / torch env to the candidate). See training/README.md.
- [x] (step 0) `eval/protocol-v1` built and merged into this branch (cc4518a, no pipeline change):
  held-out generator style (default output byte-identical), frozen val-synth (200, train style,
  degrade 0-1.2) and test-synth (300, held-out style) in ~/kelpod-data/eval/ with SHA-256 manifests
  in `eval/manifests/`, fresh split per promotion, `scripts/locked_eval.py` (input-only temp dir,
  panel, paired bootstrap, promotion rule, 2-run budget, TEST_LOG), overlap/pHash checks; the gate
  now commits the TEST_LOG line. Smoke run of the current baseline on val-synth (200, synthetic):
  correct-closed 0.525, closed 0.585, room IoU 0.901, wall F1 0.974, doors P/R 0.93/0.94, 0 crashes.
  Pending: test-ood splits (need a committed renderer writing full GT graphs), real-dev / test-real
  (no files in ~/kelpod-data/real yet), OCR panel metrics (pipeline result exposes no OCR output).
  Open protocol points are listed in eval/README.md.
- [x] Minimal FastAPI endpoint (`kelpod.api`): `GET /health`, `POST /convert` (multipart upload,
  extension + magic-byte check, 415/413/422, pipeline in a worker thread), `GET /jobs/{id}` and
  `GET /jobs/{id}/model.ifc`; jobs keep-last-N + TTL, temp dir removed on shutdown. Run with
  `uv run --extra api kelpod serve` or `python -m kelpod.api`. 12 tests (1 slow). No auth yet;
  the size limit is checked while reading, so a reverse proxy should also cap request size.
- [x] Final report in `docs/MVP_REPORT.md`: what works, what doesn't, what needs real plans (2026-11-24).
- [x] baseline-v0 on main (40546a9, 2026-11-24): MVP + eval protocol v1 merged, tagged, pushed.
- [x] baseline-v1 on main (2026-11-25): learned segmenter default (exp/learned-fast), locked run
  PASS (correct-closed fresh 0.305 -> 0.600, worse seed; synthetic).
- [x] eval (2026-11-25): seed pairing; test-ood + val-* dataset splits frozen (primary = test-ood
  pooled + fresh). A full locked run now takes ~4.5 h on 8 physical cores: submit gates as Slurm
  jobs with -c 16. Closed experiments: din-web-v2 (2 runs, gain too small), ocr-fast (negative).
  Waiting for the founders: historic-v2 (real-plan gains, no real split), held-out style vs poché.
- [x] baseline-v2 on main (2026-11-29): evidence-gated closure of dangling wall ends
  (exp/ood-geometry), locked PASS (test-synth 0.537 -> 0.630, fresh 0.605 -> 0.690, worse seed).
- [ ] Continuous improvement (approved 2026-11-23; never checked, runs until a person stops the loop):
  2026-11-24 14:10: eval/learned-runner and a load-aware OCR timing test merged into main.
  Historic plans (top priority) measured: classical 9/1/2 rooms, learned (r34) 4/1/0 rooms, none
  closed, scale guessed. Now: exp/historic-plans (labels for the 3 plans, scale bar, interior
  dimensions, multi-plan sheets, poché walls), exp/learned-v1 redirected to a historic training
  style, real-scan collection. exp/ocr-chainsum paused (WIP pushed).
  Earlier, 2026-11-24 12:50: exp/learned-v1 (style-randomised U-Net, 2 seeds, learned default),
  exp/ocr-chainsum (joint Maßketten decoding), eval/learned-runner (locked_eval for learned
  checkpoints), real-scan collection (~/kelpod-data/real, not yet written). Worktrees ~/kelpod-wt/.
  see "Continuous improvement" below.

## Continuous improvement (after the MVP items)

The user wants Kelpod to keep getting more accurate, with experiments running in a loop until they
say stop. The whole pascal cluster may be used when justified (justification and GPU hours per job in
`docs/EXPERIMENTS.md`), and any online data may be used (credit it in `CREDITS.md`; note what the
paid version could not use). Research and ranked bets: `docs/research/V2_RESEARCH.md`.

**Evaluation and promotion follow `docs/EVAL_PROTOCOL.md`.** Order of work:
0. On an `eval/protocol-v1` branch: build the frozen splits and manifests (`eval/`), the held-out
   test style in the generator, `scripts/locked_eval.py` (panel metrics, paired bootstrap, the
   promotion rule, `--verify-manifests`, appends to `eval/TEST_LOG.md`, runs the pipeline on an
   input-only temp dir), and its tests. Merge it into `main` together with the finished MVP: that is
   `baseline-v0`. Start the real-scan benchmark (RealBench-DE) as soon as real plans are available.
   **Real scans:** `~/kelpod-data/real/dev/` (pages + `sources.csv` with licences; outside the repo,
   never commit them) is the real dev set; `~/kelpod-data/sealed/real-test/` is held out (EVAL_PROTOCOL
   test-real candidates: never open per item). If `~/kelpod-data/real/sources.csv` does not exist,
   collect 40-80 real floor-plan pages first (German/DACH Bestandspläne preferred; licence per file).
   A proxy-metric runner (closure, scale from dimensions, OCR stamp area vs. computed room area,
   overlays) is in `~/kelpod-jobs/run_real.py`; first results of the MVP snapshot will be in
   `~/kelpod-runs/real-dev-bcd01f1/`. Baseline synthetic numbers (200 plans each at degrade 0,
   0.5, 1.0): `~/kelpod-runs/baseline-bcd01f1/`.
1. Then each experiment on its own `exp/<name>` branch and worktree, from `main`; promote with
   `scripts/promotion_check.sh exp/<name>`, merge `--no-ff`, tag `baseline-vN`, push; the next
   experiments start from the new `main`.

1. **Fixed benchmark first.** Freeze test splits that are never trained or tuned on: hard synthetic
   (degrade 0.5 and 1.0, non-rectangular rooms once the generator has them), rendered Swiss Dwellings
   / ResPlan, CubiCasa5k test, and real German plans as soon as any exist. Report every experiment on
   the same splits with `scripts/benchmark.py`. The headline metric is the share of plans that come
   out fully closed with correct rooms (closure, room IoU, wall F1, opening recall, area error).
2. **Pick the next bet** from `docs/research/V2_RESEARCH.md` (if present) and from what the last
   experiments showed: biggest expected gain per effort first. Ideas: learned segmentation
   (fine-tuned), junction detection plus optimisation, better OCR for Maßketten, larger and more
   realistic synthetic data (DIN-style renders of vector datasets, realistic scan damage),
   multi-hypothesis search scored by the graph check, multi-storey and heights from sections.
3. **Run experiments in parallel** (one subagent per experiment, GPU work via `sbatch`).
4. **Keep or revert:** merge a change only if it beats the current best on the benchmark without
   breaking tests; otherwise revert it and record why.
5. **Log** each experiment in `docs/EXPERIMENTS.md` (newest first): date, hypothesis, change, data,
   GPU hours, results vs. current best, kept or reverted. Update the README status block. Push.
6. Repeat. Every few cycles, re-check the state of the art online.

## Compute

**Resource audit (2026-11-24, 12:40 CET).** Measured over 14 h: the agent job held 16 CPUs / 48 GB
but used ~1.1 CPUs on average and 17.5 GB at peak, so it now asks for 8 CPUs / 24 GB (it switches
itself to the new size at its next usage-limit pause). Cancelled: `kelpod-real` (held 4 CPUs / 8 GB
for 13.5 h only waiting for `sources.csv`; submit `~/kelpod-jobs/real-scans.sbatch` once real/dev
exists, it no longer waits) and the `kelpod-cockroach` watchdog job (2 CPUs idle; the cron entry
covers it). Rule in `CLAUDE.md` ("Cluster resources").

The MVP runs on CPU. If a step needs a GPU (e.g. fine-tuning or running a learned segmenter, a
heavier OCR model), use the cluster's GPUs through Slurm from the login host; never run GPU jobs on
the login node itself. Partitions seen on 2026-11-23: `pascal` (GTX 1080 Ti), `volta` (V100),
`ampere` (RTX A6000, A100). Example: `srun -p ampere --gres=gpu:1 --time=02:00:00 uv run python …`
or an `sbatch` script under `scripts/slurm/`. Keep jobs small and release GPUs when done.
