# Kelpod: what it is and how to set it up

## What Kelpod is

Kelpod takes a scanned German floor plan (a *Bestandsplan*, usually a degraded PDF) and returns a
**closed 3D building model** in IFC format. "Closed" means the walls form complete rooms with no
loose ends, so energy-calculation software such as HottCAD can import the model directly. Today an
energy expert redraws such a plan by hand, which takes 3 to 6 hours (`KELPOD_CONTEXT.md`).

**Input:** PDF, PNG, JPG or TIFF. **Output:** an IFC file (IFC4 by default, or IFC2X3) plus a short
check report (loose wall ends, open rooms, room areas that disagree with the stamps on the plan).
A qualified expert still approves every result.

### The pipeline

1. **Clean** the scan: deskew, suppress stains and fold marks, normalise the resolution.
2. **Segment**: find walls (exterior and interior), windows and doors, and room areas. The default
   is a learned U-Net (ONNX weights, see below); a classical image-processing segmenter is the
   fallback.
3. **OCR** the text: dimension chains (they set the scale), sill heights, room stamps such as
   "Wohnen, 14,5 m²" (RapidOCR).
4. **Geometry**: fit the walls to the dimensions, snap them, close loose wall ends, build rooms.
5. **Check** the result as a graph (disconnected walls, open rooms).
6. **Export** to IFC and re-open it with IfcOpenShell to prove it is valid.

## What is in the repo

| Path | Content |
|---|---|
| `src/kelpod/` | the pipeline (`clean/`, `segment/`, `ocr/`, `geometry/`, `export/`), the `kelpod` command, the HTTP API, the synthetic plan generator and the evaluation code (`evaluation/`) |
| `tests/` | the test suite |
| `deploy/streamlit/` | the public sandbox app |
| `training/` | training code for the learned segmenter (needs a GPU; not needed to use Kelpod) |
| `eval/`, `scripts/` | frozen evaluation splits (manifests, log), locked evaluation and promotion scripts, demo script |
| `docs/` | architecture, evaluation protocol, experiments, hand-over, progress, this file |
| `presentation/`, `KELPOD_CONTEXT.md` | slides and the project context |
| `kelpod-run.toml` | which segmenter and which weights the pipeline uses (with sha256) |
| `packages.txt` | system packages for hosted runs (`libgl1`, `libglib2.0-0`) |

Read `AGENTS.md` for the contribution rules before you change anything.

## Set up

Everything below was run on 2026-11-30 from a fresh `git clone` in a scratch directory on a Linux
compute node (Debian, x86_64, 2 CPUs), not on a cluster login node. Output shown is what happened.

### 1. Install uv and get Python 3.12

Kelpod needs Python 3.12 (`requires-python = ">=3.12,<3.13"`). `uv` installs it for you.
Install uv from <https://docs.astral.sh/uv/getting-started/installation/>, then check it:

```bash
uv --version
```

### 2. Clone and install

```bash
git clone https://github.com/kevnantony/kelpod.git
cd kelpod
uv sync --all-extras
```

This creates `.venv` with Python 3.12 and all dependencies, including the `api` extra and the dev
tools (took about 16 s with a warm uv cache). Check:

```bash
uv run python --version     # Python 3.12.x
uv run kelpod --help        # lists: convert, serve
```

### 3. Run the tests

```bash
uv run pytest -m "not slow"
```

Result on the fresh clone: `384 passed, 1 skipped, 11 deselected` in 2 min 37 s on 2 CPUs. The
`slow` tests (OCR models, end to end) run with plain `uv run pytest` (see "Full test run" below).

### 4. Get the learned weights

The learned segmenter's weights are **not in git** (98 MB). They are published on Hugging Face
(<https://huggingface.co/kevinantony/kelpod-seg>, licence CC BY-NC-SA 4.0 because the training
data includes CubiCasa5k; see `CREDITS.md`). `kelpod-run.toml` says where the pipeline looks for
them and the sha256 each file must have. Download the first seed to that path and check the hash:

```bash
mkdir -p ~/kelpod-models/kelpod-seg/v1-s1
curl -fL -o ~/kelpod-models/kelpod-seg/v1-s1/model.onnx \
  https://huggingface.co/kevinantony/kelpod-seg/resolve/main/v1-s1/model.onnx
sha256sum ~/kelpod-models/kelpod-seg/v1-s1/model.onnx
grep sha256 kelpod-run.toml
```

The first `sha256` in `kelpod-run.toml` (seed 1) must equal the hash `sha256sum` printed. On the
fresh clone it did (`6d1b6d39…79bc`, 97 725 447 bytes, 3 s download). The pipeline checks this hash
itself on every run and stops with an error if it does not match. Seed 2 (`v1-s2`) is only needed
for evaluation runs (they compare both seeds), not for converting a plan.

To use weights from another place without editing the config:
`export KELPOD_SEG_CHECKPOINT=/path/to/model.onnx` (no hash check then).

Without weights, `kelpod convert` stops with `checkpoint ... not found; copy it there or set
KELPOD_SEG_CHECKPOINT`. This is on purpose: there is no silent fallback to the classical
segmenter. Ask for it explicitly with `--segment-backend classical`.

### 5. Convert a sample plan

Make a synthetic German-style plan with Kelpod's own generator, then convert it:

```bash
uv run python -c "
from kelpod.evaluation import synth
synth.save(synth.generate(4, degrade=0.5), 'out/sample')
"
uv run kelpod convert out/sample/plan.pdf -o out/sample/model.ifc
```

Result: `wrote out/sample/model.ifc (IFC4), re-opened: True`, then
`walls 25, rooms 8, components 1, dangling nodes 0, node closure 100.0%, room closure 100.0%`,
two "issue" lines (a dimension-fit note and a stamp-area mismatch for the room "WC"), and the time
per step: 28 s in total on 2 CPUs, most of it OCR (20 s) and the learned segmenter (7 s). With
`--segment-backend classical` the same plan took 23 s. This plan is **synthetic**: it shows that the
install works, not how Kelpod does on real scans.

To see plan and 3D model side by side, run the demo and open the `viewer.html` it prints:

```bash
uv run python scripts/demo.py --seed 4
```

It took 79 s here and wrote `out/demo/seed_0004/viewer.html`. To convert your own scan, give
`--pdf your-plan.pdf` instead of `--seed 4`. Useful `convert` options: `--schema IFC2X3`,
`--scale 100` (plan scale denominator), `--dpi`, `--page` (multi-page PDFs), `--report report.json`.

Plans you convert may be private. Do not upload a customer's plan anywhere (see `AGENTS.md`).

### 6. Run the Streamlit sandbox locally

```bash
uv run --with streamlit streamlit run deploy/streamlit/streamlit_app.py
```

Streamlit prints a local URL (default port 8501). On the fresh clone the server started and
`/_stcore/health` returned 200. I did not click through an upload in a browser. The sandbox
downloads the published weights by itself on first use into `~/.cache/kelpod` and verifies the
same sha256; I checked that path separately with an empty home directory: it fetched the file and
selected the learned backend. If the download or the hash fails, the app falls back to the
classical segmenter. For a hosted copy see `deploy/streamlit/README.md`.

### Full test run

```bash
uv run pytest
```

Runs everything, including the slow OCR and end-to-end tests. Result on the fresh clone:
`395 passed, 1 skipped` in 5 min 35 s on 2 CPUs (other work was running on the same CPUs).

## Known pitfalls

- **libGL on Linux.** Kelpod uses `opencv-python-headless`, and on the fresh clone `import cv2`
  worked without any system package. `packages.txt` lists `libgl1` and `libglib2.0-0`; hosted
  runners (Streamlit Community Cloud) install them from there, and it must stay at the repo root.
  If you hit an OpenCV `libGL.so.1` or `libgthread` error on a bare Debian or Ubuntu machine,
  install those two packages with `apt` (I could not test this: no root, and no error occurred).
- **`/tmp` is not shared between Slurm nodes.** It is local to each node (on the node used for
  this check it is a `tmpfs` of its own). Anything that several jobs or nodes read, such as
  models, run folders and data, goes under your home directory or another shared path
  (the repo's scripts use `~/kelpod-models`, `~/kelpod-data`, `~/kelpod-runs`).
- **Secrets go in environment variables, never in files.** API keys and tokens are never written
  into the repo, config files, scripts or logs. Export them in your shell for the run.
- **Do not run heavy jobs on the login node.** Use Slurm and log each job in
  `docs/EXPERIMENTS.md` (`AGENTS.md`).
- **Python 3.13 is not supported.** `requires-python` pins 3.12; let `uv` pick it.
- **Weights and data are not in git.** Frozen evaluation data live outside the repo
  (`~/kelpod-data/eval/`, see `eval/README.md`); you do not need them to convert plans.
- **The Mac dev machine has no NVIDIA GPU.** Training needs one; converting plans does not.

## Verified

Everything under "Set up" was run from a fresh clone of `https://github.com/kevnantony/kelpod.git`
(default branch) in a scratch directory on 2026-11-30: `uv sync --all-extras`, `uv run python
--version` (3.12.16), `kelpod --help`, both test runs, the weights download and sha256 check, the
no-weights error, the classical and learned conversions, `scripts/demo.py --seed 4`, and the
Streamlit health check. Not verified: `kelpod serve` (the HTTP API), an upload through the Streamlit
page in a browser, macOS, the `apt` packages, and training.
