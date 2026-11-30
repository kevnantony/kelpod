"""Runs the six steps for one input file and records the time each step takes."""

from __future__ import annotations

import time
from pathlib import Path

from kelpod import clean, export, geometry, ocr, segment
from kelpod.contracts import IfcSchema, PipelineResult, StepTiming


def convert(
    source: str | Path,
    output: str | Path | None = None,
    *,
    schema: IfcSchema = "IFC4",
    dpi: float = 200.0,
    plan_scale: float | None = 100.0,
    storey_height_m: float = 2.60,
    page_index: int = 0,
    ocr_backend: str = "rapidocr",
    segment_backend: str | None = None,
    vlm: bool | None = None,
    restore: str | Path | None = None,
    dimfirst: bool | None = None,
) -> PipelineResult:
    """Convert one floor-plan scan to a closed IFC model (one page = one storey for now).

    ``segment_backend=None`` uses the run configuration (``kelpod-run.toml``), default
    ``"learned"``. The learned backend takes its checkpoint from :mod:`kelpod.runconfig` and fails
    with :class:`kelpod.runconfig.CheckpointError` if there is none (no silent fallback);
    pass ``segment_backend="classical"`` to use the OpenCV baseline.

    ``restore`` (experiment E step 0, default off; env ``KELPOD_RESTORE`` / ``KELPOD_RESTORE_IMAGE``):
    a classical method name or a restored gray image; only segmentation sees the restored page,
    OCR/geometry keep the original, and the ink support of every found wall is checked
    (:func:`kelpod.restore.ink_support`).

    ``vlm`` (experiment D, default off; ``None`` reads ``KELPOD_VLM=1``): a vision-language model
    reads the plan (:mod:`kelpod.vlm`) and its reading constrains the geometry step."""
    import os

    if dimfirst or (dimfirst is None and os.environ.get("KELPOD_DIMFIRST") == "1"):
        # experiment E step 1 (default off): dimensions-first candidates, own segmenters/seeds
        from kelpod.dimfirst import convert as _dimfirst

        return _dimfirst(source, output, schema=schema, dpi=dpi, plan_scale=plan_scale,
                         storey_height_m=storey_height_m, page_index=page_index)

    from kelpod.runconfig import default_segment_backend, resolve_checkpoint

    backend = segment_backend or default_segment_backend()
    if backend == "learned":
        segmenter = segment.LearnedSegmenter(weights=resolve_checkpoint().path)
    else:
        segmenter = segment.get_segmenter(backend)
    timings: list[StepTiming] = []

    def timed(step: str, fn, *args, **kwargs):
        t0 = time.perf_counter()
        out = fn(*args, **kwargs)
        timings.append(StepTiming(step=step, seconds=time.perf_counter() - t0))
        return out

    pages = timed("clean", clean.run, source, dpi=dpi, plan_scale=plan_scale)
    page = pages[page_index]
    restore = restore or os.environ.get("KELPOD_RESTORE_IMAGE") or os.environ.get("KELPOD_RESTORE")
    if restore:  # experiment E step 0: segment a restored page, everything else uses the original
        from kelpod import restore as _restore

        seg_page = timed("restore", _restore.restored_page, page, restore)
        seg = timed("segment", segmenter.segment, seg_page)
        _restore.LAST.clear()
        _restore.LAST.update(_restore.ink_support(seg.walls, page.ink))
        seg.notes.append(f"restored page used for segmentation ({restore}); support {_restore.LAST}"[:300])
    else:
        seg = timed("segment", segmenter.segment, page)
        if os.environ.get("KELPOD_SUPPORT") == "1":  # calibration: support of the raw walls
            from kelpod import restore as _restore

            _restore.LAST.clear()
            _restore.LAST.update(_restore.ink_support(seg.walls, page.ink))
    ann = timed("ocr", ocr.run, page, backend=ocr_backend)
    hints = None
    if vlm or (vlm is None and os.environ.get("KELPOD_VLM") == "1"):
        hints = timed("vlm", _vlm_hints, source, page, page_index, dpi)
    graph = timed("geometry", geometry.run, page, seg, ann, vlm=hints)
    model = timed(
        "model", export.build_model, graph, storey_height_m=storey_height_m, name=Path(source).stem
    )
    result = None
    if output is not None:
        result = timed("export", export.write_ifc, model, output, schema=schema)
    return PipelineResult(
        source=str(source), graph=graph, model=model, export=result, timings=timings
    )


def _vlm_hints(source, page, page_index: int, dpi: float):
    from kelpod.vlm.apply import VlmHints, parts
    from kelpod.vlm.reading import read_plan, vlm_image

    reading = read_plan(vlm_image(source, page_index, dpi))
    hints = VlmHints(reading, page.width, page.height, parts=parts())
    if not reading.ok:
        hints.notes.append(f"VLM: no reading ({reading.error}); geometry as without the VLM.")
    return hints
