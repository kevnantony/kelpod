"""Steps 4-5: fit walls to the OCR dimensions, close the graph, build rooms, check consistency.

``run`` never raises for imperfect input: whatever cannot be resolved ends up as a plain-language
issue in ``PlanGraph.report``. Order of work:

1. scale (plan scale, then robustly from dimension spans) and residual skew;
2. snap angles, cluster parallel wall coordinates, merge collinear pieces, bridge opening gaps,
   extend/trim wall ends to junctions (:mod:`.lines`);
3. least-squares fit of the wall lines to the dimension chains (:mod:`.fit`);
4. noding (T-junctions, crossings), spur and loose-piece removal, rooms as holes of the wall
   union, openings placed on walls, room stamps and BRH labels (:mod:`.graph`);
5. graph checks (:mod:`.checks`).
"""

from __future__ import annotations

import logging
import math

from kelpod.contracts import (
    ConsistencyReport,
    OcrAnnotations,
    PlanGraph,
    RasterPage,
    Segmentation,
)

from .checks import check
from .fit import DimM, fit_dimensions
from .graph import (
    GraphBuilder,
    Seg,
    attach_openings,
    close_open_rooms,
    find_rooms,
    label_rooms,
    node_segments,
    snap_free,
)
from .lines import OpeningM, WallM, classify, cluster_lines, merge_and_bridge, snap_ends
from .params import GeometryParams
from .scale import (
    Frame,
    _apply,
    default_m_per_px,
    estimate_scale,
    estimate_skew_deg,
    make_correction,
)

__all__ = ["GeometryParams", "check", "run"]

log = logging.getLogger(__name__)


def run(
    page: RasterPage,
    seg: Segmentation,
    ocr: OcrAnnotations,
    *,
    params: GeometryParams | None = None,
    vlm=None,
) -> PlanGraph:
    """Turn pixel-space segmentation plus OCR into a closed plan-space graph with a report.

    ``vlm``: optional :class:`kelpod.vlm.apply.VlmHints` (experiment D, off by default): a
    vision-language model's reading of the plan used as constraints (main-plan crop, OCR
    dimension filter, overall size for the scale, room stamps, exterior spaces)."""
    prm = params or GeometryParams()
    ocr = ocr if ocr is not None else OcrAnnotations()
    try:
        if vlm is not None:
            return _run_vlm_search(page, seg, ocr, prm, vlm)
        return _run(page, seg, ocr, prm, vlm)
    except Exception as exc:  # last resort: the pipeline must always get a graph back
        log.exception("geometry step failed")
        base = page.m_per_px_from_scale
        graph = PlanGraph(
            m_per_px=base or default_m_per_px(page),
            scale_source="plan_scale" if base else "default",
            image_height_px=page.height,
        )
        report = check(graph)
        report.issues.insert(
            0, f"The geometry step failed ({type(exc).__name__}: {exc}); returned an empty plan."
        )
        graph.report = report
        return graph


def _closure_variants(prm: GeometryParams) -> list[GeometryParams]:
    """Base params first, then looser gap/junction tolerances (VLM-guided closure search)."""
    from dataclasses import replace
    from itertools import product

    out = [prm]
    for end_tol, gap, bridge, free in product((0.25, 0.5, 0.8), (0.30, 0.6), (2.6, 3.5),
                                              (0.30, 0.6)):  # fmt: skip
        v = replace(prm, end_tol_min_m=max(prm.end_tol_min_m, end_tol),
                    small_gap_m=max(prm.small_gap_m, gap),
                    max_bridge_m=max(prm.max_bridge_m, bridge),
                    free_snap_m=max(prm.free_snap_m, free))  # fmt: skip
        if v not in out:
            out.append(v)
    return out


def _named_score(graph: PlanGraph) -> tuple[int, int]:
    named = sum(1 for r in graph.rooms if r.name)
    clash = sum(
        1 for i in (graph.report.issues if graph.report else []) if "fall into the same room" in i
    )
    return named, clash


def _run_vlm_search(page, seg, ocr, prm, vlm) -> PlanGraph:
    """Run the geometry with the VLM hints; if room stamps exist, also try looser closure
    tolerances and keep the variant that closes the most named rooms (ties: base params)."""
    import copy
    import os

    base = _run(page, seg, ocr, prm, copy.deepcopy(vlm))
    if "search" not in vlm.parts or os.environ.get("KELPOD_VLM_SEARCH", "1") == "0":
        return base
    n_stamps = len(vlm.reading.interior_rooms()) if vlm.reading.ok else 0
    if n_stamps == 0:
        return base
    best, best_key, best_i = base, None, 0
    for i, v in enumerate(_closure_variants(prm)):
        g = base if i == 0 else _run(page, seg, ocr, v, copy.deepcopy(vlm))
        named, clash = _named_score(g)
        key = (named - clash, -i)
        if best_key is None or key > best_key:
            best, best_key, best_i = g, key, i
    if best_i and best.report is not None:
        best.report.issues.insert(
            0,
            f"VLM: looser closure tolerances (variant {best_i}) close "
            f"{_named_score(best)[0]} named room(s) instead of {_named_score(base)[0]}.",
        )
    return best


def _finite(*vals: float) -> bool:
    return all(isinstance(v, (int, float)) and math.isfinite(v) for v in vals)


def _run(
    page: RasterPage, seg: Segmentation, ocr: OcrAnnotations, prm: GeometryParams, vlm=None
) -> PlanGraph:
    issues: list[str] = []
    if vlm is not None:
        from kelpod.vlm.apply import prepare

        seg, ocr = prepare(vlm, seg, ocr)

    # 1. scale and residual skew ---------------------------------------------------------------
    m_per_px, scale_source, scale_issues = estimate_scale(page, ocr.dimensions, prm)
    issues += scale_issues
    if vlm is not None:
        m_per_px, scale_source = _vlm_scale(vlm, seg, m_per_px, scale_source, issues)
    raw = [
        w
        for w in (seg.walls if seg is not None else [])
        if _finite(*w.p0, *w.p1, w.thickness_px) and w.thickness_px > 0
    ]
    skew = estimate_skew_deg([(w.p0, w.p1) for w in raw], prm.max_skew_deg)
    frame = Frame(m_per_px, page.height, page.width / 2, page.height / 2)
    if abs(skew) >= prm.min_skew_deg:
        frame.rot_rad = math.radians(-skew)
        if abs(skew) > 0.5:
            issues.append(f"The walls were rotated by {skew:.1f}° and straightened.")

    walls_m = []
    n_thin = 0
    for w in raw:
        t = w.thickness_px * m_per_px
        if t < prm.min_thickness_m:
            n_thin += 1
            continue
        walls_m.append(WallM(frame.to_m_raw(w.p0), frame.to_m_raw(w.p1), t, w.kind))
    if n_thin:
        issues.append(
            f"Ignored {n_thin} wall piece(s) thinner than {prm.min_thickness_m * 100:.0f} cm."
        )
    openings_m = [
        OpeningM(o.kind, frame.to_m_raw(o.p0), frame.to_m_raw(o.p1))
        for o in (seg.openings if seg is not None else [])
        if _finite(*o.p0, *o.p1)
    ]

    # 2. axis lines ----------------------------------------------------------------------------
    pieces, free = classify(walls_m, prm)
    lines = cluster_lines(pieces, prm)
    pieces, synthetic = merge_and_bridge(pieces, lines, openings_m, prm, issues)
    pieces = snap_ends(pieces, prm)

    # 3. dimension fit -------------------------------------------------------------------------
    dims = _dims_m(ocr, frame)
    residual = None
    if dims and pieces:
        try:
            fit = fit_dimensions(lines, pieces, dims, prm)
        except Exception as exc:  # keep going with the drawn geometry
            log.exception("dimension fit failed")
            issues.append(f"The dimension fit failed ({exc}); walls are as drawn.")
            fit = None
        if fit is not None and fit.mode is not None:
            residual = fit.residual_m
            fx = [
                (ln.coord, c) for ln, c in zip(lines, fit.coords, strict=True) if ln.orient == "v"
            ]
            fy = [
                (ln.coord, c) for ln, c in zip(lines, fit.coords, strict=True) if ln.orient == "h"
            ]
            frame.fx, frame.fy = make_correction(fx), make_correction(fy)
            for ln, c in zip(lines, fit.coords, strict=True):
                ln.coord = c
            for p in pieces:
                p.c = lines[p.line].coord
            issues.append(
                f"Fitted the walls to {fit.n_used} of {fit.n_dims} dimension labels "
                f"(ticks on wall {'faces' if fit.mode == 'faces' else 'centrelines'}); "
                f"RMS error {fit.residual_before_m * 100:.1f} cm before, "
                f"{fit.residual_m * 100:.1f} cm after."
            )
            if fit.n_outliers:
                issues.append(
                    f"{fit.n_outliers} dimension label(s) contradict the others and were ignored "
                    "(possible OCR misreading)."
                )
        elif fit is not None:
            issues.append(
                f"None of the {len(dims)} dimension labels could be matched to walls; "
                "walls are as drawn."
            )
    elif not ocr.dimensions:
        issues.append("No dimension labels were read; wall lengths are as drawn (not verified).")

    # 4. graph ---------------------------------------------------------------------------------
    segs: list[Seg] = []
    for p in pieces:
        orient_x = frame.fx if p.orient == "h" else frame.fy
        a = lines[p.ref_a].coord if p.ref_a is not None else _apply(orient_x, p.a)
        b = lines[p.ref_b].coord if p.ref_b is not None else _apply(orient_x, p.b)
        if b - a <= 1e-6:
            continue
        if p.orient == "h":
            segs.append(Seg((a, p.c), (b, p.c), p.t, p.kind))
        else:
            segs.append(Seg((p.c, a), (p.c, b), p.t, p.kind))
    free_segs = [Seg(frame.correct(w.p0), frame.correct(w.p1), w.t, w.kind) for w in free]
    segs += snap_free(free_segs, segs, prm.free_snap_m)
    segs = node_segments(segs, eps=prm.node_tol_m / 2)

    gb = GraphBuilder(segs, prm)
    n_spurs = gb.remove_spurs()
    n_loose, len_loose = gb.prune_components()
    gb.merge_collinear()
    nodes, walls = gb.finish()
    n_closed = 0
    if prm.close_ray_m > 0:
        segs, n_closed = close_open_rooms(_segs_of(nodes, walls), prm)
        if n_closed:
            segs = node_segments(segs, eps=prm.node_tol_m / 2)
            gb = GraphBuilder(segs, prm)
    gb.merge_collinear()
    nodes, walls = gb.finish()
    if n_spurs:
        issues.append(f"Removed {n_spurs} short wall stub(s) sticking out of junctions.")
    if n_closed:
        issues.append(f"Joined {n_closed} loose wall end(s) to the nearest wall.")
    if n_loose:
        issues.append(
            f"Dropped {n_loose} loose wall piece(s) ({len_loose:.1f} m in total) that are not "
            "connected to the building."
        )

    rooms, n_small = find_rooms(nodes, walls, prm)
    if vlm is not None:
        from kelpod.vlm.apply import drop_exterior_rooms

        n_ext = drop_exterior_rooms(vlm, rooms, frame.to_m)
        if n_ext:
            issues.append(
                f"VLM: {n_ext} closed area(s) labelled as exterior space (terrace, garden, "
                "courtyard ...) are not rooms."
            )
    if n_small:
        issues.append(
            f"Ignored {n_small} enclosed area(s) smaller than {prm.min_room_area_m2:g} m² "
            "(shafts or drawing artefacts)."
        )
    stamps = [(st, frame.to_m(st.anchor)) for st in ocr.room_stamps if _finite(*st.anchor)]
    label_rooms(rooms, stamps, issues)

    all_openings = [
        OpeningM(o.kind, frame.correct(o.p0), frame.correct(o.p1), o.synthetic)
        for o in openings_m + synthetic
    ]
    sills = [(s.value_m, frame.to_m(s.anchor)) for s in ocr.sill_heights if _finite(*s.anchor)]
    openings = attach_openings(all_openings, nodes, walls, sills, prm, issues)

    graph = PlanGraph(
        nodes=nodes,
        walls=walls,
        openings=openings,
        rooms=rooms,
        m_per_px=m_per_px,
        scale_source=scale_source,
        image_height_px=page.height,
    )

    # 5. checks --------------------------------------------------------------------------------
    report = check(graph)
    report.dimension_residual_m = residual
    if vlm is not None:
        rd = vlm.reading
        if rd.ok and rd.interior_rooms():
            n_v = len(rd.interior_rooms())
            if n_v != len(rooms):
                issues.append(f"VLM: the plan names {n_v} room(s); the geometry has {len(rooms)}.")
        issues = vlm.notes + issues
    report.issues = issues + report.issues
    _room_closure_vs_segmentation(report, graph, seg, frame, prm)
    graph.report = report
    return graph


def _segs_of(nodes, walls) -> list[Seg]:
    pos = {n.id: (n.x, n.y) for n in nodes}
    return [Seg(pos[w.start], pos[w.end], w.thickness_m, w.kind) for w in walls]


def _vlm_scale(vlm, seg, m_per_px: float, source: str, issues: list[str]) -> tuple[float, str]:
    """Use the VLM's overall size when OCR gave no scale, or when it disagrees by > 5 %."""
    from kelpod.vlm.apply import vlm_scale

    s = vlm_scale(vlm, seg)
    if s is None:
        return m_per_px, source
    if source == "dimensions" and abs(m_per_px / s - 1.0) <= 0.05:
        return m_per_px, source
    rd = vlm.reading
    issues.append(
        f"VLM: scale from the overall size {rd.overall_width_m:.2f} x {rd.overall_depth_m:.2f} m "
        f"over the wall extent ({s * 1000:.3f} mm/px; was {m_per_px * 1000:.3f} from {source})."
    )
    return s, "vlm"


def _dims_m(ocr: OcrAnnotations, frame: Frame) -> list[DimM]:
    out = []
    tan10 = math.tan(math.radians(10))
    for d in ocr.dimensions:
        if d.line is None or not _finite(d.value_m, *d.line[0], *d.line[1]) or d.value_m <= 0:
            continue
        (x0, y0), (x1, y1) = frame.to_m_raw(d.line[0]), frame.to_m_raw(d.line[1])
        dx, dy = abs(x1 - x0), abs(y1 - y0)
        if dy <= tan10 * dx:
            out.append(DimM("x", min(x0, x1), max(x0, x1), d.value_m, d.text))
        elif dx <= tan10 * dy:
            out.append(DimM("y", min(y0, y1), max(y0, y1), d.value_m, d.text))
    return out


def _room_closure_vs_segmentation(
    report: ConsistencyReport, graph: PlanGraph, seg: Segmentation | None, frame: Frame, prm
) -> None:
    """Room closure against the rooms the segmentation saw: how many became closed polygons."""
    if seg is None or not seg.rooms:
        return
    from shapely.geometry import Point as SPoint
    from shapely.geometry import Polygon

    min_px = prm.min_room_area_m2 / (graph.m_per_px**2)
    regions = [r for r in seg.rooms if r.area_px >= min_px and _finite(*r.seed)]
    if not regions:
        return
    polys = [Polygon(r.polygon) for r in graph.rooms]
    hits = 0
    for r in regions:
        p = SPoint(frame.to_m(r.seed))
        if any(poly.contains(p) for poly in polys):
            hits += 1
    report.room_closure = hits / len(regions)
    if hits < len(regions):
        report.issues.append(
            f"{len(regions) - hits} of {len(regions)} room regions seen by the segmentation "
            "did not become closed rooms."
        )
