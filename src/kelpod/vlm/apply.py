"""Use a :class:`VlmReading` as constraints for the geometry step (experiment D).

The VLM is the reader, the CV pipeline the geometer. Nothing here takes a position from the VLM
as geometry; positions only decide *which* CV element or OCR label a VLM value belongs to.

* ``crop``: on sheets with several drawings, keep only CV/OCR elements inside the main plan.
* ``dims``: drop OCR dimension labels whose value the VLM did not read anywhere on the plan
  (OCR misreads such as ``178⁵`` -> ``2865``), when the VLM read enough dimensions.
* ``scale``: metres per pixel from the VLM's overall width/depth and the CV wall extent, used when
  the OCR dimensions gave no scale or disagree with it (both VLM extents must agree).
* ``stamps``: VLM room stamps (name, stamped area) added where OCR found none; stamped areas
  corrected where OCR read them wrong (``20,91 m²`` -> ``2091``).
* ``search``: looser closure tolerances tried in the geometry step; the variant that closes the
  most rooms carrying a (VLM or OCR) stamp wins, base parameters on ties.
* ``exterior``: closed regions that contain only an exterior label (Terrasse, Garten, Vorhof ...)
  are not rooms.

Each part can be switched off with ``KELPOD_VLM_PARTS`` (comma list, default all).
"""

from __future__ import annotations

import math
import os
import unicodedata
from dataclasses import dataclass, field

from kelpod.contracts import OcrAnnotations, Point, RoomStamp, Segmentation

from .reading import VlmReading

ALL_PARTS = ("crop", "dims", "scale", "stamps", "exterior", "search")


def parts() -> set[str]:
    raw = os.environ.get("KELPOD_VLM_PARTS", "")
    return set(p.strip() for p in raw.replace("+", ",").split(",") if p.strip()) or set(ALL_PARTS)


@dataclass
class VlmHints:
    reading: VlmReading
    width_px: int
    height_px: int
    parts: set[str] = field(default_factory=lambda: set(ALL_PARTS))
    exterior_anchors: list[Point] = field(default_factory=list)
    interior_anchors: list[Point] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_px(self, p: tuple[float, float]) -> Point:
        return (p[0] / 1000.0 * self.width_px, p[1] / 1000.0 * self.height_px)


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.lower())
    return "".join(c for c in s if c.isalnum())


def _close(a: float, b: float, rel: float = 0.006, abs_m: float = 0.006) -> bool:
    return abs(a - b) <= max(abs_m, rel * max(a, b))


def _in_box(p: Point, box: tuple[float, float, float, float]) -> bool:
    return box[0] <= p[0] <= box[2] and box[1] <= p[1] <= box[3]


def prepare(
    hints: VlmHints, seg: Segmentation | None, ocr: OcrAnnotations
) -> tuple[Segmentation | None, OcrAnnotations]:
    """Apply crop, dimension filter and room stamps before the geometry step runs."""
    r = hints.reading
    if not r.ok:
        return seg, ocr
    ocr = ocr.model_copy(deep=True)
    # --- crop to the main plan when the sheet holds several drawings -------------------------
    floor_plans = [p for p in r.plans if str(p.get("kind", "floor_plan")) == "floor_plan"]
    box = r.main_bbox()
    if "crop" in hints.parts and box is not None and len(r.plans) > 1:
        pad = 25.0  # of 1000
        x0, y0 = hints.to_px((box[0] - pad, box[1] - pad))
        x1, y1 = hints.to_px((box[2] + pad, box[3] + pad))
        bpx = (x0, y0, x1, y1)
        if seg is not None:
            seg = seg.model_copy()
            n0 = len(seg.walls)

            def mid(a, b):
                return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)

            seg.walls = [w for w in seg.walls if _in_box(mid(w.p0, w.p1), bpx)]
            seg.openings = [o for o in seg.openings if _in_box(mid(o.p0, o.p1), bpx)]
            seg.rooms = [rr for rr in seg.rooms if _in_box(rr.seed, bpx)]
            hints.notes.append(
                f"VLM: {len(r.plans)} drawings on the sheet ({len(floor_plans)} floor plans); "
                f"kept the main plan ({len(seg.walls)} of {n0} wall pieces)."
            )
        ocr.dimensions = [d for d in ocr.dimensions if _in_box(d.anchor, bpx)]
        ocr.room_stamps = [s for s in ocr.room_stamps if _in_box(s.anchor, bpx)]
        ocr.sill_heights = [s for s in ocr.sill_heights if _in_box(s.anchor, bpx)]
    # --- drop OCR dimensions the VLM never read ----------------------------------------------
    vals = [d.value_m for d in r.dimensions]
    if r.overall_width_m:
        vals.append(r.overall_width_m)
    if r.overall_depth_m:
        vals.append(r.overall_depth_m)
    if "dims" in hints.parts and len(vals) >= 8 and ocr.dimensions:
        keep = [d for d in ocr.dimensions if any(_close(d.value_m, v) for v in vals)]
        dropped = len(ocr.dimensions) - len(keep)
        if dropped and len(keep) >= 2:
            hints.notes.append(
                f"VLM: dropped {dropped} of {len(ocr.dimensions)} OCR dimension labels whose "
                "value the VLM did not read anywhere on the plan (likely OCR misreadings)."
            )
            ocr.dimensions = keep
    # --- room stamps --------------------------------------------------------------------------
    if "stamps" in hints.parts or "exterior" in hints.parts:
        vrooms = [rm for rm in r.rooms if rm.center is not None]
        if box is not None and len(r.plans) > 1:
            vrooms = [rm for rm in vrooms if _in_box(rm.center, box)]
        used: set[int] = set()
        for st in ocr.room_stamps:
            j = next(
                (
                    k
                    for k, rm in enumerate(vrooms)
                    if k not in used and _norm(rm.name) == _norm(st.name)
                ),
                None,
            )
            if j is None:
                continue
            used.add(j)
            rm = vrooms[j]
            if "stamps" in hints.parts and rm.area_m2 and rm.area_m2 < 500:
                if st.area_m2 is None or not _close(st.area_m2, rm.area_m2, rel=0.05, abs_m=0.1):
                    st.area_m2 = rm.area_m2
            (hints.exterior_anchors if rm.exterior else hints.interior_anchors).append(st.anchor)
        added = 0
        for k, rm in enumerate(vrooms):
            if k in used:
                continue
            p = hints.to_px(rm.center)
            if rm.exterior:
                hints.exterior_anchors.append(p)
                continue
            hints.interior_anchors.append(p)
            if "stamps" in hints.parts:
                ocr.room_stamps.append(
                    RoomStamp(
                        name=rm.name,
                        area_m2=rm.area_m2,
                        text=f"[vlm] {rm.name}",
                        anchor=p,
                        confidence=0.5,
                    )  # fmt: skip
                )
                added += 1
        hints.interior_anchors += [s.anchor for s in ocr.room_stamps]
        if added:
            hints.notes.append(f"VLM: added {added} room stamp(s) that OCR did not read.")
    return seg, ocr


def wall_extent_px(seg: Segmentation | None) -> tuple[float, float] | None:
    """Outer width/height of the CV walls in pixels (wall faces, not centrelines)."""
    if seg is None or not seg.walls:
        return None
    xs0, xs1, ys0, ys1 = [], [], [], []
    for w in seg.walls:
        if not all(math.isfinite(v) for v in (*w.p0, *w.p1, w.thickness_px)):
            continue
        h = w.thickness_px / 2
        xs0.append(min(w.p0[0], w.p1[0]) - h)
        xs1.append(max(w.p0[0], w.p1[0]) + h)
        ys0.append(min(w.p0[1], w.p1[1]) - h)
        ys1.append(max(w.p0[1], w.p1[1]) + h)
    if not xs0:
        return None
    return (max(xs1) - min(xs0), max(ys1) - min(ys0))


def vlm_scale(hints: VlmHints, seg: Segmentation | None, rot_deg: float = 0.0) -> float | None:
    """m/px from the VLM's overall width and depth over the CV wall extent; None unless both
    are read and agree within 4 %."""
    r = hints.reading
    if "scale" not in hints.parts or not r.ok:
        return None
    ext = wall_extent_px(seg)
    if ext is None or not r.overall_width_m or not r.overall_depth_m:
        return None
    if min(ext) < 20:
        return None
    sw, sd = r.overall_width_m / ext[0], r.overall_depth_m / ext[1]
    if abs(sw / sd - 1.0) > 0.04:
        hints.notes.append(
            f"VLM: overall size {r.overall_width_m:.2f} x {r.overall_depth_m:.2f} m does not fit "
            f"the wall extent (scales {sw:.5f} / {sd:.5f} m/px differ); not used for scale."
        )
        return None
    return (sw + sd) / 2


def drop_exterior_rooms(hints: VlmHints, rooms: list, to_m) -> int:
    """Remove closed regions that hold an exterior label and no interior label; returns count."""
    if "exterior" not in hints.parts or not hints.exterior_anchors:
        return 0
    from shapely.geometry import Point as SPoint
    from shapely.geometry import Polygon

    ext = [SPoint(to_m(p)) for p in hints.exterior_anchors]
    inn = [SPoint(to_m(p)) for p in hints.interior_anchors]
    keep, n = [], 0
    for r in rooms:
        poly = Polygon(r.polygon)
        if any(poly.contains(q) for q in ext) and not any(poly.contains(q) for q in inn):
            n += 1
            continue
        keep.append(r)
    rooms[:] = keep
    return n
