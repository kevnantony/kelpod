"""Scale (metres per pixel) and the image -> plan transform."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from kelpod.contracts import DimensionLabel, Point, RasterPage

from .params import GeometryParams


@dataclass
class Frame:
    """Image space (px, y down) -> plan space (m, y up), with an optional residual rotation
    about the image centre (removes skew that the clean step left behind)."""

    m_per_px: float
    height: int
    cx: float = 0.0
    cy: float = 0.0
    rot_rad: float = 0.0
    fx: tuple[np.ndarray, np.ndarray] | None = field(default=None)
    fy: tuple[np.ndarray, np.ndarray] | None = field(default=None)
    """Piecewise-linear corrections from the dimension fit (old -> new coordinate)."""

    def rotate_px(self, p: Point) -> Point:
        if not self.rot_rad:
            return (float(p[0]), float(p[1]))
        c, s = math.cos(self.rot_rad), math.sin(self.rot_rad)
        dx, dy = p[0] - self.cx, p[1] - self.cy
        return (self.cx + c * dx - s * dy, self.cy + s * dx + c * dy)

    def to_m_raw(self, p: Point) -> Point:
        """Image px -> plan metres before the dimension fit."""
        x, y = self.rotate_px(p)
        return (x * self.m_per_px, (self.height - y) * self.m_per_px)

    def correct(self, p: Point) -> Point:
        """Apply the dimension-fit correction to a plan point."""
        return (_apply(self.fx, p[0]), _apply(self.fy, p[1]))

    def to_m(self, p: Point) -> Point:
        return self.correct(self.to_m_raw(p))


def _apply(f: tuple[np.ndarray, np.ndarray] | None, v: float) -> float:
    if f is None or len(f[0]) == 0:
        return float(v)
    old, new = f
    if len(old) == 1:
        return float(v + new[0] - old[0])
    if v <= old[0]:
        return float(v + new[0] - old[0])
    if v >= old[-1]:
        return float(v + new[-1] - old[-1])
    return float(np.interp(v, old, new))


def make_correction(pairs: list[tuple[float, float]]) -> tuple[np.ndarray, np.ndarray] | None:
    """Monotone piecewise-linear map from (old, new) coordinate pairs."""
    if not pairs:
        return None
    pairs = sorted(pairs)
    old = np.array([p[0] for p in pairs], dtype=float)
    new = np.array([p[1] for p in pairs], dtype=float)
    keep = np.concatenate([[True], np.diff(old) > 1e-9])
    old, new = old[keep], new[keep]
    new = np.maximum.accumulate(new)  # never fold the plan over itself
    return old, new


def default_m_per_px(page: RasterPage) -> float:
    dpi = page.dpi if page.dpi and page.dpi > 0 else 200.0
    return 0.0254 / dpi * 100.0


@dataclass
class ScaleEvidence:
    """What the labels say about m/px: the best cluster of span ratios and the plan scale."""

    dim_m: float | None  # weighted median of the largest cluster of metres per pixel ratios
    dim_ok: bool  # the cluster is trustworthy on its own (see :func:`scale_evidence`)
    base: float | None  # from the declared plan scale and dpi
    n_labels: int = 0
    n_cluster: int = 0
    n_repaired: int = 0  # labels whose ratio was a power of ten off (unit slip) and repaired


def _ratios(dims: list[DimensionLabel]) -> tuple[np.ndarray, np.ndarray]:
    r, w = [], []
    for d in dims:
        if d.line is None or not (d.value_m and d.value_m > 0) or not math.isfinite(d.value_m):
            continue
        (x0, y0), (x1, y1) = d.line
        length = math.hypot(x1 - x0, y1 - y0)
        if length < 5:
            continue
        r.append(d.value_m / length)
        c = float(d.confidence) if math.isfinite(d.confidence) else 0.5
        w.append(min(1.0, max(0.05, c)))
    return np.array(r), np.array(w)


def scale_evidence(
    page: RasterPage, dims: list[DimensionLabel], prm: GeometryParams
) -> ScaleEvidence:
    """Robust consensus of the dimension spans.

    * A label whose ratio is a power of ten away from the plan scale (``2,45`` read as ``245``,
      cm against m) and fits it after the shift is repaired first.
    * The largest cluster (confidence weighted, within ``scale_inlier_rel``) wins, not the global
      median: a bimodal set (half the labels misread) still gives the half that agrees.
    * The cluster is trusted if it has >= 2 members holding >= 35 % of the weight (or one label and
      no plan scale).
    """
    base = page.m_per_px_from_scale
    r, w = _ratios(dims)
    if len(r) == 0:
        return ScaleEvidence(None, False, base)
    n_rep = 0
    if base is not None and base > 0:
        k = np.round(np.log10(r / base))
        shifted = r / np.power(10.0, k)
        fix = (k != 0) & (np.abs(shifted / base - 1.0) <= prm.scale_inlier_rel)
        n_rep = int(fix.sum())
        r = np.where(fix, shifted, r)
    best, best_key = None, None
    for i in range(len(r)):
        mem = np.abs(r / r[i] - 1.0) <= prm.scale_inlier_rel
        closeness = -abs(math.log(r[i] / base)) if base else 0.0
        key = (round(float(w[mem].sum()), 6), int(mem.sum()), closeness)
        if best_key is None or key > best_key:
            best, best_key = mem, key
    rm, wm = r[best], w[best]
    order = np.argsort(rm)
    cw = np.cumsum(wm[order])
    m = float(rm[order][np.searchsorted(cw, cw[-1] / 2.0)])
    n = int(best.sum())
    ok = (n >= 2 and wm.sum() >= 0.35 * w.sum()) or (n >= 1 and base is None)
    return ScaleEvidence(m, ok, base, len(r), n, n_rep)


def estimate_scale(
    page: RasterPage, dims: list[DimensionLabel], prm: GeometryParams
) -> tuple[float, str, list[str]]:
    """Metres per pixel: from the dimension spans if they agree, else from the plan scale."""
    issues: list[str] = []
    ev = scale_evidence(page, dims, prm)
    base = ev.base
    if ev.n_repaired:
        issues.append(
            f"{ev.n_repaired} dimension label(s) were a power of ten off the plan scale "
            "(unit slip) and were repaired."
        )
    if ev.dim_m is not None and ev.dim_ok:
        m = ev.dim_m
        if base is not None and abs(m / base - 1.0) > 0.15:
            issues.append(
                f"The dimensions imply a scale {abs(m / base - 1.0) * 100:.0f} % away from "
                f"1:{page.plan_scale:g}; the dimensions were used. Check the plan scale."
            )
        return m, "dimensions", issues
    if ev.dim_m is not None:
        issues.append(
            f"The {ev.n_labels} dimension labels with measured spans disagree on the scale; "
            "the plan scale was used instead."
        )
    if base is not None and base > 0:
        return float(base), "plan_scale", issues
    issues.append("No plan scale and no usable dimensions: assumed 1:100.")
    return default_m_per_px(page), "default", issues


def alternative_scale(
    page: RasterPage, dims: list[DimensionLabel], prm: GeometryParams, chosen: float
) -> tuple[float, str] | None:
    """The other candidate scale (dimension cluster against plan scale) if it differs by more
    than ``scale_alt_rel`` from the chosen one: input of the room-stamp arbitration."""
    ev = scale_evidence(page, dims, prm)
    cands = []
    if ev.dim_m is not None:
        cands.append((ev.dim_m, "dimensions"))
    if ev.base:
        cands.append((float(ev.base), "plan_scale"))
    for m, src in cands:
        if abs(m / chosen - 1.0) > prm.scale_alt_rel:
            return m, src
    return None


def stamp_scale_error(rooms, factor: float) -> tuple[float, int] | None:
    """Median relative error of the stamped room areas if all lengths were scaled by ``factor``,
    and the number of stamped rooms used (None below two)."""
    errs = [
        abs(r.area_m2 * factor * factor / r.stamp_area_m2 - 1.0)
        for r in rooms
        if r.stamp_area_m2 and r.stamp_area_m2 > 0 and r.area_m2 > 0
    ]
    if len(errs) < 2:
        return None
    return float(np.median(errs)), len(errs)


def prefer_alternative(rooms, factor: float, prm: GeometryParams) -> bool:
    """Room stamps are written areas, independent of the dimension chains. Switch to the other
    scale only if they clearly contradict the chosen one and clearly support the other."""
    cur, alt = stamp_scale_error(rooms, 1.0), stamp_scale_error(rooms, factor)
    if cur is None or alt is None:
        return False
    return cur[0] > prm.scale_stamp_bad and alt[0] < prm.scale_stamp_good and alt[0] <= 0.5 * cur[0]


def estimate_skew_deg(walls_px: list[tuple[Point, Point]], max_deg: float) -> float:
    """Weighted median deviation of near-axis walls from 0/90 degrees (image space).

    The angle error of a piece falls with 1/length, so weights are length squared
    (inverse variance); short pieces would otherwise invent a skew on straight plans."""
    devs, wts = [], []
    for p0, p1 in walls_px:
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        length = math.hypot(dx, dy)
        if length < 1e-6:
            continue
        a = math.degrees(math.atan2(dy, dx))
        r = ((a + 45.0) % 90.0) - 45.0
        if abs(r) <= max_deg:
            devs.append(r)
            wts.append(length * length)
    if not devs:
        return 0.0
    order = np.argsort(devs)
    d = np.asarray(devs)[order]
    wt = np.asarray(wts)[order]
    med = float(d[np.searchsorted(np.cumsum(wt), wt.sum() / 2.0)])
    keep = np.abs(d - med) <= 2.0  # weighted mean of the inliers: uses every piece's evidence
    return float(np.sum(d[keep] * wt[keep]) / np.sum(wt[keep]))
