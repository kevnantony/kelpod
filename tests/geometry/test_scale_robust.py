"""Scale consensus: unit slips, bimodal labels, room-stamp arbitration (constructed fixtures)."""

from __future__ import annotations

import numpy as np

from kelpod.contracts import DimensionLabel, RasterPage, Room
from kelpod.geometry.params import GeometryParams
from kelpod.geometry.scale import (
    alternative_scale,
    estimate_scale,
    prefer_alternative,
    scale_evidence,
)

PRM = GeometryParams()
M = 0.0127  # 200 dpi, 1:100


def _page(plan_scale: float | None = 100.0) -> RasterPage:
    return RasterPage(image=np.zeros((50, 50), np.uint8), source="t", ink=np.zeros((50, 50), bool), dpi=200.0, plan_scale=plan_scale)


def _dim(value_m: float, m_per_px: float, conf: float = 1.0, span_m=None) -> DimensionLabel:
    n = (span_m or value_m) / m_per_px
    return DimensionLabel(value_m=value_m, text=str(value_m), anchor=(0, 0), line=((0, 0), (n, 0)),
                          confidence=conf)


def _room(area: float, stamp: float | None) -> Room:
    return Room(id=0, polygon=[(0, 0), (1, 0), (1, 1)], area_m2=area, stamp_area_m2=stamp)


def test_agreeing_dimensions_win_over_plan_scale():
    true = M * 1.2  # the scan was resampled: dimensions know better than dpi x scale
    dims = [_dim(v, true) for v in (3.0, 4.5, 5.2, 2.4)]
    m, src, _ = estimate_scale(_page(), dims, PRM)
    assert src == "dimensions" and abs(m / true - 1) < 1e-6


def test_unit_slip_is_repaired_toward_plan_scale():
    dims = [_dim(v, M) for v in (3.0, 4.5, 5.2)] + [_dim(2.4 * 100, M, span_m=2.4), _dim(3.6 / 10, M, span_m=3.6)]
    ev = scale_evidence(_page(), dims, PRM)
    assert ev.n_repaired == 2 and ev.n_cluster == 5
    m, src, issues = estimate_scale(_page(), dims, PRM)
    assert src == "dimensions" and abs(m / M - 1) < 1e-6
    assert any("unit slip" in i for i in issues)


def test_bimodal_labels_take_the_larger_weighted_cluster():
    # 40 % misread by a common factor 1.3: the old global median / 50 % rule fell back to the plan
    dims = [_dim(v, M) for v in (3.0, 4.5, 5.2, 2.4)] + [_dim(v, M * 1.3) for v in (3.0, 4.0)]
    m, src, _ = estimate_scale(_page(), dims, PRM)
    assert src == "dimensions" and abs(m / M - 1) < 1e-6


def test_confidence_decides_a_tie():
    dims = [_dim(3.0, M, 0.9), _dim(4.0, M, 0.9), _dim(3.0, M * 1.5, 0.2), _dim(4.0, M * 1.5, 0.2)]
    m, _, _ = estimate_scale(_page(), dims, PRM)
    assert abs(m / M - 1) < 1e-6


def test_scattered_labels_fall_back_to_plan_scale():
    dims = [_dim(3.0, M * f) for f in (0.5, 0.8, 1.3, 1.9, 2.5)]
    m, src, _ = estimate_scale(_page(), dims, PRM)
    assert src == "plan_scale" and m == _page().m_per_px_from_scale


def test_no_plan_scale_uses_the_single_cluster():
    m, src, _ = estimate_scale(_page(None), [_dim(3.0, 0.02)], PRM)
    assert src == "dimensions" and abs(m - 0.02) < 1e-9


def test_alternative_is_the_other_candidate():
    dims = [_dim(v, M * 1.3) for v in (3.0, 4.5, 5.2)]
    alt = alternative_scale(_page(), dims, PRM, chosen=M * 1.3)
    assert alt is not None and alt[1] == "plan_scale" and abs(alt[0] / M - 1) < 1e-9
    agree = [_dim(v, M) for v in (3.0, 4.5, 5.2)]
    assert alternative_scale(_page(), agree, PRM, chosen=M * 1.02) is None


def test_stamps_overrule_only_when_they_clearly_pick_the_other_scale():
    f = 1 / 1.3  # alternative scale is 1/1.3 of the chosen one: areas shrink by f**2
    rooms = [_room(a * 1.3**2, a) for a in (12.0, 20.0, 9.5)]
    assert prefer_alternative(rooms, f, PRM)
    good = [_room(a, a * 1.01) for a in (12.0, 20.0, 9.5)]
    assert not prefer_alternative(good, f, PRM)  # stamps agree with the chosen scale
    assert not prefer_alternative(rooms[:1], f, PRM)  # one stamp is not evidence
    mixed = [_room(12.0 * 1.3**2, 12.0), _room(20.0, 20.0), _room(9.5, 9.5 * 1.4)]
    assert not prefer_alternative(mixed, f, PRM)  # stamps contradict each other
