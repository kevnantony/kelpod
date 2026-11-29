"""Joining dangling wall ends (open-plan partitions, gaps next to openings)."""

from __future__ import annotations

from kelpod.contracts import WallKind
from kelpod.geometry import GeometryParams
from kelpod.geometry.graph import (
    GraphBuilder,
    Seg,
    close_free_ends,
    close_open_rooms,
    find_rooms,
    node_segments,
)

PRM = GeometryParams()
K = WallKind.INTERIOR


def _box() -> list[Seg]:
    return [
        Seg((0, 0), (6, 0), 0.24, K),
        Seg((6, 0), (6, 4), 0.24, K),
        Seg((6, 4), (0, 4), 0.24, K),
        Seg((0, 4), (0, 0), 0.24, K),
    ]


def _rooms(segs):
    gb = GraphBuilder(node_segments(segs, 0.005), PRM)
    nodes, walls = gb.finish()
    return nodes, walls, find_rooms(nodes, walls, PRM)[0]


def test_partition_ending_in_open_space_is_extended_to_the_wall():
    segs = _box() + [Seg((3, 0), (3, 2.5), 0.12, K)]  # free end 1.5 m before the top wall
    new, n = close_free_ends(node_segments(segs, 0.005), PRM)
    assert n == 1
    nodes, walls, rooms = _rooms(new)
    assert len(rooms) == 2
    assert all(len([w for w in walls if i in (w.start, w.end)]) >= 2 for i in range(len(nodes)))


def test_small_gap_next_to_wall_end_is_closed_to_the_node():
    segs = _box()[:3] + [Seg((0, 4), (0, 0.15), 0.24, K)]  # last wall stops 15 cm short
    new, n = close_free_ends(node_segments(segs, 0.005), PRM)
    assert n >= 1
    assert len(_rooms(new)[2]) == 1


def test_far_free_end_stays_free():
    segs = _box() + [Seg((3, 0), (3, 0.8), 0.12, K)]  # 3.2 m from the top wall
    _, n = close_free_ends(node_segments(segs, 0.005), PRM)
    assert n == 0


def test_closed_box_is_unchanged():
    new, n = close_free_ends(_box(), PRM)
    assert n == 0 and new == _box()


def test_diagonal_free_end_extends_along_its_direction():
    segs = _box() + [Seg((0, 0), (1.5, 1.5), 0.12, K)]
    segs[-1] = Seg((6, 2), (5, 3), 0.12, K)  # 45 degree stub off the right wall, ray -> top wall
    new, n = close_free_ends(node_segments(segs, 0.005), PRM)
    assert n == 1
    ends = {p for s in new for p in (s.p0, s.p1)}
    assert any(abs(x - 4) < 1e-6 and abs(y - 4) < 1e-6 for x, y in ends)


def test_gated_closure_kept_when_it_closes_a_room():
    segs = _box()[:3] + [Seg((0, 4), (0, 1.0), 0.24, K)]  # open ring, 1 m gap at the corner
    new, n = close_open_rooms(node_segments(segs, 0.005), PRM)
    assert n >= 1
    assert len(_rooms(new)[2]) == 1


def test_gated_closure_dropped_when_it_closes_nothing():
    # a free partition inside an open plan (no ring possible) that would only be extended onto a wall
    segs = [Seg((0, 0), (6, 0), 0.24, K), Seg((0, 4), (2, 4), 0.24, K), Seg((1, 0), (1, 2.5), 0.12, K)]
    _, n_plain = close_free_ends(node_segments(segs, 0.005), PRM)
    gated, n = close_open_rooms(node_segments(segs, 0.005), PRM)
    assert n_plain == 1 and n == 0
    assert _rooms(gated)[2] == []
