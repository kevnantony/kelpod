"""Slanted walls delivered as staircases of axis pieces, and stamp-aware room labelling."""

import math

from kelpod.contracts import OpeningKind, Room, RoomStamp, WallKind
from kelpod.geometry.graph import label_rooms
from kelpod.geometry.lines import OpeningM, WallM, classify, merge_staircases
from kelpod.geometry.params import GeometryParams

PRM = GeometryParams()


def _staircase(n: int, step_len: float, rise: float, t: float = 0.30, x0: float = 0.0):
    """n horizontal pieces, each step_len long, each shifted by `rise` in y."""
    return [
        WallM(
            (x0 + i * step_len, i * rise), (x0 + (i + 1) * step_len, i * rise), t, WallKind.UNKNOWN
        )
        for i in range(n)
    ]


def test_staircase_becomes_one_slanted_wall():
    walls = _staircase(10, 0.25, 0.04)  # ~9 degrees, 2.5 m long
    out, n = merge_staircases(walls, PRM)
    assert n == 1 and len(out) == 1
    w = out[0]
    assert w.fitted
    ang = math.degrees(math.atan2(w.p1[1] - w.p0[1], w.p1[0] - w.p0[0]))
    assert 8.0 < ang < 10.0
    assert abs(w.t - 0.30 * math.cos(math.radians(ang))) < 1e-6
    pieces, free = classify(out, PRM)
    assert not pieces and len(free) == 1  # stays slanted


def test_nearly_straight_chain_is_left_alone():
    walls = _staircase(6, 0.5, 0.01)  # ~1.1 degrees: noise, not a slanted wall
    out, n = merge_staircases(walls, PRM)
    assert n == 0 and len(out) == len(walls)


def test_two_pieces_are_not_a_staircase():
    out, n = merge_staircases(_staircase(2, 0.5, 0.05), PRM)
    assert n == 0


def test_staircase_may_span_a_door():
    walls = _staircase(2, 0.6, 0.04) + _staircase(2, 0.6, 0.04, x0=2.1)
    for i, w in enumerate(walls[2:], start=2):  # keep the slope going across the gap
        walls[i] = WallM((w.p0[0], w.p0[1] + 0.12), (w.p1[0], w.p1[1] + 0.12), w.t, w.kind)
    door = OpeningM(OpeningKind.DOOR, (1.25, 0.08), (2.05, 0.11))
    assert merge_staircases(walls, PRM)[1] == 0  # 0.9 m gap without an opening: no chain
    out, n = merge_staircases(walls, PRM, [door])
    assert n == 1 and len(out) == 1


def test_axis_walls_are_untouched():
    walls = [
        WallM((0, 0), (5, 0), 0.24, WallKind.UNKNOWN),
        WallM((0, 0), (0, 4), 0.24, WallKind.UNKNOWN),
    ]
    out, n = merge_staircases(walls, PRM)
    assert n == 0 and out == walls


def _room(i: int, x0: float, x1: float) -> Room:
    poly = [(x0, 0.0), (x1, 0.0), (x1, 4.0), (x0, 4.0)]
    return Room(id=i, polygon=poly, area_m2=(x1 - x0) * 4.0)


def _stamp(name: str, area: float | None) -> RoomStamp:
    return RoomStamp(name=name, area_m2=area, text=name, anchor=(0.0, 0.0))


def test_two_stamps_in_one_room_keep_both_names():
    rooms = [_room(0, 0.0, 8.0)]
    stamps = [(_stamp("Essen", 15.24), (6.0, 2.0)), (_stamp("Wohnen", 17.54), (2.0, 2.0))]
    issues: list[str] = []
    label_rooms(rooms, stamps, issues)
    assert rooms[0].name == "Wohnen / Essen"
    assert rooms[0].stamp_area_m2 == 32.78
    assert any("same room" in i for i in issues)


def test_one_stamp_per_room_unchanged():
    rooms = [_room(0, 0.0, 4.0), _room(1, 4.0, 8.0)]
    stamps = [(_stamp("Bad", 6.0), (2.0, 2.0)), (_stamp("Flur", None), (6.0, 2.0))]
    label_rooms(rooms, stamps, [])
    assert [r.name for r in rooms] == ["Bad", "Flur"]
    assert rooms[1].stamp_area_m2 is None
