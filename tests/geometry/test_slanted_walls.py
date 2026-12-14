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


# --- doorway bridging, door frames, exterior appendages, room levels ------------------------

from kelpod.contracts import Node, Wall  # noqa: E402
from kelpod.geometry.graph import drop_exterior_appendages, room_levels  # noqa: E402
from kelpod.geometry.lines import Line, Piece, drop_reveal_lines, merge_and_bridge  # noqa: E402


def _piece(orient, c, a, b, t, line):
    return Piece(orient, c, a, b, t, WallKind.UNKNOWN, line=line)


def test_gap_beside_a_parallel_wall_is_not_bridged():
    # thin partition with a door (line 0) and two thick blocks on a neighbouring line (line 1)
    lines = [Line("v", 0.0), Line("v", 0.10)]
    pieces = [
        _piece("v", 0.0, 0.0, 1.0, 0.24, 0),
        _piece("v", 0.0, 1.8, 2.4, 0.24, 0),
        _piece("v", 0.10, 0.0, 0.3, 0.45, 1),
        _piece("v", 0.10, 2.0, 2.4, 0.62, 1),
    ]
    door = OpeningM(OpeningKind.DOOR, (0.0, 1.0), (0.0, 1.8))
    out, _ = merge_and_bridge(pieces, lines, [door], PRM, [])
    thick = sorted((p.a, p.b) for p in out if p.line == 1)
    assert thick == [(0.0, 0.3), (2.0, 2.4)]  # the thick blocks are not stretched


def test_doorway_between_blocks_of_different_thickness_gets_its_own_piece():
    # front door: the detected door sits in the middle of a wide doorway between two blocks
    lines = [Line("v", 0.0)]
    pieces = [_piece("v", 0.0, 0.0, 1.0, 0.76, 0), _piece("v", 0.0, 2.4, 3.0, 0.49, 0)]
    door = OpeningM(OpeningKind.DOOR, (0.0, 1.35), (0.0, 2.05))
    out, _ = merge_and_bridge(pieces, lines, [door], PRM, [])
    # the whole door lies on one wall piece (before, both blocks met at 1.7 and cut it)
    assert any(p.a <= 1.35 and p.b >= 2.05 for p in out)


def test_door_frame_line_in_front_of_thick_wall_is_dropped():
    pieces = [
        _piece("v", 0.0, 0.0, 3.0, 0.49, 0),  # thick outer wall
        _piece("v", -0.40, 0.9, 1.6, 0.076, 1),  # frame line 16 cm in front of its face
        _piece("v", -3.0, 0.0, 3.0, 0.10, 2),  # an ordinary thin partition far away
    ]
    door = OpeningM(OpeningKind.DOOR, (-0.40, 0.9), (-0.40, 1.6))
    out, n = drop_reveal_lines(pieces, [door], PRM)
    assert n == 1 and [p.line for p in out] == [0, 2]
    assert drop_reveal_lines(pieces, [], PRM)[1] == 0  # no door there: kept


def _wall(i, a, b, t):
    return Wall(id=i, start=a, end=b, thickness_m=t)


def test_small_unnamed_area_outside_the_outer_walls_is_dropped():
    nodes = [
        Node(id=i, x=x, y=y)
        for i, (x, y) in enumerate(
            [(0, 0), (6, 0), (6, 5), (0, 5), (7.5, 1.5), (7.5, 3.5), (6, 1.5), (6, 3.5)]
        )
    ]
    walls = [
        _wall(0, 0, 1, 0.49),
        _wall(1, 1, 6, 0.49),
        _wall(2, 6, 7, 0.49),
        _wall(3, 7, 2, 0.49),
        _wall(4, 2, 3, 0.49),
        _wall(5, 3, 0, 0.49),
        _wall(6, 6, 4, 0.12),
        _wall(7, 4, 5, 0.12),
        _wall(8, 5, 7, 0.12),  # landing outline
    ]
    house = Room(
        id=0,
        polygon=[(0.25, 0.25), (5.75, 0.25), (5.75, 4.75), (0.25, 4.75)],
        area_m2=24.75,
        name="Flur",
    )
    landing = Room(
        id=1, polygon=[(6.25, 1.56), (7.44, 1.56), (7.44, 3.44), (6.25, 3.44)], area_m2=2.24
    )
    inner = Room(id=2, polygon=[(1, 1), (2, 1), (2, 2), (1, 2)], area_m2=1.0)  # stamp missed
    n2, w2, r2, dropped = drop_exterior_appendages(nodes, walls, [house, landing, inner], PRM)
    assert dropped == [2.24]
    assert {r.name for r in r2} == {"Flur", None} and len(r2) == 2  # the inner room stays
    assert {w.id for w in w2} == {0, 1, 2, 3, 4, 5}


def test_room_levels_from_plan_text_and_neighbour():
    a = Room(id=0, polygon=[(0, 0), (4, 0), (4, 3), (0, 3)], area_m2=12.0, name="Zimmer 2")
    b = Room(id=1, polygon=[(0, 3.3), (4, 3.3), (4, 5), (0, 5)], area_m2=6.8, name="Zimmer 3")
    c = Room(id=2, polygon=[(4.3, 0), (8, 0), (8, 5), (4.3, 5)], area_m2=18.5, name="Flur")
    room_levels(
        [a, b, c],
        [
            ("Raumhöhe= 2,33m", (2, 1)),
            ("+1 27 OKFF", (2, 2)),
            ("Raumhohe=2 33m", (2, 4)),
            ("Raumhöhe= 2,84m", (6, 2)),
            ("±000OKFF", (6, 3)),
        ],
    )
    assert (a.floor_m, a.height_m) == (1.27, 2.33)
    assert (b.floor_m, b.height_m) == (1.27, 2.33)  # same height as its neighbour: same level
    assert (c.floor_m, c.height_m) == (0.0, 2.84)
