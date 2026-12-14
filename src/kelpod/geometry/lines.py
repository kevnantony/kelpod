"""Axis-parallel wall lines: snap angles, cluster coordinates, merge and bridge pieces, and
extend/trim wall ends to the perpendicular walls they meet.

Axis walls are kept as *pieces* on *lines*: a line is one shared coordinate (``y`` for horizontal,
``x`` for vertical walls), a piece is an interval along it. A piece end that meets a perpendicular
wall stores a reference to that wall's line, so when the dimension fit moves a line, every wall end
attached to it moves along and junctions stay closed.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

from kelpod.contracts import OpeningKind, Point, WallKind

from .params import STANDARD_THICKNESSES_M, GeometryParams


@dataclass
class WallM:
    """A wall in plan space before it is sorted into axis pieces or free walls."""

    p0: Point
    p1: Point
    t: float
    kind: WallKind
    fitted: bool = False
    """True if this wall was rebuilt from a staircase of axis pieces (see merge_staircases)."""


def merge_staircases(
    walls: list[WallM], prm: GeometryParams, openings: list[OpeningM] | None = None
) -> tuple[list[WallM], int]:
    """Rebuild slanted walls that the segmenter delivered as staircases of short axis pieces.

    Axis-only vectorisers turn a wall drawn a few degrees off the axes into a chain of short
    horizontal (or vertical) pieces, each shifted across the wall by a few pixels. Seen one by
    one, those pieces are stubs that the later steps drop, so the room behind the wall never
    closes. A chain of at least ``stair_min_pieces`` pieces that follow each other end to start,
    step across the wall in one direction and whose midpoints lie on a straight line is replaced
    by one straight wall along that line. A longer gap is allowed where a detected door or window
    sits in it. Returns the new wall list and the number of chains."""

    def opening_in_gap(orient: str, a0: float, a1: float, c0: float, c1: float) -> bool:
        for o in openings or ():
            mx, my = o.mid
            a, c = (mx, my) if orient == "h" else (my, mx)
            if a0 <= a <= a1 and abs(c - (c0 + c1) / 2) <= prm.stair_max_step_m + 0.1:
                return True
        return False

    out: list[WallM] = []
    used: set[int] = set()
    n_chains = 0
    for orient in ("h", "v"):
        cand = []
        for i, w in enumerate(walls):
            (x0, y0), (x1, y1) = w.p0, w.p1
            dx, dy = x1 - x0, y1 - y0
            if orient == "h" and abs(dy) <= 1e-6 and abs(dx) > 1e-6:
                cand.append((min(x0, x1), max(x0, x1), y0, w.t, i))
            elif orient == "v" and abs(dx) <= 1e-6 and abs(dy) > 1e-6:
                cand.append((min(y0, y1), max(y0, y1), x0, w.t, i))
        cand.sort()
        taken: set[int] = set()
        for k, first in enumerate(cand):
            if first[4] in taken or first[4] in used:
                continue
            chain = [first]
            sign = 0
            while True:
                last = chain[-1]
                best = None
                for q in cand[k + 1 :]:
                    if q[4] in taken or q[4] in used or q in chain:
                        continue
                    gap = q[0] - last[1]
                    if gap < -prm.stair_overlap_m:
                        continue
                    if gap > prm.stair_max_gap_m and not (
                        gap <= prm.max_bridge_m
                        and opening_in_gap(orient, last[1], q[0], last[2], q[2])
                    ):
                        continue
                    step = q[2] - last[2]
                    if abs(step) > prm.stair_max_step_m:
                        continue
                    if sign and step and (step > 0) != (sign > 0):
                        continue
                    if abs(q[3] - last[3]) > max(prm.stair_thickness_m, 0.5 * max(q[3], last[3])):
                        continue
                    if best is None or abs(gap) < abs(best[0] - last[1]):
                        best = q
                if best is None:
                    break
                step = best[2] - last[2]
                if step and not sign:
                    sign = 1 if step > 0 else -1
                chain.append(best)
            if len(chain) < prm.stair_min_pieces:
                continue
            # straight-line fit through the piece midpoints, weighted by piece length
            mids = [((a0 + a1) / 2, c, a1 - a0) for a0, a1, c, _, _ in chain]
            sw = sum(m[2] for m in mids)
            ma = sum(m[0] * m[2] for m in mids) / sw
            mc = sum(m[1] * m[2] for m in mids) / sw
            saa = sum(m[2] * (m[0] - ma) ** 2 for m in mids)
            if saa <= 1e-9:
                continue
            slope = sum(m[2] * (m[0] - ma) * (m[1] - mc) for m in mids) / saa
            ang = math.degrees(math.atan(abs(slope)))
            resid = max(abs(mc + slope * (m[0] - ma) - m[1]) for m in mids)
            span = chain[-1][1] - chain[0][0]
            if (
                ang < prm.stair_min_deg
                or resid > prm.stair_max_resid_m
                or span < prm.stair_min_len_m
            ):
                continue
            a_start, a_end = chain[0][0], chain[-1][1]
            c_start, c_end = mc + slope * (a_start - ma), mc + slope * (a_end - ma)
            ts = sorted(c[3] for c in chain)
            t = ts[len(ts) // 2] * math.cos(math.atan(abs(slope)))
            if orient == "h":
                p0, p1 = (a_start, c_start), (a_end, c_end)
            else:
                p0, p1 = (c_start, a_start), (c_end, a_end)
            kind = walls[chain[0][4]].kind
            out.append(WallM(p0, p1, t, kind, fitted=True))
            for c in chain:
                taken.add(c[4])
            n_chains += 1
        used |= taken
    out += [w for i, w in enumerate(walls) if i not in used]
    return out, n_chains


@dataclass
class Line:
    orient: str  # "h": coord is y; "v": coord is x
    coord: float


@dataclass
class Piece:
    orient: str
    c: float
    a: float
    b: float
    t: float
    kind: WallKind
    line: int = -1
    ref_a: int | None = None
    ref_b: int | None = None
    virtual: bool = False
    """Stands in for a detected opening; only kept if it joins a real wall piece."""
    a_open: bool = False
    b_open: bool = False
    """The end is an opening edge (the stub beside it may be lost: snap more generously)."""

    @property
    def length(self) -> float:
        return self.b - self.a


@dataclass
class OpeningM:
    kind: OpeningKind
    p0: Point
    p1: Point
    synthetic: bool = False

    @property
    def mid(self) -> Point:
        return ((self.p0[0] + self.p1[0]) / 2, (self.p0[1] + self.p1[1]) / 2)

    @property
    def width(self) -> float:
        return math.hypot(self.p1[0] - self.p0[0], self.p1[1] - self.p0[1])


def snap_thickness(t: float, prm: GeometryParams) -> float:
    best = min(STANDARD_THICKNESSES_M, key=lambda s: abs(s - t))
    tol = max(prm.thickness_snap_m, prm.thickness_snap_rel * t)
    return best if abs(best - t) <= tol else round(t, 3)


def classify(walls: list[WallM], prm: GeometryParams) -> tuple[list[Piece], list[WallM]]:
    """Split walls into axis-parallel pieces and free (diagonal / odd-angle) walls."""
    pieces: list[Piece] = []
    free: list[WallM] = []
    for w in walls:
        (x0, y0), (x1, y1) = w.p0, w.p1
        dx, dy = x1 - x0, y1 - y0
        length = math.hypot(dx, dy)
        if length < 1e-6:
            continue
        ang = math.degrees(math.atan2(dy, dx)) % 180.0
        # short pieces have noisy angles: also accept a small absolute deviation across the wall
        tol_abs = max(prm.snap_abs_m, 0.5 * w.t)
        snap = prm.snap_short_deg if length < prm.short_piece_m else prm.snap_deg
        if w.fitted:
            # a rebuilt slanted wall is slanted on purpose: keep it unless it is nearly straight
            snap = min(snap, prm.stair_keep_deg)
            tol_abs = 0.0
        if min(ang, 180.0 - ang) <= snap or (abs(dy) <= tol_abs and abs(dx) > abs(dy)):
            pieces.append(Piece("h", (y0 + y1) / 2, min(x0, x1), max(x0, x1), w.t, w.kind))
        elif abs(ang - 90.0) <= snap or (abs(dx) <= tol_abs and abs(dy) > abs(dx)):
            pieces.append(Piece("v", (x0 + x1) / 2, min(y0, y1), max(y0, y1), w.t, w.kind))
        else:
            for target in (45.0, 135.0):
                if abs(ang - target) <= prm.diag_deg:
                    mx, my = (x0 + x1) / 2, (y0 + y1) / 2
                    r = math.radians(target)
                    hx, hy = math.cos(r) * length / 2, math.sin(r) * length / 2
                    w = WallM((mx - hx, my - hy), (mx + hx, my + hy), w.t, w.kind)
                    break
            free.append(w)
    return pieces, free


def cluster_lines(pieces: list[Piece], prm: GeometryParams) -> list[Line]:
    """Give parallel pieces with (almost) the same coordinate one shared, length-weighted
    coordinate."""
    lines: list[Line] = []
    for orient in ("h", "v"):
        ps = sorted((p for p in pieces if p.orient == orient), key=lambda p: p.c)
        groups: list[list[Piece]] = []
        for p in ps:
            g = groups[-1] if groups else None
            # two distinct parallel walls are at least half their thicknesses apart, so pieces
            # closer than a share of the thinner thickness belong to one wall
            tol = (
                max(prm.line_tol_m, prm.line_tol_rel * min(p.t, min(q.t for q in g))) if g else 0.0
            )
            if g and p.c - g[-1].c <= tol and p.c - g[0].c <= 2 * tol:
                g.append(p)
            else:
                groups.append([p])
        for g in groups:
            wsum = sum(max(p.length, 1e-6) for p in g)
            coord = sum(p.c * max(p.length, 1e-6) for p in g) / wsum
            lid = len(lines)
            lines.append(Line(orient, coord))
            for p in g:
                p.line = lid
                p.c = coord
    return lines


def _compatible(p: Piece, q: Piece, prm: GeometryParams) -> bool:
    return p.virtual or q.virtual or abs(p.t - q.t) <= prm.thickness_compat_m


def _absorb(cur: Piece, p: Piece) -> None:
    if p.b > cur.b:
        cur.b_open = p.virtual or p.b_open
    if p.virtual:
        pass
    elif cur.virtual:
        cur.t, cur.kind, cur.virtual, cur.a_open = p.t, p.kind, False, True
    else:
        la, lb = max(cur.length, 1e-6), max(p.length, 1e-6)
        cur.t = (cur.t * la + p.t * lb) / (la + lb)
        if lb > la:
            cur.kind = p.kind
    cur.b = max(cur.b, p.b)


def _opening_pieces(
    openings: list[OpeningM], by_line: dict[int, list[Piece]], lines: list[Line], prm
) -> list[Piece]:
    """Each opening becomes a virtual piece on the wall line it sits on, so a wall continues
    through its doors and windows even where the short wall stub beside an opening was lost."""
    out = []
    for o in openings:
        (x0, y0), (x1, y1) = o.p0, o.p1
        if abs(x1 - x0) >= abs(y1 - y0):
            orient, perp, oa, ob = "h", (y0 + y1) / 2, min(x0, x1), max(x0, x1)
        else:
            orient, perp, oa, ob = "v", (x0 + x1) / 2, min(y0, y1), max(y0, y1)
        if ob - oa < prm.min_opening_width_m:
            continue
        best, best_d = None, math.inf
        for lid, ps in by_line.items():
            if lines[lid].orient != orient:
                continue
            d = abs(lines[lid].coord - perp)
            for p in ps:
                near = p.a - prm.small_gap_m <= ob and oa <= p.b + prm.small_gap_m
                if near and d <= max(0.25, 0.75 * p.t) and d < best_d:
                    best, best_d = p, d
        if best is not None:
            out.append(
                Piece(orient, best.c, oa, ob, best.t, best.kind, line=best.line, virtual=True)
            )
    return out


def _merge_line(ps: list[Piece], prm: GeometryParams) -> list[Piece]:
    ps = sorted(ps, key=lambda p: p.a)
    out = [ps[0]]
    for p in ps[1:]:
        cur = out[-1]
        gap_ok = prm.small_gap_m if (cur.virtual or p.virtual) else prm.merge_gap_m
        if p.a - cur.b > gap_ok:
            out.append(p)
        elif _compatible(cur, p, prm):
            _absorb(cur, p)
        elif p.b <= cur.b:
            continue  # an incompatible piece inside another one: noise
        else:
            m = (cur.b + p.a) / 2
            cur.b, p.a = m, m
            out.append(p)
    return out


def end_tol(p: Piece, q: Piece, prm: GeometryParams) -> float:
    return max(prm.end_tol_min_m, prm.end_tol_factor * max(p.t, q.t))


def junction_at(
    p: Piece, e: float, pieces: list[Piece], prm: GeometryParams, extra: float = 0.0
) -> Piece | None:
    """The nearest perpendicular piece that the end ``e`` of ``p`` should meet, if any."""
    best, best_d = None, math.inf
    for q in pieces:
        if q.orient == p.orient or q.length < q.t:
            continue  # blobs shorter than their thickness have no reliable direction
        tol = end_tol(p, q, prm) + extra
        d = abs(q.c - e)
        if d <= tol and q.a - tol <= p.c <= q.b + tol and d < best_d:
            best, best_d = q, d
    return best


def _covering_opening(
    line: Line, lo: float, hi: float, t: float, openings: list[OpeningM]
) -> OpeningM | None:
    gap = hi - lo
    for o in openings:
        (x0, y0), (x1, y1) = o.p0, o.p1
        if line.orient == "h":
            along, perp, d_al, d_pp = (x0, x1), (y0 + y1) / 2, abs(x1 - x0), abs(y1 - y0)
        else:
            along, perp, d_al, d_pp = (y0, y1), (x0 + x1) / 2, abs(y1 - y0), abs(x1 - x0)
        if d_pp > d_al and d_al > 1e-6:
            continue  # opening runs across this line
        if abs(perp - line.coord) > max(0.25, 0.75 * t):
            continue
        oa, ob = min(along), max(along)
        if ob - oa < 1e-6:
            if lo - 0.05 <= oa <= hi + 0.05:
                return o
            continue
        overlap = min(ob, hi) - max(oa, lo)
        if overlap >= 0.5 * min(gap, ob - oa):
            return o
    return None


def _walled_alongside(
    lid: int, line: Line, lo: float, hi: float, t: float, flat: list[Piece], lines: list[Line]
) -> bool:
    """True if a parallel wall on a neighbouring line, whose body touches this line's body,
    spans at least 80 % of the gap (lo, hi). Bridging such a gap would only duplicate that wall
    (e.g. a thick chimney block next to a thin partition with a door: bridging would stretch the
    block along the whole partition)."""
    if hi - lo <= 1e-6:
        return False
    spans: dict[int, list[float]] = {}
    for q in flat:
        if q.line == lid or q.orient != line.orient:
            continue
        if abs(lines[q.line].coord - line.coord) > 0.5 * (t + q.t) + 0.02:
            continue
        a, b = max(q.a, lo), min(q.b, hi)
        if b <= a and not (q.a <= hi and q.b >= lo):
            continue
        s = spans.setdefault(q.line, [q.a, q.b])
        s[0], s[1] = min(s[0], q.a), max(s[1], q.b)
    for a, b in spans.values():
        if min(b, hi) - max(a, lo) >= 0.8 * (hi - lo):
            return True
    return False


def merge_and_bridge(
    pieces: list[Piece],
    lines: list[Line],
    openings: list[OpeningM],
    prm: GeometryParams,
    issues: list[str],
) -> tuple[list[Piece], list[OpeningM]]:
    """Merge collinear pieces on each line, then bridge gaps that are openings or dropouts."""
    by_line: dict[int, list[Piece]] = defaultdict(list)
    for p in pieces:
        by_line[p.line].append(p)
    for v in _opening_pieces(openings, by_line, lines, prm):
        by_line[v.line].append(v)
    merged = {lid: _merge_line(ps, prm) for lid, ps in by_line.items()}
    merged = {lid: [p for p in ps if not p.virtual] for lid, ps in merged.items()}
    merged = {lid: ps for lid, ps in merged.items() if ps}
    flat = [p for ps in merged.values() for p in ps]

    synthetic: list[OpeningM] = []
    n_free_bridges = 0
    out: list[Piece] = []
    for lid, ps in merged.items():
        line = lines[lid]
        res = [ps[0]]
        for p in ps[1:]:
            cur = res[-1]
            lo, hi = cur.b, p.a
            gap = hi - lo
            if gap > prm.max_bridge_m:
                res.append(p)
                continue
            if _walled_alongside(lid, line, lo, hi, max(cur.t, p.t), flat, lines):
                res.append(p)  # a parallel wall right next to it already closes the gap
                continue
            covered = _covering_opening(line, lo, hi, max(cur.t, p.t), openings) is not None
            ja, jb = junction_at(cur, lo, flat, prm), junction_at(p, hi, flat, prm)
            free_ends = ja is None and jb is None
            # both ends meet the same cross wall: the wall runs on through a junction
            crossing = ja is not None and jb is not None and ja.line == jb.line and gap <= 0.8
            if covered or crossing or gap <= prm.small_gap_m:
                pass
            elif not free_ends:
                res.append(p)  # e.g. a corridor between two walls that end at cross walls
                continue
            else:
                n_free_bridges += 1
                if line.orient == "h":
                    a, b = (lo, line.coord), (hi, line.coord)
                else:
                    a, b = (line.coord, lo), (line.coord, hi)
                synthetic.append(OpeningM(OpeningKind.UNKNOWN, a, b, synthetic=True))
            if _compatible(cur, p, prm):
                _absorb(cur, p)
            elif covered and gap > prm.small_gap_m:
                # a doorway between two wall blocks of different thickness: fill it with its own
                # piece (the thinner thickness) instead of stretching both blocks to the middle,
                # so that the opening lies on one wall and is not cut at the split
                res.append(
                    Piece(
                        line.orient,
                        line.coord,
                        lo,
                        hi,
                        min(cur.t, p.t),
                        cur.kind if cur.t <= p.t else p.kind,
                        line=lid,
                    )
                )
                res.append(p)
            else:
                m = (lo + hi) / 2
                cur.b, p.a = m, m
                res.append(p)
        out.extend(res)
    if n_free_bridges:
        issues.append(
            f"Closed {n_free_bridges} gap(s) in walls where no door or window was detected; "
            "they were added as openings of unknown type. Please check them."
        )
    for p in out:
        p.t = snap_thickness(p.t, prm)
    return out, synthetic


def drop_reveal_lines(
    pieces: list[Piece], openings: list[OpeningM], prm: GeometryParams
) -> tuple[list[Piece], int]:
    """Drop thin "walls" that are only the frame line of a doorway in front of a thick wall.

    A piece at most ``reveal_max_t_m`` thick, parallel to a wall at least ``exterior_min_t_m``
    thick whose face is at most ``reveal_gap_m`` away, overlapped along at least 80 % of its
    length by that wall, and with a door on or next to it, is the drawn door frame or reveal of
    an opening through the thick wall, not a wall of its own."""
    drop = set()
    doors = [o for o in openings if o.kind == OpeningKind.DOOR]
    for i, p in enumerate(pieces):
        if p.t > prm.reveal_max_t_m or p.b - p.a <= 1e-6:
            continue
        has_door = False
        for o in doors:
            mx, my = o.mid
            a, c = (mx, my) if p.orient == "h" else (my, mx)
            if p.a - 0.3 <= a <= p.b + 0.3 and abs(c - p.c) <= prm.reveal_gap_m + 0.1:
                has_door = True
                break
        if not has_door:
            continue
        for q in pieces:
            if q is p or q.orient != p.orient or q.t < prm.exterior_min_t_m:
                continue
            face_gap = abs(q.c - p.c) - q.t / 2 - p.t / 2
            if face_gap > prm.reveal_gap_m:
                continue
            if min(p.b, q.b) - max(p.a, q.a) >= 0.8 * (p.b - p.a):
                drop.add(i)
                break
    return [p for i, p in enumerate(pieces) if i not in drop], len(drop)


def snap_ends(pieces: list[Piece], prm: GeometryParams) -> list[Piece]:
    """Extend or trim each piece end to the nearest perpendicular wall it should meet."""
    updates = []
    for p in pieces:
        qa = junction_at(p, p.a, pieces, prm, prm.small_gap_m if p.a_open else 0.0)
        qb = junction_at(p, p.b, pieces, prm, prm.small_gap_m if p.b_open else 0.0)
        updates.append((qa, qb))
    out = []
    for p, (qa, qb) in zip(pieces, updates, strict=True):
        if qa is not None:
            p.a, p.ref_a = qa.c, qa.line
        if qb is not None:
            p.b, p.ref_b = qb.c, qb.line
        if p.b - p.a > 1e-6:
            out.append(p)
    return out
