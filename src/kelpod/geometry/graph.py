"""Wall segments (metres) -> node/wall graph, rooms, openings and stamp labels."""

from __future__ import annotations

import math
from dataclasses import dataclass

import networkx as nx
import numpy as np
from shapely.geometry import Point as SPoint
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

from kelpod.contracts import Node, Opening, OpeningKind, Point, Room, RoomStamp, Wall, WallKind

from .lines import OpeningM
from .params import GeometryParams


@dataclass
class Seg:
    p0: Point
    p1: Point
    t: float
    kind: WallKind

    @property
    def length(self) -> float:
        return math.hypot(self.p1[0] - self.p0[0], self.p1[1] - self.p0[1])


def _cross(a, b) -> float:
    return a[0] * b[1] - a[1] * b[0]


def _lerp(a: float, b: float, t: float) -> float:
    """Exact at the ends and for constant coordinates (keeps axis walls exactly axis-parallel)."""
    if a == b or t == 0.0:
        return a
    if t == 1.0:
        return b
    return a + t * (b - a)


def snap_free(free: list[Seg], fixed: list[Seg], tol: float) -> list[Seg]:
    """Snap ends of non-axis walls to nearby wall ends, else onto nearby walls."""
    out = []
    ends = [p for s in fixed for p in (s.p0, s.p1)]
    for f in free:
        new = []
        for p in (f.p0, f.p1):
            best, best_d = p, tol
            for q in ends:
                d = math.hypot(q[0] - p[0], q[1] - p[1])
                if d < best_d:
                    best, best_d = q, d
            if best is p:
                for s in fixed:
                    r = (s.p1[0] - s.p0[0], s.p1[1] - s.p0[1])
                    L2 = r[0] ** 2 + r[1] ** 2
                    if L2 < 1e-12:
                        continue
                    u = ((p[0] - s.p0[0]) * r[0] + (p[1] - s.p0[1]) * r[1]) / L2
                    if 0 <= u <= 1:
                        q = (s.p0[0] + u * r[0], s.p0[1] + u * r[1])
                        d = math.hypot(q[0] - p[0], q[1] - p[1])
                        if d < best_d:
                            best, best_d = q, d
            new.append(best)
            ends.append(best)
        out.append(Seg(new[0], new[1], f.t, f.kind))
    return out


def node_segments(segs: list[Seg], eps: float) -> list[Seg]:
    """Split segments at T-junctions and crossings (planar noding)."""
    splits: list[list[tuple[float, Point]]] = [[] for _ in segs]
    for i, s in enumerate(segs):
        p, r = s.p0, (s.p1[0] - s.p0[0], s.p1[1] - s.p0[1])
        Lr = math.hypot(*r)
        if Lr < 1e-9:
            continue
        for j in range(i + 1, len(segs)):
            o = segs[j]
            q = o.p0
            sv = (o.p1[0] - q[0], o.p1[1] - q[1])
            Ls = math.hypot(*sv)
            if Ls < 1e-9:
                continue
            den = _cross(r, sv)
            if abs(den) < 1e-12 * Lr * Ls:
                continue  # parallel: collinear pieces only touch at shared ends
            qp = (q[0] - p[0], q[1] - p[1])
            t = _cross(qp, sv) / den
            u = _cross(qp, r) / den
            et, eu = eps / Lr, eps / Ls
            if not (-et <= t <= 1 + et and -eu <= u <= 1 + eu):
                continue
            # exact point for axis-on-axis junctions, else interpolated on segment i
            if r[1] == 0 and sv[0] == 0:
                x = (q[0], p[1])
            elif r[0] == 0 and sv[1] == 0:
                x = (p[0], q[1])
            else:
                x = (_lerp(p[0], s.p1[0], t), _lerp(p[1], s.p1[1], t))
            if et < t < 1 - et:
                splits[i].append((t, x))
            if eu < u < 1 - eu:
                splits[j].append((u, x))
    out = []
    for s, ts in zip(segs, splits, strict=True):
        pts = [s.p0, *(x for _, x in sorted(ts)), s.p1]
        for a, b in zip(pts[:-1], pts[1:], strict=True):
            if a != b:
                out.append(Seg(a, b, s.t, s.kind))
    return out


def close_free_ends(segs: list[Seg], prm: GeometryParams) -> tuple[list[Seg], int]:
    """Join all dangling wall ends (see :func:`closure_candidates`). Returns new segments (not yet
    noded) and the count."""
    new = list(segs)
    cands = closure_candidates(segs, prm)
    for i, seg, _ in cands:
        new[i] = seg
    return new, len(cands)


def _enclosed_area(segs: list[Seg], prm: GeometryParams) -> float:
    gb = GraphBuilder(node_segments(segs, eps=prm.node_tol_m / 2), prm)
    nodes, walls = gb.finish()
    return sum(r.area_m2 for r in find_rooms(nodes, walls, prm)[0])


def _rooms_with_stamps(segs: list[Seg], prm: GeometryParams, stamps: list[Point]) -> int:
    """Number of closed rooms that contain at least one room stamp."""
    from shapely.geometry import Point as SPoint
    from shapely.geometry import Polygon

    gb = GraphBuilder(node_segments(segs, eps=prm.node_tol_m / 2), prm)
    nodes, walls = gb.finish()
    rooms = find_rooms(nodes, walls, prm)[0]
    polys = [Polygon(r.polygon) for r in rooms if len(r.polygon) >= 3]
    return sum(1 for poly in polys if any(poly.contains(SPoint(p)) for p in stamps))


def close_open_rooms(
    segs: list[Seg], prm: GeometryParams, stamps: list[Point] | None = None
) -> tuple[list[Seg], int]:
    """Like :func:`close_free_ends`, but a closure longer than ``close_free_m`` is kept only if
    it is needed to close a room ring (the enclosed room area drops by more than
    ``min_room_area_m2`` when it is left out; merely splitting a closed room does not count), so
    partitions that really end freely stay free. Exception: a closure up to ``stamp_split_m``
    that separates room stamps (two named rooms that would otherwise share one room) is kept,
    because the stamps show that a wall belongs there."""
    cands = closure_candidates(segs, prm)
    if not cands:
        return list(segs), 0
    keep = [True] * len(cands)

    def build() -> list[Seg]:
        out = list(segs)
        for k, (i, seg, _) in zip(keep, cands, strict=True):
            if k:
                out[i] = seg
        return out

    best = _enclosed_area(build(), prm)
    for k in sorted(range(len(cands)), key=lambda k: -cands[k][2]):  # longest first
        if cands[k][2] <= prm.close_free_m:
            continue
        keep[k] = False
        a = _enclosed_area(build(), prm)
        if a > best - prm.min_room_area_m2:
            if stamps and cands[k][2] <= prm.stamp_split_m:
                without = _rooms_with_stamps(build(), prm, stamps)
                keep[k] = True
                if _rooms_with_stamps(build(), prm, stamps) > without:
                    continue  # it separates named rooms: keep it
                keep[k] = False
            best = min(best, a)  # not needed
        else:
            keep[k] = True
    return build(), sum(keep)


def closure_candidates(segs: list[Seg], prm: GeometryParams) -> list[tuple[int, Seg, float]]:
    """(segment index, replacement segment, closure length) for every dangling wall end that can
    join the nearest wall or wall end within ``close_node_m``, else be extended along its own
    direction to the first wall within ``close_ray_m``."""
    tol = max(prm.node_tol_m, 1e-3)
    ends: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for i, s in enumerate(segs):
        for k, p in enumerate((s.p0, s.p1)):
            ends.setdefault((round(p[0] / tol), round(p[1] / tol)), []).append((i, k))
    free = [v[0] for v in ends.values() if len(v) == 1 and segs[v[0][0]].length > 1e-6]
    new = list(segs)
    out: list[tuple[int, Seg, float]] = []
    for i, k in free:
        s = new[i]
        n_pt, o_pt = (s.p0, s.p1) if k == 0 else (s.p1, s.p0)
        L = s.length
        u = ((n_pt[0] - o_pt[0]) / L, (n_pt[1] - o_pt[1]) / L)
        best: tuple[float, Point] | None = None
        for j, o in enumerate(new):
            if j == i:
                continue
            q0, q1 = o.p0, o.p1
            sv = (q1[0] - q0[0], q1[1] - q0[1])
            Ls = math.hypot(*sv)
            if Ls < 1e-9:
                continue
            # nearest point of the other wall (for wall ends and walls within close_node_m)
            w = ((n_pt[0] - q0[0]) * sv[0] + (n_pt[1] - q0[1]) * sv[1]) / (Ls * Ls)
            w = min(1.0, max(0.0, w))
            c = (q0[0] + w * sv[0], q0[1] + w * sv[1])
            d = math.dist(c, n_pt)
            if d <= prm.close_node_m:
                for e in (q0, q1):  # prefer a wall end
                    if math.dist(e, n_pt) <= prm.close_node_m and math.dist(e, n_pt) <= d + 0.15:
                        c, d = e, math.dist(e, n_pt)
                        break
                # the wall must not bend: the join lies (nearly) in the wall's own direction
                lateral = abs(_cross(u, (c[0] - n_pt[0], c[1] - n_pt[1])))
                ahead = (c[0] - n_pt[0]) * u[0] + (c[1] - n_pt[1]) * u[1]
                if (
                    lateral <= max(0.05, 0.3 * abs(ahead))
                    and ahead >= -0.05
                    and (best is None or d < best[0])
                ):
                    best = (d, c)
                    continue
                if d < 1e-9:
                    continue
                # otherwise fall through to the ray test below
            den = _cross(u, sv)
            if abs(den) < 1e-9 * Ls:
                # collinear wall ahead: join its nearer end
                for e in (q0, q1):
                    t = (e[0] - n_pt[0]) * u[0] + (e[1] - n_pt[1]) * u[1]
                    off = abs(_cross(u, (e[0] - n_pt[0], e[1] - n_pt[1])))
                    if 0 < t <= prm.close_ray_m and off < 0.1 and (best is None or t < best[0]):
                        best = (t, e)
                continue
            qp = (q0[0] - n_pt[0], q0[1] - n_pt[1])
            t = _cross(qp, sv) / den
            uu = _cross(qp, u) / den
            eps = 0.05 / Ls
            if 0 < t <= prm.close_ray_m and -eps <= uu <= 1 + eps and (best is None or t < best[0]):
                best = (t, (n_pt[0] + t * u[0], n_pt[1] + t * u[1]))
        if best is None:
            continue
        d, c = best
        out.append((i, Seg(c, s.p1, s.t, s.kind) if k == 0 else Seg(s.p0, c, s.t, s.kind), d))
    return out


class GraphBuilder:
    """Mutable node/wall graph with merge, spur and component clean-up."""

    def __init__(self, segs: list[Seg], prm: GeometryParams):
        self.prm = prm
        self.pts: list[Point] = []
        self.walls: dict[int, tuple[int, int, float, WallKind]] = {}
        seen: dict[tuple[int, int], int] = {}
        for s in segs:
            a, b = self._node(s.p0), self._node(s.p1)
            if a == b:
                continue
            key = (min(a, b), max(a, b))
            if key in seen:
                wid = seen[key]
                _, _, t, k = self.walls[wid]
                if s.t > t:
                    self.walls[wid] = (*key, s.t, s.kind)
                continue
            wid = len(seen)
            seen[key] = wid
            self.walls[wid] = (a, b, s.t, s.kind)

    def _node(self, p: Point) -> int:
        tol = self.prm.node_tol_m
        for i, q in enumerate(self.pts):
            if abs(q[0] - p[0]) <= tol and abs(q[1] - p[1]) <= tol:
                return i
        self.pts.append((float(p[0]), float(p[1])))
        return len(self.pts) - 1

    def length(self, wid: int) -> float:
        a, b, _, _ = self.walls[wid]
        return math.dist(self.pts[a], self.pts[b])

    def graph(self) -> nx.MultiGraph:
        g = nx.MultiGraph()
        for wid, (a, b, _, _) in self.walls.items():
            g.add_edge(a, b, key=wid)
        return g

    def remove_spurs(self) -> int:
        """Drop short dangling stubs hanging off junctions (overshoots, hatching remnants)."""
        removed = 0
        while True:
            deg: dict[int, int] = {}
            for a, b, _, _ in self.walls.values():
                deg[a] = deg.get(a, 0) + 1
                deg[b] = deg.get(b, 0) + 1
            victims = [
                wid
                for wid, (a, b, _, _) in self.walls.items()
                if self.length(wid) < self.prm.spur_len_m
                and ((deg[a] == 1 and deg[b] >= 3) or (deg[b] == 1 and deg[a] >= 3))
            ]
            if not victims:
                return removed
            for wid in victims:
                del self.walls[wid]
            removed += len(victims)

    def prune_components(self) -> tuple[int, float]:
        """Drop small loose wall groups without a closed loop (text, dimension lines, noise)."""
        g = self.graph()
        comps = []
        for nodes in nx.connected_components(g):
            sub = g.subgraph(nodes)
            wids = [k for _, _, k in sub.edges(keys=True)]
            total = sum(self.length(w) for w in wids)
            comps.append((wids, total, sub.number_of_edges() >= sub.number_of_nodes()))
        if not comps:
            return 0, 0.0
        biggest = max(c[1] for c in comps)
        n, dropped = 0, 0.0
        for wids, total, cyclic in comps:
            if total == biggest or cyclic:
                continue
            if total < self.prm.min_component_share * biggest or total < 1.0:
                for w in wids:
                    del self.walls[w]
                n += len(wids)
                dropped += total
        return n, dropped

    def merge_collinear(self) -> None:
        """Re-join walls split at nodes that no longer have a branch (degree 2, straight)."""
        changed = True
        while changed:
            changed = False
            inc: dict[int, list[int]] = {}
            for wid, (a, b, _, _) in self.walls.items():
                inc.setdefault(a, []).append(wid)
                inc.setdefault(b, []).append(wid)
            for n, ws in inc.items():
                if len(ws) != 2 or ws[0] == ws[1]:
                    continue
                (a1, b1, t1, k1), (a2, b2, t2, k2) = self.walls[ws[0]], self.walls[ws[1]]
                if abs(t1 - t2) > 1e-6 or k1 != k2:
                    continue
                o1 = b1 if a1 == n else a1
                o2 = b2 if a2 == n else a2
                if o1 == o2:
                    continue
                v1 = np.subtract(self.pts[o1], self.pts[n])
                v2 = np.subtract(self.pts[o2], self.pts[n])
                n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
                if n1 < 1e-9 or n2 < 1e-9 or np.dot(v1, v2) / (n1 * n2) > -0.9999:
                    continue
                del self.walls[ws[1]]
                self.walls[ws[0]] = (o1, o2, t1, k1)
                changed = True
                break

    def finish(self) -> tuple[list[Node], list[Wall]]:
        used = sorted({n for a, b, _, _ in self.walls.values() for n in (a, b)})
        remap = {old: new for new, old in enumerate(used)}
        nodes = [Node(id=remap[o], x=self.pts[o][0], y=self.pts[o][1]) for o in used]
        walls = [
            Wall(id=i, start=remap[a], end=remap[b], thickness_m=round(t, 4), kind=k)
            for i, (a, b, t, k) in enumerate(self.walls.values())
        ]
        return nodes, walls


# ------------------------------------------------------------------------------------------------
# Rooms
# ------------------------------------------------------------------------------------------------


def wall_polygons(nodes: list[Node], walls: list[Wall]) -> list[Polygon]:
    """Wall bodies; ends at junctions extend by half the thickest other wall there so that
    L-corners and T-junctions close without poking into rooms."""
    pos = {n.id: (n.x, n.y) for n in nodes}
    at: dict[int, list[Wall]] = {}
    for w in walls:
        at.setdefault(w.start, []).append(w)
        at.setdefault(w.end, []).append(w)
    polys = []
    for w in walls:
        p0, p1 = np.array(pos[w.start]), np.array(pos[w.end])
        d = p1 - p0
        L = float(np.linalg.norm(d))
        if L < 1e-9:
            continue
        u = d / L
        nrm = np.array([-u[1], u[0]]) * (w.thickness_m / 2)
        e0 = max((o.thickness_m for o in at[w.start] if o.id != w.id), default=0.0) / 2
        e1 = max((o.thickness_m for o in at[w.end] if o.id != w.id), default=0.0) / 2
        a, b = p0 - u * e0, p1 + u * e1
        polys.append(Polygon([a + nrm, b + nrm, b - nrm, a - nrm]))
    # non-axis junctions: fill the wedge with a disc
    for nid, ws in at.items():
        if len(ws) < 2:
            continue
        diag = False
        for w in ws:
            dx = pos[w.end][0] - pos[w.start][0]
            dy = pos[w.end][1] - pos[w.start][1]
            if min(abs(dx), abs(dy)) > 1e-6:
                diag = True
        if diag:
            r = max(w.thickness_m for w in ws) / 2
            polys.append(SPoint(pos[nid]).buffer(r, quad_segs=8))
    return polys


def find_rooms(nodes: list[Node], walls: list[Wall], prm: GeometryParams) -> tuple[list[Room], int]:
    """Rooms = holes in the union of wall bodies (inner faces), counter-clockwise."""
    polys = wall_polygons(nodes, walls)
    if not polys:
        return [], 0
    union = unary_union(polys)
    geoms = list(getattr(union, "geoms", [union]))
    rooms: list[Room] = []
    n_small = 0
    for g in geoms:
        if not isinstance(g, Polygon):
            continue
        for ring in g.interiors:
            hole = Polygon(ring).simplify(1e-4)
            if not hole.is_valid:
                hole = hole.buffer(0)
            if not isinstance(hole, Polygon) or hole.area < prm.min_room_area_m2:
                n_small += 1
                continue
            hole = orient(hole, sign=1.0)
            coords = [(round(x, 6), round(y, 6)) for x, y in list(hole.exterior.coords)[:-1]]
            rooms.append(Room(id=len(rooms), polygon=coords, area_m2=round(hole.area, 4)))
    return rooms, n_small


def drop_exterior_appendages(
    nodes: list[Node], walls: list[Wall], rooms: list[Room], prm: GeometryParams
) -> tuple[list[Node], list[Wall], list[Room], list[float]]:
    """Remove small unnamed "rooms" outside the building's thick outer walls (an entrance
    landing, a porch drawn with its own outline) and the walls that only bound them.

    The outer shell is the union of all walls at least ``exterior_min_t_m`` thick and of all
    named rooms, with holes filled. An unnamed room up to ``appendage_max_m2`` that lies mostly
    outside that shell is not part of the storey. Unnamed rooms inside the shell (a room whose
    stamp OCR missed) are never touched. Returns the kept nodes, walls, rooms and the areas of
    the dropped rooms."""
    from shapely.geometry import LineString

    pos = {n.id: (n.x, n.y) for n in nodes}
    bodies = {
        w.id: LineString([pos[w.start], pos[w.end]]).buffer(w.thickness_m / 2, cap_style=3)
        for w in walls
        if pos[w.start] != pos[w.end]
    }
    thick = [
        bodies[w.id] for w in walls if w.id in bodies and w.thickness_m >= prm.exterior_min_t_m
    ]
    named = [Polygon(r.polygon) for r in rooms if r.name]
    if not thick or not named:
        return nodes, walls, rooms, []
    u = unary_union([*thick, *named])
    parts = [u] if u.geom_type == "Polygon" else list(getattr(u, "geoms", []))
    shell = unary_union([Polygon(g.exterior) for g in parts if g.geom_type == "Polygon"])
    drop, keep = [], []
    for r in rooms:
        poly = Polygon(r.polygon)
        if (
            r.name is None
            and r.area_m2 <= prm.appendage_max_m2
            and poly.intersection(shell).area < 0.5 * poly.area
        ):
            drop.append(r)
        else:
            keep.append(r)
    if not drop:
        return nodes, walls, rooms, []
    tol = 0.03
    dropped = [Polygon(r.polygon).buffer(tol) for r in drop]
    kept = [Polygon(r.polygon).buffer(tol) for r in keep]
    out_walls = []
    for w in walls:
        body = bodies.get(w.id)
        if (
            body is not None
            and any(body.intersects(d) for d in dropped)
            and not any(body.intersects(k) for k in kept)
        ):
            continue
        out_walls.append(w)
    used = {w.start for w in out_walls} | {w.end for w in out_walls}
    out_nodes = [n for n in nodes if n.id in used]
    for i, r in enumerate(keep):
        r.id = i
    return out_nodes, out_walls, keep, [r.area_m2 for r in drop]


def room_levels(rooms: list[Room], texts: list[tuple[str, Point]]) -> None:
    """Set each room's clear height and floor level from ``Raumhöhe= 2,33m`` / ``+1,27 OKFF``
    texts written inside it (first match per room; rooms without such text stay ``None``)."""
    from kelpod.ocr.parse import parse_floor_level, parse_room_height

    polys = [Polygon(r.polygon) for r in rooms]
    for text, p in texts:
        h, lvl = parse_room_height(text), parse_floor_level(text)
        if h is None and lvl is None:
            continue
        sp = SPoint(p)
        i = next((k for k, poly in enumerate(polys) if poly.contains(sp)), None)
        if i is None:
            continue
        if h is not None and rooms[i].height_m is None:
            rooms[i].height_m = h
        if lvl is not None and rooms[i].floor_m is None:
            rooms[i].floor_m = lvl
    # a room without a level mark shares the floor level of a neighbouring room (across one
    # wall) that has one, if both state the same clear height (same part of the building,
    # e.g. two rooms of a raised extension where only one carries the "+1,27 OKFF" mark)
    near = [p.buffer(0.6) for p in polys]
    changed = True
    while changed:
        changed = False
        for i, r in enumerate(rooms):
            if r.floor_m is not None or r.height_m is None:
                continue
            for j, o in enumerate(rooms):
                if (
                    j != i
                    and o.floor_m is not None
                    and o.height_m is not None
                    and abs(o.height_m - r.height_m) < 0.005
                    and near[i].intersects(polys[j])
                ):
                    r.floor_m = o.floor_m
                    changed = True
                    break


def label_rooms(
    rooms: list[Room], stamps: list[tuple[RoomStamp, Point]], issues: list[str]
) -> None:
    polys = [Polygon(r.polygon) for r in rooms]
    chosen: dict[int, tuple[float, RoomStamp]] = {}
    others: dict[int, list[tuple[RoomStamp, Point]]] = {}
    lost = []
    for st, p in stamps:
        sp = SPoint(p)
        hit = next((i for i, poly in enumerate(polys) if poly.contains(sp)), None)
        if hit is None:
            lost.append(st.name)
            continue
        others.setdefault(hit, []).append((st, p))
        d = polys[hit].representative_point().distance(sp)
        score = d - st.confidence  # prefer confident, central stamps
        if hit in chosen:
            issues.append(
                f"Room stamps '{chosen[hit][1].name}' and '{st.name}' fall into the same room; "
                "a wall between them may be missing."
            )
            if score >= chosen[hit][0]:
                continue
        chosen[hit] = (score, st)
    for i, (_, st) in chosen.items():
        rooms[i].name = st.name
        rooms[i].stamp_area_m2 = st.area_m2
        # several differently named stamps in one room (open plan, e.g. Wohnen and Essen with
        # only a beam between them): keep all names, left to right, and add up their areas
        group = sorted(others[i], key=lambda sp: (sp[1][0], -sp[1][1]))
        names = list(dict.fromkeys(g.name for g, _ in group))
        if len(names) > 1:
            rooms[i].name = " / ".join(names)
            areas = [g.area_m2 for g, _ in group]
            rooms[i].stamp_area_m2 = (
                round(sum(areas), 2) if all(a is not None for a in areas) else None
            )
    if lost:
        issues.append(
            f"{len(lost)} room stamp(s) lie outside every closed room ({', '.join(lost[:5])}); "
            "those rooms are probably not closed."
        )


# ------------------------------------------------------------------------------------------------
# Openings
# ------------------------------------------------------------------------------------------------


def attach_openings(
    openings: list[OpeningM],
    nodes: list[Node],
    walls: list[Wall],
    sills: list[tuple[float, Point]],
    prm: GeometryParams,
    issues: list[str],
) -> list[Opening]:
    pos = {n.id: np.array((n.x, n.y)) for n in nodes}
    placed: list[Opening] = []
    spans: dict[int, list[tuple[float, float]]] = {}
    unplaced = 0
    for o in openings:
        mid = np.array(o.mid)
        dvec = np.subtract(o.p1, o.p0)
        dl = float(np.linalg.norm(dvec))
        best, best_d = None, math.inf
        for w in walls:
            a, b = pos[w.start], pos[w.end]
            L = float(np.linalg.norm(b - a))
            if L < 1e-9:
                continue
            u = (b - a) / L
            if dl > 1e-6 and abs(float(np.dot(dvec / dl, u))) < math.cos(math.radians(15)):
                continue
            s = float(np.dot(mid - a, u))
            dist = abs(float(_cross(u, mid - a)))
            if -0.05 <= s <= L + 0.05 and dist <= max(0.6 * w.thickness_m, 0.2) and dist < best_d:
                best, best_d = (w, a, u, L), dist
        if best is None:
            unplaced += 1
            continue
        w, a, u, L = best
        s0 = float(np.dot(np.asarray(o.p0) - a, u))
        s1 = float(np.dot(np.asarray(o.p1) - a, u))
        lo, hi = max(0.0, min(s0, s1)), min(L, max(s0, s1))
        if hi - lo < prm.min_opening_width_m:
            unplaced += 1
            continue
        if any(min(hi, b2) - max(lo, a2) > 0.5 * (hi - lo) for a2, b2 in spans.get(w.id, [])):
            continue  # duplicate of an opening already placed
        spans.setdefault(w.id, []).append((lo, hi))
        if o.kind == OpeningKind.DOOR:
            sill, height = 0.0, prm.door_height_m
        elif o.kind == OpeningKind.WINDOW:
            sill, height = prm.window_sill_m, prm.window_height_m
        else:
            sill, height = None, None
        placed.append(
            Opening(
                id=len(placed),
                kind=o.kind,
                wall_id=w.id,
                offset_m=round(lo, 4),
                width_m=round(hi - lo, 4),
                sill_m=sill,
                height_m=height,
            )
        )
    _apply_sills(placed, nodes, walls, sills, prm)
    if unplaced:
        issues.append(f"{unplaced} detected opening(s) could not be placed on any wall.")
    return placed


def opening_center(o: Opening, pos: dict[int, np.ndarray], walls: dict[int, Wall]) -> np.ndarray:
    w = walls[o.wall_id]
    a, b = pos[w.start], pos[w.end]
    u = (b - a) / max(float(np.linalg.norm(b - a)), 1e-9)
    return a + u * (o.offset_m + o.width_m / 2)


def _apply_sills(placed, nodes, walls, sills, prm) -> None:
    """Each BRH label sets the sill of the nearest window; the head height stays at the default
    (sill 0.90 + 1.385 = 2.285 m), so the window height follows the sill."""
    if not sills:
        return
    pos = {n.id: np.array((n.x, n.y)) for n in nodes}
    wmap = {w.id: w for w in walls}
    windows = [o for o in placed if o.kind == OpeningKind.WINDOW]
    if not windows:
        return
    centres = [opening_center(o, pos, wmap) for o in windows]
    best: dict[int, tuple[float, float]] = {}
    for value, p in sills:
        ds = [float(np.linalg.norm(c - np.asarray(p))) for c in centres]
        i = int(np.argmin(ds))
        if ds[i] <= prm.brh_radius_m and (i not in best or ds[i] < best[i][0]):
            best[i] = (ds[i], value)
    head = prm.window_sill_m + prm.window_height_m
    for i, (_, value) in best.items():
        windows[i].sill_m = round(value, 4)
        windows[i].height_m = round(max(head - value, 0.3), 4)
