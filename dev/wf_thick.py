def thick(pg, gt):
    def segs(g): return [(LineString([(g.node(w.start).x, g.node(w.start).y), (g.node(w.end).x, g.node(w.end).y)]), w.thickness_m) for w in g.walls]
    gs = segs(gt); out = []
    for l, t in segs(pg):
        c = [(gl.distance(l.centroid), tt) for gl, tt in gs if gl.distance(l.centroid) < 0.1]
        if c: out.append(t - min(c)[1])
    return out
