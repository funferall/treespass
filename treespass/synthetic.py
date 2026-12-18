"""Synthetic forest plots with known trees, for scoring crown segmentation.

A plot is a list of trees (position, height, crown base, crown radius, evergreen or not) on gently rolling
ground. Points are simulated as an airborne leaf-off flight: vertical pulses at a set density; evergreen
crowns (cones) return from near their surface, leaf-off deciduous crowns (half-ellipsoids) let most of
each pulse through and return from scattered branches, and what gets through reaches the ground.

score() matches segments to the trees that reach the top of the canopy and reports how well crowns separate.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment

from .lidar import GROUND, HIGH, LOW, MEDIUM


def plot(size=120.0, density=450, evergreen=0.4, seed=0, understory=150):
    """Trees per hectare `density` in the canopy plus `understory` smaller trees per hectare."""
    rng = np.random.default_rng(seed)
    area = size * size / 1e4
    trees = []

    def add(n, hlo, hhi):
        k = 0
        tries = 0
        while k < n and tries < n * 200:
            tries += 1
            x, y = rng.uniform(0, size, 2)
            h = rng.uniform(hlo, hhi)
            ev = rng.random() < evergreen
            if ev:  # hemlock / pine: conical, long crown
                r = np.clip(0.11 * h + rng.normal(0.6, 0.4), 1.2, 5.0)
                cb = h * rng.uniform(0.25, 0.5)
            else:  # oak / maple / birch, forest-grown: high crown base
                r = np.clip(0.15 * h + rng.normal(1.0, 0.6), 1.5, 7.0)
                cb = h * rng.uniform(0.4, 0.6)
            # canopy trees keep their trunks apart: nearest same-layer trunk at least 0.8 x the larger radius
            if any(np.hypot(x - t["x"], y - t["y"]) < 0.8 * max(r, t["r"]) and t["layer"] == (hhi > 15)
                   for t in trees):
                continue
            trees.append(dict(x=x, y=y, h=h, cb=cb, r=r, evergreen=bool(ev), layer=hhi > 15))
            k += 1

    add(int(density * area), 14.0, 28.0)
    add(int(understory * area), 4.0, 12.0)
    for i, t in enumerate(trees):
        t["id"] = i + 1
    return trees


def ground(x, y):
    return 300.0 + 0.04 * x + 0.02 * y + 1.5 * np.sin(x / 23.0) * np.cos(y / 31.0)


def surface(t, d):
    """Height of the crown's outer surface at horizontal distance d (nan outside)."""
    u = d / t["r"]
    if t["evergreen"]:
        z = t["h"] - (t["h"] - t["cb"]) * u
    else:
        depth = t["h"] - t["cb"]
        z = t["cb"] + depth * np.sqrt(np.clip(1 - u * u, 0, 1))
    return np.where(u < 1, z, np.nan)


def bottom(t, d):
    u = d / t["r"]
    if t["evergreen"]:
        return np.where(u < 1, t["cb"], np.nan)
    return np.where(u < 1, t["cb"] + 0.15 * (t["h"] - t["cb"]) * (1 - np.sqrt(np.clip(1 - u * u, 0, 1))), np.nan)


def points(trees, size=120.0, ppm2=20.0, seed=1):
    """Simulated leaf-off returns as a point dict like lidar.read_las."""
    rng = np.random.default_rng(seed)
    n = int(size * size * ppm2)
    px, py = rng.uniform(0, size, n), rng.uniform(0, size, n)
    T = np.array([(t["x"], t["y"]) for t in trees])
    from scipy.spatial import cKDTree

    K = cKDTree(T)
    rmax = max(t["r"] for t in trees)
    X, Y, Z, C, RN, NR = [], [], [], [], [], []
    for i in range(n):
        hits = []
        for j in K.query_ball_point((px[i], py[i]), rmax):
            t = trees[j]
            d = np.hypot(px[i] - t["x"], py[i] - t["y"])
            if d >= t["r"]:
                continue
            top, bot = float(surface(t, d)), float(bottom(t, d))
            bot = min(bot, top)
            if t["evergreen"]:
                if rng.random() < 0.9:
                    hits.append((top + rng.normal(0, 0.2), 0.75))
                for _ in range(2):
                    z = rng.uniform(bot, top)
                    hits.append((z, 0.5))
            else:  # leaf-off: branches hit at about 0.12 per metre of crown crossed
                L = max(top - bot, 0.0)
                k = rng.poisson(0.12 * L + 0.05)
                for z in rng.uniform(bot, top, k):
                    hits.append((z, 0.35))
        hits.sort(key=lambda a: -a[0])
        g = ground(px[i], py[i])
        out, last, live = [], np.inf, 1.0
        for z, opac in hits:
            if len(out) >= 4 or live <= 0:
                break
            if last - z < 1.5:  # the sensor cannot split returns closer than about 1.5 m
                continue
            out.append(z)
            last = z
            live -= opac
        if len(out) < 4 and live > 0 and last > 1.5:
            out.append(-1.0)  # ground
        for k, z in enumerate(out):
            X.append(px[i])
            Y.append(py[i])
            if z < 0:
                Z.append(g + rng.normal(0, 0.05))
                C.append(GROUND)
            else:
                Z.append(g + z)
                C.append(HIGH if z > 5 else (MEDIUM if z > 2 else LOW))
            RN.append(k + 1)
            NR.append(len(out))
    P = dict(x=np.array(X), y=np.array(Y), z=np.array(Z), classification=np.array(C, np.uint8),
             return_number=np.array(RN, np.uint8), number_of_returns=np.array(NR, np.uint8))
    P["intensity"] = np.where(P["classification"] == GROUND, 900, 400).astype(np.uint16)
    return P


def truth_crowns(trees, g):
    """Grid of the id of the tree whose crown is topmost in each cell (0 = gap)."""
    xs = g.x0 + (np.arange(g.nx) + 0.5) * g.res
    ys = g.y1 - (np.arange(g.ny) + 0.5) * g.res
    X, Y = np.meshgrid(xs, ys)
    best = np.full(X.shape, -np.inf)
    lab = np.zeros(X.shape, int)
    for t in trees:
        x0, x1 = t["x"] - t["r"], t["x"] + t["r"]
        y0, y1 = t["y"] - t["r"], t["y"] + t["r"]
        m = (X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)
        if not m.any():
            continue
        d = np.hypot(X[m] - t["x"], Y[m] - t["y"])
        z = surface(t, d)
        upd = np.isfinite(z) & (z > best[m]) & (z > 2.0)
        bm, lm = best[m], lab[m]
        bm[upd], lm[upd] = z[upd], t["id"]
        best[m], lab[m] = bm, lm
    return lab


def score(trees, g, lab, core, visible_share=0.3):
    """Crown matching between truth crowns and segments (both as label grids on g), inside core.

    A truth tree counts when at least `visible_share` of its crown area is on top of the canopy.
    Pairs are matched one to one by largest overlap; a pair counts when their intersection over union
    is at least 0.3 (a standard bar for individual crown delineation).
    """
    T = truth_crowns(trees, g)
    xs = g.x0 + (np.arange(g.nx) + 0.5) * g.res
    ys = g.y1 - (np.arange(g.ny) + 0.5) * g.res
    X, Y = np.meshgrid(xs, ys)
    inside = (X >= core[0]) & (X < core[2]) & (Y >= core[1]) & (Y < core[3])
    by = {t["id"]: t for t in trees}
    tc = np.bincount(T.ravel(), minlength=len(trees) + 1)
    vis = [t["id"] for t in trees if tc[t["id"]] * g.res**2 >= visible_share * np.pi * t["r"] ** 2
           and core[0] <= t["x"] < core[2] and core[1] <= t["y"] < core[3]]
    segs = np.unique(lab[inside & (lab > 0)])
    # keep segments whose centroid is in the core
    sc = {}
    for s in segs:
        m = lab == s
        sc[s] = (X[m].mean(), Y[m].mean(), m.sum())
    segs = [s for s in segs if core[0] <= sc[s][0] < core[2] and core[1] <= sc[s][1] < core[3] and sc[s][2] * g.res**2 >= 2]
    if not vis or not segs:
        return dict(truth=len(vis), segments=len(segs))
    vi = {v: i for i, v in enumerate(vis)}
    si = {s: i for i, s in enumerate(segs)}
    inter = np.zeros((len(vis), len(segs)))
    both = (T > 0) & (lab > 0)
    for a, b in zip(T[both], lab[both]):
        if a in vi and b in si:
            inter[vi[a], si[b]] += 1
    ta = np.array([tc[v] for v in vis], float)
    sa = np.array([sc[s][2] for s in segs], float)
    iou = inter / (ta[:, None] + sa[None, :] - inter)
    r, c = linear_sum_assignment(-iou)
    ok = iou[r, c] >= 0.3
    matched = int(ok.sum())
    # merges: segments holding at least 30% of two or more truth crowns
    share_t = inter / ta[:, None]
    merges = int(((share_t >= 0.3).sum(0) >= 2).sum())
    # splits: truth crowns with two or more segments each holding at least 30% of the segment
    share_s = inter / sa[None, :]
    splits = int((((share_s >= 0.3) & (inter >= 4)).sum(1) >= 2).sum())
    ev = np.array([by[v]["evergreen"] for v in vis])
    hit = np.zeros(len(vis), bool)
    hit[r[ok]] = True
    return dict(truth=len(vis), segments=len(segs), matched=matched,
                recall=round(matched / len(vis), 3), precision=round(matched / len(segs), 3),
                f1=round(2 * matched / (len(vis) + len(segs)), 3),
                mean_iou=round(float(iou[r, c][ok].mean()), 3) if matched else 0.0,
                merged_segments=merges, split_crowns=splits,
                recall_evergreen=round(float(hit[ev].mean()), 3) if ev.any() else None,
                recall_deciduous=round(float(hit[~ev].mean()), 3) if (~ev).any() else None)
