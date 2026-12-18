"""Ground, canopy height and one segment per tree.

Vegetation points are ASPRS medium (4) and high (5) vegetation. Low vegetation (3) is handled by `low`:
  "none"  - left out (shrubs, hedges, grass tufts never reach a tree);
  "under" - kept only where medium or high vegetation stands higher in the same 1 m column, so returns
            from trunks and low limbs under a crown count while open shrub beds do not;
  "all"   - every class-3 point (mainly for comparison).
"""

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.segmentation import watershed

from .lidar import GROUND, HIGH, LOW, MEDIUM

R = 0.5  # grid cell, metres


class Grid:
    def __init__(self, box, res=R):
        self.x0, self.y0, self.x1, self.y1 = box
        self.res = res
        self.nx = int(np.ceil((self.x1 - self.x0) / res))
        self.ny = int(np.ceil((self.y1 - self.y0) / res))

    def rc(self, x, y):
        c = np.clip(((x - self.x0) / self.res).astype(int), 0, self.nx - 1)
        r = np.clip(((self.y1 - y) / self.res).astype(int), 0, self.ny - 1)
        return r, c

    def xy(self, r, c):
        return self.x0 + (c + 0.5) * self.res, self.y1 - (r + 0.5) * self.res


def dtm(P, g):
    """Lowest ground return per cell; cells more than 1 m below the local median (pits, light wells,
    stray low returns) dropped; gaps filled from the nearest cell; 5x5 mean."""
    m = P["classification"] == GROUND
    r, c = g.rc(P["x"][m], P["y"][m])
    z = np.full(g.ny * g.nx, np.inf)
    np.minimum.at(z, r * g.nx + c, P["z"][m])
    z = z.reshape(g.ny, g.nx)
    have = np.isfinite(z)
    if not have.any():
        raise ValueError("No ground (class 2) points in the box")
    _, (ri, ci) = ndi.distance_transform_edt(~have, return_indices=True)
    med = ndi.median_filter(z[ri, ci], size=9)
    have &= z > med - 1.0
    _, (ri, ci) = ndi.distance_transform_edt(~have, return_indices=True)
    return ndi.uniform_filter(z[ri, ci], 5)


def vegetation(P, g, ground, low="under"):
    """Mask of tree points and their height above ground."""
    cls = P["classification"]
    r, c = g.rc(P["x"], P["y"])
    hag = P["z"] - ground[r, c]
    tree = np.isin(cls, (MEDIUM, HIGH)) & (hag > 0.5)
    lowm = (cls == LOW) & (hag > 0.5)
    if low == "all":
        tree |= lowm
    elif low == "under":
        # 1 m columns: highest medium/high return
        f = int(round(1.0 / g.res))
        cr, cc = r // f, c // f
        ncol = (g.nx + f - 1) // f
        top = np.full(((g.ny + f - 1) // f) * ncol, -np.inf)
        np.maximum.at(top, cr[tree] * ncol + cc[tree], hag[tree])
        under = top[cr * ncol + cc] > hag + 0.5
        tree |= lowm & under
    elif low != "none":
        raise ValueError("low must be none, under or all")
    return tree, hag


# tree-top search: radius = clip(TOP_A + TOP_B * height, TOP_LO, TOP_HI) metres; CHM smoothing sigma in cells
TOP = dict(a=1.0, b=0.10, lo=1.5, hi=4.0, sigma=1.0)


def chm(P, g, tree, hag):
    r, c = g.rc(P["x"][tree], P["y"][tree])
    h = np.zeros(g.ny * g.nx)
    np.maximum.at(h, r * g.nx + c, np.clip(hag[tree], 0, 60))
    h = ndi.grey_closing(h.reshape(g.ny, g.nx), size=3)  # pit filling
    return h, ndi.gaussian_filter(h, TOP["sigma"])


def tops(chs, g, min_h=3.0):
    """Local maxima with a search radius that grows with height (taller trees have wider crowns)."""
    from skimage.feature import peak_local_max

    pk = peak_local_max(chs, min_distance=2, threshold_abs=min_h, exclude_border=False)
    if len(pk) == 0:
        return pk
    h = chs[pk[:, 0], pk[:, 1]]
    rad = np.clip(TOP["a"] + TOP["b"] * h, TOP["lo"], TOP["hi"]) / g.res  # cells; about the crown radius of an urban tree that tall
    T = cKDTree(pk)
    keep = np.ones(len(pk), bool)
    order = np.argsort(-h)
    for i in order:
        if not keep[i]:
            continue
        for j in T.query_ball_point(pk[i], rad[i]):
            if j != i and h[j] <= h[i]:
                keep[j] = False
    return pk[keep]


def segment(P, box, low="under", seeds=None, min_h=3.0):
    """Returns (ground, chm, labels, tree mask, hag, markers) where markers is a list of dicts.

    seeds: optional (N, 2) array of known trunk positions (e.g. a town inventory, in the working CRS).
    Each seed is snapped to the highest smoothed canopy cell within 1.5 m; extra local maxima more than
    3 m from every seed are added so untracked trees do not get swallowed by inventory crowns.
    """
    g = Grid(box)
    ground = dtm(P, g)
    tree, hag = vegetation(P, g, ground, low)
    h, chs = chm(P, g, tree, hag)
    markers = []
    if seeds is not None and len(seeds):
        win = int(1.5 / g.res)
        for k, (x, y) in enumerate(seeds):
            if not (g.x0 <= x < g.x1 and g.y0 <= y < g.y1):
                continue
            r, c = g.rc(np.array([x]), np.array([y]))
            r, c = int(r[0]), int(c[0])
            a, b = max(r - win, 0), max(c - win, 0)
            sub = chs[a : r + win + 1, b : c + win + 1]
            i = np.unravel_index(np.argmax(sub), sub.shape)
            rr, cc = a + i[0], b + i[1]
            if chs[rr, cc] >= 2.0:
                markers.append(dict(r=rr, c=cc, seed=k))
    pk = tops(chs, g, min_h)
    if len(pk):
        if markers:
            S = cKDTree([(m["r"], m["c"]) for m in markers])
            d, _ = S.query(pk)
            pk = pk[d > 3.0 / g.res]
        markers += [dict(r=int(r), c=int(c), seed=-1) for r, c in pk]
    mk = np.zeros(chs.shape, int)
    for i, m in enumerate(markers):
        if mk[m["r"], m["c"]] == 0:
            mk[m["r"], m["c"]] = i + 1
    mask = chs >= 2.0
    lab = watershed(-chs, mk, mask=mask)
    return g, ground, h, lab, tree, hag, markers


def tree_points(P, g, lab, tree, hag):
    """Group tree points by segment label. Returns (order, starts, labels) for slicing per tree."""
    r, c = g.rc(P["x"], P["y"])
    L = np.where(tree, lab[r, c], 0)
    idx = np.where(L > 0)[0]
    o = idx[np.argsort(L[idx], kind="stable")]
    labs, starts = np.unique(L[o], return_index=True)
    return o, np.r_[starts, len(o)], labs
