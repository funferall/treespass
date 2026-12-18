"""Static tree assets, one per species type and season, grown procedurally by space colonization.

Each asset is built in a unit box: trunk base at the origin, height 1, crown diameter 1, z up.
At export each tree is one instance of its type's asset, scaled to its measured crown diameter
and height, turned to a random heading. The measured crown shells (LOD2) carry the exact shape;
these assets only make the scene read as trees of the right kind and colour.
"""

import json
import os

import numpy as np
from scipy.spatial import cKDTree

from . import gltf
from .species import CBH_BINS, FALLBACK, FOREST, TYPES

SEASONS = ("summer", "autumn", "winter", "spring")


def _ellipsoid(t):
    return np.sqrt(np.clip(1 - (2 * t - 1) ** 2, 0, 1))


SHAPES = {
    # radius (fraction of half the crown width) at height t in the crown, t = 0 at crown base, 1 at top
    "round": lambda t: np.sqrt(np.clip(1 - (2 * t - 1) ** 2, 0, 1)) ** 0.8,
    "spreading": lambda t: np.clip(1.15 * np.sqrt(np.clip(1 - ((t - 0.4) / 0.6) ** 2, 0, 1)), 0, 1)
    * np.clip(t * 4 + 0.5, 0, 1),
    "vase": lambda t: np.clip((0.25 + 0.85 * t ** 0.8) * np.sqrt(np.clip(1 - t ** 5, 0, 1)), 0, 1),
    "oval": lambda t: _ellipsoid(t),
    "upright": lambda t: _ellipsoid(t) ** 1.2,
    "pyramid": lambda t: np.clip(1.15 * (1 - t) ** 0.85 * np.clip(t * 6, 0, 1), 0, 1),
    "cone": lambda t: np.clip((1 - t) ** 1.05 * np.clip(t * 8 + 0.2, 0, 1), 0, 1),
    "column": lambda t: np.clip((1 - t ** 2.2) ** 0.7, 0, 1),
    "open": lambda t: _ellipsoid(t) ** 0.6,
    # old forest white pine: tiers of near-level limbs and a flattened, uneven top
    "tiered": lambda t: np.clip((0.6 + 0.4 * np.abs(np.sin(t * 3.0 * np.pi + 0.4))) * (0.75 + 0.25 * t) * np.sqrt(np.clip(1 - t ** 6, 0, 1))
                                * np.clip(t * 5 + 0.3, 0, 1), 0, 1),
    "spire": lambda t: np.clip((1 - t) ** 1.25 * np.clip(t * 10 + 0.4, 0, 1), 0, 1),
}

# Per type: crown shape, crown base (fraction of height), width/height of the grown model,
# attractor count, foliage blob size, bark colour, foliage colours by season (sRGB, None = bare),
# whether the type keeps its foliage in winter, and branch habit (tropism up, step).
SPEC = {
    "maple": dict(shape="round", cbh=0.30, width=0.75, n=900, blob=0.055, bark=(0.36, 0.33, 0.30),
                  summer=(0.23, 0.41, 0.15), autumn=(0.86, 0.27, 0.10), spring=(0.55, 0.62, 0.25)),
    "oak": dict(shape="spreading", cbh=0.28, width=0.95, n=900, blob=0.06, bark=(0.32, 0.28, 0.24),
                summer=(0.20, 0.34, 0.13), autumn=(0.56, 0.34, 0.15), spring=(0.50, 0.58, 0.24), crook=0.35),
    "locust": dict(shape="open", cbh=0.38, width=0.80, n=550, blob=0.05, bark=(0.29, 0.26, 0.23),
                   summer=(0.46, 0.60, 0.22), autumn=(0.88, 0.78, 0.22), spring=(0.62, 0.70, 0.30), sparse=0.55),
    "elm": dict(shape="vase", cbh=0.35, width=0.85, n=850, blob=0.055, bark=(0.36, 0.33, 0.30),
                summer=(0.27, 0.44, 0.17), autumn=(0.76, 0.63, 0.20), spring=(0.55, 0.64, 0.26), up=0.35),
    "linden": dict(shape="pyramid", cbh=0.22, width=0.65, n=950, blob=0.06, bark=(0.38, 0.35, 0.31),
                   summer=(0.29, 0.47, 0.17), autumn=(0.82, 0.72, 0.26), spring=(0.56, 0.65, 0.27)),
    "plane": dict(shape="round", cbh=0.30, width=0.85, n=850, blob=0.065, bark=(0.72, 0.68, 0.56),
                  bark2=(0.50, 0.52, 0.42), summer=(0.31, 0.46, 0.19), autumn=(0.62, 0.46, 0.21),
                  spring=(0.55, 0.62, 0.27)),
    "pear": dict(shape="upright", cbh=0.22, width=0.55, n=900, blob=0.05, bark=(0.30, 0.27, 0.25),
                 summer=(0.18, 0.38, 0.17), autumn=(0.58, 0.13, 0.17), spring=(0.96, 0.96, 0.92), up=0.3),
    "cherry": dict(shape="vase", cbh=0.30, width=0.90, n=750, blob=0.055, bark=(0.42, 0.25, 0.22),
                   summer=(0.24, 0.39, 0.16), autumn=(0.86, 0.46, 0.16), spring=(0.97, 0.72, 0.82)),
    "ginkgo": dict(shape="pyramid", cbh=0.25, width=0.55, n=650, blob=0.05, bark=(0.40, 0.37, 0.33),
                   summer=(0.45, 0.60, 0.25), autumn=(0.98, 0.83, 0.16), spring=(0.60, 0.70, 0.32), sparse=0.7, up=0.3),
    "birch": dict(shape="upright", cbh=0.30, width=0.50, n=700, blob=0.045, bark=(0.93, 0.91, 0.86),
                  bark2=(0.15, 0.14, 0.13), summer=(0.42, 0.58, 0.22), autumn=(0.92, 0.80, 0.26),
                  spring=(0.62, 0.72, 0.32), sparse=0.75),
    "pine": dict(shape="cone", cbh=0.25, width=0.55, n=900, blob=0.06, bark=(0.43, 0.29, 0.20),
                 summer=(0.13, 0.27, 0.14), evergreen=True, whorls=True),
    "arborvitae": dict(shape="column", cbh=0.05, width=0.35, n=1000, blob=0.09, bark=(0.45, 0.30, 0.22),
                       summer=(0.16, 0.32, 0.13), winter=(0.30, 0.31, 0.15), evergreen=True, dense=True),
    FALLBACK: dict(shape="oval", cbh=0.30, width=0.70, n=850, blob=0.055, bark=(0.36, 0.33, 0.30),
                   summer=(0.30, 0.45, 0.20), autumn=(0.62, 0.50, 0.22), spring=(0.55, 0.63, 0.28)),
}


# Forest forms (Massachusetts woods). Forest-grown trees self-prune, so crowns sit on long clear trunks and are
# narrower than open-grown ones; the crown base comes from the measured tree (CBH_BINS variants), not from here.
FOREST_SPEC = {
    "white_pine": dict(shape="tiered", cbh=0.4, width=0.80, n=950, blob=0.06, bark=(0.33, 0.28, 0.25),
                       summer=(0.20, 0.36, 0.24), winter=(0.19, 0.33, 0.22), evergreen=True, whorls=True, up=-0.05,
                       sparse=0.7, crook=0.2),
    "hemlock": dict(shape="cone", cbh=0.3, width=0.55, n=1000, blob=0.07, bark=(0.38, 0.27, 0.22),
                    summer=(0.10, 0.22, 0.12), evergreen=True, whorls=True, dense=True, up=0.0),
    "spruce_fir": dict(shape="spire", cbh=0.3, width=0.32, n=1100, blob=0.075, bark=(0.36, 0.30, 0.26),
                       summer=(0.12, 0.25, 0.18), evergreen=True, whorls=True, dense=True, up=0.0),
    "forest_oak": dict(shape="spreading", cbh=0.45, width=0.80, n=850, blob=0.06, bark=(0.30, 0.28, 0.26),
                       summer=(0.20, 0.33, 0.13), autumn=(0.55, 0.30, 0.13), spring=(0.52, 0.58, 0.26), crook=0.35),
    "forest_maple": dict(shape="oval", cbh=0.45, width=0.65, n=850, blob=0.055, bark=(0.40, 0.38, 0.35),
                         summer=(0.24, 0.42, 0.16), autumn=(0.88, 0.30, 0.10), spring=(0.62, 0.40, 0.30)),
    "forest_birch": dict(shape="upright", cbh=0.45, width=0.45, n=650, blob=0.045, bark=(0.60, 0.57, 0.52),
                         bark2=(0.85, 0.83, 0.78), summer=(0.38, 0.55, 0.21), autumn=(0.90, 0.78, 0.22),
                         spring=(0.60, 0.70, 0.32), sparse=0.75, up=0.3),
}


def spec_of(key):
    """Asset spec for a type key: an urban type ("maple"), or a forest form with its crown-base variant
    ("hemlock~1" = second crown-base bin)."""
    if key in SPEC:
        return SPEC[key]
    base, _, i = str(key).partition("~")
    if base in FOREST_SPEC:
        spec = dict(FOREST_SPEC[base])
        if i:
            spec["cbh"] = CBH_BINS[FOREST[base][1]][int(i)]
        return spec
    return SPEC[FALLBACK]


def all_keys():
    """Every asset key in a fixed order (so seeds stay stable)."""
    return list(TYPES) + [FALLBACK] + [f"{b}~{i}" for b in FOREST for i in range(3)]


def keys_in(trees):
    present = {t.get("type") or FALLBACK for t in trees}
    return [k for k in all_keys() if k in present]


def seed_of(key, seed=2026):
    keys = all_keys()
    return seed + (keys.index(key) if key in keys else 0)


def season_colour(spec, season):
    if spec.get("evergreen"):
        return spec.get(season) or spec["summer"]
    if season == "winter":
        return None
    return spec[season]


def grow(spec, seed=0, step=0.04, max_nodes=900):
    """Space colonization inside the type's crown envelope. Returns (pos[n,3], parent[n], radius[n])."""
    rng = np.random.default_rng(seed)
    w, cbh = spec["width"], spec["cbh"]
    f = SHAPES[spec["shape"]]
    # attractors: rejection-sample the envelope (a solid of revolution around z)
    A = []
    while sum(len(a) for a in A) < spec["n"]:
        p = rng.uniform([-w / 2, -w / 2, cbh], [w / 2, w / 2, 1.0], (4000, 3))
        t = (p[:, 2] - cbh) / (1 - cbh)
        r = np.hypot(p[:, 0], p[:, 1]) / (w / 2)
        jitter = 1 + 0.12 * rng.standard_normal(len(p))
        A.append(p[r <= f(t) * jitter])
    A = np.concatenate(A)[: spec["n"]]
    di, dk = 0.22, 0.045
    up = np.array([0, 0, spec.get("up", 0.15)])
    pos = [np.zeros(3)]
    par = [-1]
    z = 0.0
    lean = rng.normal(0, 0.01, 2)
    trunk_top = cbh * (0.75 if not spec.get("evergreen") else 0.95)
    while z < trunk_top:
        z += step
        pos.append(np.array([lean[0] * z, lean[1] * z, z]))
        par.append(len(pos) - 2)
    if spec.get("whorls"):  # conifer: a leader to the top, whorled side branches grow from it
        while z < 0.97:
            z += step
            pos.append(np.array([lean[0] * z, lean[1] * z, z]))
            par.append(len(pos) - 2)
    crook = spec.get("crook", 0.0)
    for it in range(300):
        P = np.array(pos)
        if not len(A) or len(pos) >= max_nodes:
            break
        d, j = cKDTree(P).query(A, distance_upper_bound=di)
        ok = np.isfinite(d)
        if not ok.any():
            break
        grown = 0
        for node in np.unique(j[ok]):
            v = A[ok & (j == node)] - P[node]
            v = (v / np.linalg.norm(v, axis=1, keepdims=True)).sum(0)
            v = v / np.linalg.norm(v) + up + crook * rng.normal(0, 0.25, 3)
            v /= np.linalg.norm(v)
            q = P[node] + step * v
            if np.min(np.linalg.norm(P - q, axis=1)) < step * 0.3:
                continue
            pos.append(q)
            par.append(int(node))
            grown += 1
        P = np.array(pos)
        dd, _ = cKDTree(P).query(A)
        A = A[dd > dk]
        if not grown:
            break
    P = np.array(pos)
    par = np.array(par)
    # pipe model radii, children always come after their parent
    p_exp, twig = 2.4, 0.004
    acc = np.zeros(len(P))
    rad = np.zeros(len(P))
    for i in range(len(P) - 1, -1, -1):
        rad[i] = max(twig, acc[i] ** (1 / p_exp)) if acc[i] > 0 else twig
        if par[i] >= 0:
            acc[par[i]] += rad[i] ** p_exp
    rad *= 0.035 / rad[0] if rad[0] > 0 else 1
    rad = np.maximum(rad, 0.003)
    # normalise crown width to 1 (the instance scale sets the measured width)
    P[:, :2] /= w
    return P, par, rad


def _tube(a, b, ra, rb, sides):
    ax = b - a
    L = np.linalg.norm(ax)
    if L < 1e-9:
        return None
    ax = ax / L
    ref = np.array([0, 0, 1.0]) if abs(ax[2]) < 0.9 else np.array([1.0, 0, 0])
    u = np.cross(ax, ref)
    u /= np.linalg.norm(u)
    v = np.cross(ax, u)
    ang = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    ring = np.outer(np.cos(ang), u) + np.outer(np.sin(ang), v)
    pos = np.vstack([a + ra * ring, b + rb * ring])
    nrm = np.vstack([ring, ring])
    k = np.arange(sides)
    k1 = (k + 1) % sides
    idx = np.column_stack([k, k1, k + sides, k1, k1 + sides, k + sides]).reshape(-1)
    return pos, nrm, idx


def _ico():
    t = (1 + 5 ** 0.5) / 2
    V = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t],
                  [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    F = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4],
                  [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8],
                  [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    return V, F


ICO_V, ICO_F = _ico()


def build_mesh(spec, season, seed=0, detail="high"):
    """Return list of primitives (bark, foliage) in z-up unit space, plus a triangle count.
    detail="low" keeps a few thousand triangles per tree, for forests of many thousand trees."""
    low = detail == "low"
    rng = np.random.default_rng(seed + 7)
    P, par, rad = grow(spec, seed)
    col = season_colour(spec, season)
    # in leaf the finest twigs are hidden by foliage, so skip them
    min_r = (0.006 if col is not None else 0.0) if not low else (0.014 if col is not None else 0.007)
    bp, bn, bi, bc = [], [], [], []
    nv = 0
    bark = np.array(spec["bark"])
    bark2 = np.array(spec.get("bark2", spec["bark"]))
    for i in range(1, len(P)):
        if rad[i] < min_r:
            continue
        sides = (6 if rad[i] > 0.012 else 4) if not low else (5 if rad[i] > 0.02 else 3)
        r = _tube(P[par[i]], P[i], rad[par[i]] if par[i] > 0 else rad[i], rad[i], sides)
        if r is None:
            continue
        p, n, ix = r
        bp.append(p)
        bn.append(n)
        bi.append(ix + nv)
        mix = rng.uniform(0, 1) if "bark2" in spec else 0
        c = bark * (1 - 0.35 * mix) + bark2 * 0.35 * mix if "bark2" in spec else bark
        c = np.clip(c * rng.uniform(0.9, 1.1), 0, 1)
        bc.append(np.tile(c, (len(p), 1)))
        nv += len(p)
    # scale tube cross sections back: grown in width-normalised space, so nothing to do here; the
    # instance scale stretches x,y by the measured crown width.
    prims = [dict(name="bark", pos=np.vstack(bp), nrm=np.vstack(bn), idx=np.concatenate(bi), col=np.vstack(bc))]
    if col is not None:
        # foliage blobs where the branches end and along thin branches
        nchild = np.bincount(par[par >= 0], minlength=len(P))
        thin = 0.02 if spec.get("dense") else 0.008
        cand = np.where((nchild == 0) | (rad < thin))[0]
        cand = cand[P[cand, 2] > spec["cbh"] * 0.8]
        keep = rng.uniform(size=len(cand)) < spec.get("sparse", 1.0)
        cand = cand[keep]
        cap = (900 if spec.get("dense") else 700) if not low else (170 if spec.get("dense") else 130)
        if len(cand) > cap:
            cand = rng.choice(cand, cap, replace=False)
        lp, ln, li, lc = [], [], [], []
        base = np.array(col)
        for k, i in enumerate(cand):
            s = spec["blob"] * rng.uniform(0.7, 1.3) * (1.0 if not low else 1.6)
            sq = np.array([1 / spec["width"] * 0.6 + 0.4, 1 / spec["width"] * 0.6 + 0.4, 1.0])
            v = ICO_V * s * np.array([1, 1, 0.8]) / sq * [1, 1, 1]
            lp.append(P[i] + v)
            ln.append(ICO_V)
            li.append(ICO_F.reshape(-1) + k * 12)
            # light and shade: brighter toward the outside and top of the crown
            shade = 0.82 + 0.25 * np.clip(P[i, 2], 0, 1) + rng.normal(0, 0.05)
            c = np.clip(base * shade + rng.normal(0, 0.025, 3), 0, 1)
            lc.append(np.tile(c, (12, 1)))
        prims.append(dict(name="foliage", pos=np.vstack(lp), nrm=np.vstack(ln), idx=np.concatenate(li),
                          col=np.vstack(lc)))
    tris = sum(len(p["idx"]) // 3 for p in prims)
    return prims, tris


def to_yup(p):
    """z-up local (east, north, up) to glTF y-up (x east, y up, z south)."""
    p = np.asarray(p, np.float32)
    return np.column_stack([p[:, 0], p[:, 2], -p[:, 1]]).astype(np.float32)


def add_asset(g, ttype, season, seed=0, detail="high"):
    """Add one asset mesh to a GLB builder; returns the mesh index."""
    spec = spec_of(ttype)
    prims, _ = build_mesh(spec, season, seed, detail)
    mats = {}
    out = []
    for p in prims:
        if p["name"] not in mats:
            mats[p["name"]] = g.material(f"{ttype}-{p['name']}", double=False, rough=0.95)
        out.append(dict(pos=to_yup(p["pos"]), nrm=to_yup(p["nrm"]), idx=p["idx"], col=p["col"],
                        mat=mats[p["name"]]))
    return g.mesh(out, name=f"{ttype}-{season}")


def build_all(out_dir, seasons=SEASONS, seed=2026):
    """Write one GLB per type and season (unit size) plus a catalog. Returns the catalog."""
    os.makedirs(out_dir, exist_ok=True)
    cat = {}
    for k, ttype in enumerate(all_keys()):
        spec = spec_of(ttype)
        for season in seasons:
            g = gltf.GLB()
            m = add_asset(g, ttype, season, seed + k)
            g.node(m, name=f"{ttype}-{season}")
            path = os.path.join(out_dir, f"{ttype.replace('~', '_')}_{season}.glb")
            g.write(path)
            _, tris = build_mesh(spec, season, seed + k)
            cat.setdefault(ttype, {})[season] = dict(file=os.path.basename(path), triangles=int(tris))
    with open(os.path.join(out_dir, "catalog.json"), "w") as f:
        json.dump(cat, f, indent=1)
    return cat
