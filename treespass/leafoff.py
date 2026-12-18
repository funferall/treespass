"""Colour from a leaf-off 4-band orthophoto (RGB + near infrared) under each crown.

MassGIS flew its 2021 15 cm orthophotos in the same leaf-off spring as the 2021 LiDAR, so evergreen crowns are
green and bright in near infrared while leafless crowns show bare branches and the forest floor. That is how a
photo interpreter tells evergreen from deciduous, and it adds to what the LiDAR shows (how far pulses get
through the crown).

The photo is orthorectified to the ground, not to the tree tops, so a crown appears shifted away from the
camera by roughly k * height (relief displacement). Each area is registered by the k (metres of shift per metre
of height, east and north) that makes crown greenness agree best with LiDAR penetration; no labels are used.
"""

import glob
import json
from pathlib import Path

import numpy as np

NAMES = ["lo_ndvi", "lo_ndvi_p75", "lo_ndvi_p25", "lo_green", "lo_gr", "lo_br", "lo_nir"]
RES = 0.5


def mosaic(paths, box, res=RES):
    import rasterio
    from rasterio.merge import merge

    srcs = [rasterio.open(p) for p in paths]
    try:
        A, tr = merge(srcs, bounds=box, res=res, indexes=[1, 2, 3, 4])
    finally:
        for s in srcs:
            s.close()
    return A.astype(np.float32), tr


def _crown_raster(trees, box, res=RES):
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    from shapely import wkt

    nx, ny = int(round((box[2] - box[0]) / res)), int(round((box[3] - box[1]) / res))
    tr = from_origin(box[0], box[3], res, res)
    shapes = [(wkt.loads(t["crown_wkt"]), i + 1) for i, t in enumerate(trees) if t.get("crown_wkt")]
    return rasterize(shapes, out_shape=(ny, nx), transform=tr, fill=0, dtype="int32")


def _stats(A, lab, h, k, res=RES, n=None):
    """Per-crown colour stats with every crown pixel moved by k * (that tree's height)."""
    n = n or int(lab.max())
    r, c = np.nonzero(lab)
    L = lab[r, c]
    hh = h[L - 1]
    rr = np.clip(np.round(r - k[1] * hh / res).astype(int), 0, A.shape[1] - 1)
    cc = np.clip(np.round(c + k[0] * hh / res).astype(int), 0, A.shape[2] - 1)
    R, G, B, N = (A[b, rr, cc] for b in range(4))
    ndvi = (N - R) / np.maximum(N + R, 1)
    cnt = np.maximum(np.bincount(L, None, n + 1), 1)
    mean = lambda v: np.bincount(L, v, n + 1) / cnt
    out = dict(lo_ndvi=mean(ndvi), lo_green=mean((ndvi > 0.25).astype(float)),
               lo_gr=mean(G / np.maximum(R + G + B, 1)), lo_br=mean((R + G + B) / 3), lo_nir=mean(N))
    order = np.lexsort((ndvi, L))
    Ls, vs = L[order], ndvi[order]
    start = np.searchsorted(Ls, np.arange(n + 1))
    end = np.searchsorted(Ls, np.arange(n + 1), side="right")
    for q in (25, 75):
        idx = np.clip(start + ((end - start - 1) * q / 100).astype(int), 0, len(vs) - 1)
        out[f"lo_ndvi_p{q}"] = np.where(end > start, vs[idx], np.nan)
    return {kk: v[1:] for kk, v in out.items()}


def register(A, lab, h, pen, res=RES, span=0.5):
    """k maximising corr(crown NDVI, -first-return penetration); coarse grid then fine."""
    ok = np.isfinite(pen)

    def score(k):
        v = _stats(A, lab, h, k, res)["lo_ndvi"]
        m = ok & np.isfinite(v)
        return np.corrcoef(v[m], -pen[m])[0, 1] if m.sum() > 20 else -1

    best = max(((score((kx, ky)), (kx, ky)) for kx in np.arange(-span, span + 1e-9, 0.1)
                for ky in np.arange(-span, span + 1e-9, 0.1)))
    k0 = best[1]
    best = max(((score((k0[0] + dx, k0[1] + dy)), (k0[0] + dx, k0[1] + dy)) for dx in np.arange(-0.08, 0.081, 0.02)
                for dy in np.arange(-0.08, 0.081, 0.02)), key=lambda t: t[0])
    return np.array(best[1]), float(best[0])


def add_to_run(run_dir, ortho, log=print):
    """Add leaf-off colour features to every tree of a run. `ortho` is a list of 4-band rasters or a glob."""
    run_dir = Path(run_dir)
    paths = sorted(glob.glob(ortho)) if isinstance(ortho, str) else list(ortho)
    p = run_dir / "trees.json"
    d = json.loads(p.read_text())
    trees, core = d["trees"], d["meta"]["core"]
    if not trees:
        return {}
    import rasterio
    from shapely.geometry import box as sbox

    use = []
    for q in paths:
        with rasterio.open(q) as s:
            if sbox(*s.bounds).intersects(sbox(*core)):
                use.append(q)
    if not use:
        raise ValueError("No leaf-off photo covers this area")
    A, _ = mosaic(use, tuple(core))
    lab = _crown_raster(trees, core)
    h = np.array([t["height_m"] for t in trees])
    pen = np.array([t["features"].get("pen_first", np.nan) for t in trees], float)
    k, r = register(A, lab, h, pen)
    S = _stats(A, lab, h, k, n=len(trees))
    for i, t in enumerate(trees):
        t["features"].update({kk: (None if not np.isfinite(S[kk][i]) else float(S[kk][i])) for kk in NAMES})
    d["meta"]["leafoff"] = dict(files=[Path(q).name for q in use], k=k.round(3).tolist(), register_r=round(r, 3))
    p.write_text(json.dumps(d))
    log(f"leaf-off colour: {len(use)} photo(s), shift {k[0]:.2f}, {k[1]:.2f} m per m of height (r = {r:.2f})")
    return d["meta"]["leafoff"]
