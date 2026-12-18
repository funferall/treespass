"""Forest structure from LiDAR, grounded in the forestry literature, plus what leaf-on photos can add.

Every metric here follows a published method; METHODS.md in the repository gives the reference, how it was
checked and its limits with the MassGIS 2021 leaf-off flight (about 15-30 returns per m2).

Surfaces (1 m or 0.5 m grids, heights in metres):
  dtm     bare earth from ground returns (segment.dtm)
  dsm     highest first return (noise classes 7 and 18 dropped)
  ndsm    dsm - dtm: everything that stands up, buildings and wires included
  chm     vegetation canopy height: pit-free CHM (Khosravipour et al. 2014) from first returns, so a leafless
          crown's gaps do not punch pits into the surface that tree detection would mistake for crown edges

Grid metrics (one value per cell of `cell` metres):
  cover_first   vertical canopy cover: share of first returns above `hmin` (Korhonen et al. 2011)
  cover_chm     share of CHM cells above `hmin` (the cover a photo interpreter would trace)
  nrd_*         normalised relative point density per height stratum (Campbell et al. 2018): returns in the
                stratum divided by all returns at or below its top, so a stratum hidden under a dense canopy is
                not undercounted the way a plain share of returns would be
  stems_ha      detected crowns per hectare (only crowns that reach the canopy surface can be detected)
  agb_mg_ha     above-ground biomass from crown height and width (Jucker et al. 2017), Mg per hectare
"""

import numpy as np
from scipy import ndimage as ndi

from . import segment as S
from .lidar import GROUND, HIGH, LOW, MEDIUM

NOISE = (7, 18)
BUILDING = 6
PITFREE_LEVELS = (0, 2, 5, 10, 15, 20, 25, 30)
STRATA = {"nrd_under": (0.15, 1.85), "nrd_mid": (1.85, 5.0), "nrd_sub": (5.0, 10.0)}


# ---- surfaces ---------------------------------------------------------------------------------------------

def _highest(x, y, h, g):
    """Highest point per grid cell, as (x, y, h) arrays."""
    r, c = g.rc(x, y)
    k = r * g.nx + c
    o = np.lexsort((-h, k))
    first = np.r_[True, k[o][1:] != k[o][:-1]]
    i = o[first]
    return x[i], y[i], h[i]


def _tin(x, y, h, g, max_edge=None):
    """Linear TIN of (x, y, h) sampled at cell centres; triangles with an edge longer than max_edge left empty.

    Triangles are rasterised directly (barycentric weights for the cell centres in each triangle's bounding box),
    which is much faster than locating every cell in the triangulation."""
    from scipy.spatial import Delaunay

    out = np.full((g.ny, g.nx), np.nan)
    if len(x) < 3:
        return out
    xy = np.c_[x, y]
    s = Delaunay(xy).simplices
    p = xy[s]
    e = np.max([np.hypot(*(p[:, a] - p[:, b]).T) for a, b in ((0, 1), (1, 2), (2, 0))], axis=0)
    lim = max_edge if max_edge is not None else 8.0  # level 0: bridge any gap up to 8 m, the rest filled below
    s, p = s[e <= lim], p[e <= lim]
    w = int(np.ceil(lim / g.res)) + 1
    for i0 in range(0, len(s), max(1, 4_000_000 // (w * w))):
        ss, pp = s[i0 : i0 + 4_000_000 // (w * w)], p[i0 : i0 + 4_000_000 // (w * w)]
        c0 = np.floor((pp[:, :, 0].min(1) - g.x0) / g.res - 0.5).astype(int)
        r0 = np.floor((g.y1 - pp[:, :, 1].max(1)) / g.res - 0.5).astype(int)
        dc, dr = np.meshgrid(np.arange(w + 1), np.arange(w + 1))
        C = c0[:, None] + dc.ravel()[None]
        Rw = r0[:, None] + dr.ravel()[None]
        X = g.x0 + (C + 0.5) * g.res
        Y = g.y1 - (Rw + 0.5) * g.res
        (ax, ay), (bx, by), (cx, cy) = pp[:, 0].T, pp[:, 1].T, pp[:, 2].T
        den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        den = np.where(np.abs(den) < 1e-12, np.nan, den)
        l1 = ((by - cy)[:, None] * (X - cx[:, None]) + (cx - bx)[:, None] * (Y - cy[:, None])) / den[:, None]
        l2 = ((cy - ay)[:, None] * (X - cx[:, None]) + (ax - cx)[:, None] * (Y - cy[:, None])) / den[:, None]
        l3 = 1 - l1 - l2
        inside = (l1 >= -1e-9) & (l2 >= -1e-9) & (l3 >= -1e-9) & (C >= 0) & (C < g.nx) & (Rw >= 0) & (Rw < g.ny)
        hh = h[ss]
        v = l1 * hh[:, 0:1] + l2 * hh[:, 1:2] + l3 * hh[:, 2:3]
        out[Rw[inside], C[inside]] = v[inside]
    if max_edge is None:  # level 0 covers everything: fill what is left from the nearest value
        miss = np.isnan(out)
        if miss.any() and (~miss).any():
            _, (ri, ci) = ndi.distance_transform_edt(miss, return_indices=True)
            out = out[ri, ci]
    return out


def pitfree_chm(x, y, h, g, levels=PITFREE_LEVELS, max_edge=1.5):
    """Pit-free canopy height model (Khosravipour et al. 2014).

    x, y, h: first returns with their height above ground (ground first returns at h = 0 included).
    For each height level a TIN is built from the returns at or above it; above level 0, triangles with an edge
    longer than `max_edge` (they would bridge a gap between crowns or fall into a hole inside one) are dropped.
    The canopy height is the highest of the partial surfaces, so a pulse that slipped deep into a crown no
    longer drags the surface down to it.
    """
    x, y, h = _highest(np.asarray(x, float), np.asarray(y, float), np.clip(np.asarray(h, float), 0, 60), g)
    out = np.zeros((g.ny, g.nx))
    for lv in levels:
        m = h >= lv
        if m.sum() < 3:
            break
        part = _tin(x[m], y[m], h[m], g, None if lv == 0 else max_edge)
        out = np.fmax(out, np.nan_to_num(part, nan=0.0))
    return out


def surfaces(P, box, res=0.5, max_edge=1.5):
    """DTM, DSM, nDSM and pit-free vegetation CHM on one grid. Returns (grid, dict of arrays)."""
    g = S.Grid(box, res)
    cls = P["classification"]
    keep = ~np.isin(cls, NOISE)
    ground = S.dtm(P, g)
    first = keep & (P["return_number"] == 1)
    r, c = g.rc(P["x"][first], P["y"][first])
    dsm = np.full(g.ny * g.nx, -np.inf)
    np.maximum.at(dsm, r * g.nx + c, P["z"][first])
    dsm = dsm.reshape(g.ny, g.nx)
    dsm = np.where(np.isfinite(dsm), dsm, ground)  # empty cells (no first return) take the ground
    ndsm = np.clip(dsm - ground, 0, None)
    # vegetation first returns plus ground first returns (they pin the surface to 0 in gaps)
    vm = first & np.isin(cls, (GROUND, LOW, MEDIUM, HIGH))
    rr, cc = g.rc(P["x"][vm], P["y"][vm])
    hv = np.where(cls[vm] == GROUND, 0.0, P["z"][vm] - ground[rr, cc])
    chm = pitfree_chm(P["x"][vm], P["y"][vm], hv, g, max_edge=max_edge)
    # buildings are not canopy
    bm = cls == BUILDING
    if bm.any():
        br, bc = g.rc(P["x"][bm], P["y"][bm])
        bmask = np.zeros((g.ny, g.nx), bool)
        bmask[br, bc] = True
        chm[ndi.binary_dilation(bmask, iterations=1)] = 0.0
    return g, dict(dtm=ground, dsm=dsm, ndsm=ndsm, chm=chm)


def write_tif(path, arr, g, crs, nodata=None):
    import rasterio
    from rasterio.transform import from_origin

    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1,
                       dtype="float32", crs=f"EPSG:{crs}" if isinstance(crs, int) else crs,
                       transform=from_origin(g.x0, g.y1, g.res, g.res), compress="deflate", nodata=nodata) as d:
        d.write(arr.astype(np.float32), 1)


# ---- grid metrics -------------------------------------------------------------------------------------------

def _cell_index(x, y, g, cell):
    f = int(round(cell / g.res))
    r, c = g.rc(x, y)
    ny, nx = (g.ny + f - 1) // f, (g.nx + f - 1) // f
    return (r // f) * nx + (c // f), ny, nx


def _block(a, f, fn=np.mean):
    ny, nx = a.shape
    py, px = (-ny) % f, (-nx) % f
    a = np.pad(a.astype(float), ((0, py), (0, px)), constant_values=np.nan)
    return fn(a.reshape(a.shape[0] // f, f, a.shape[1] // f, f).swapaxes(1, 2).reshape(a.shape[0] // f, a.shape[1] // f, -1), axis=-1)


def heights(P, g, ground):
    """Height above ground of every return that is not noise or building; ground returns are 0."""
    cls = P["classification"]
    keep = ~np.isin(cls, NOISE + (BUILDING,))
    r, c = g.rc(P["x"], P["y"])
    h = np.where(cls == GROUND, 0.0, P["z"] - ground[r, c])
    return keep, h


def cover(P, g, ground, chm, cell=10.0, hmin=2.0):
    """Canopy cover per cell: first-return vertical canopy cover (Korhonen et al. 2011), all-return cover,
    and the share of CHM cells above hmin."""
    keep, h = heights(P, g, ground)
    first = keep & (P["return_number"] == 1)
    k, ny, nx = _cell_index(P["x"][first], P["y"][first], g, cell)
    n = np.bincount(k, minlength=ny * nx)
    up = np.bincount(k, h[first] > hmin, minlength=ny * nx)
    ka, _, _ = _cell_index(P["x"][keep], P["y"][keep], g, cell)
    na = np.bincount(ka, minlength=ny * nx)
    ua = np.bincount(ka, h[keep] > hmin, minlength=ny * nx)
    with np.errstate(invalid="ignore", divide="ignore"):
        cf = (up / n).reshape(ny, nx)
        ca = (ua / na).reshape(ny, nx)
    cc = _block(chm > hmin, int(round(cell / g.res)), np.nanmean)
    return dict(cover_first=cf, cover_all=ca, cover_chm=cc[:ny, :nx], n_first=n.reshape(ny, nx))


def nrd(P, g, ground, cell=5.0, strata=STRATA):
    """Normalised relative point density per stratum (Campbell et al. 2018): all returns between the stratum's
    bottom and top, over all returns at or below its top (ground returns included)."""
    keep, h = heights(P, g, ground)
    k, ny, nx = _cell_index(P["x"][keep], P["y"][keep], g, cell)
    hk = h[keep]
    out = {}
    for name, (lo, hi) in strata.items():
        below = hk < hi
        inside = below & (hk >= lo)
        a = np.bincount(k, inside, minlength=ny * nx)
        b = np.bincount(k, below, minlength=ny * nx)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[name] = np.where(b >= 10, a / b, np.nan).reshape(ny, nx)
    return out


# ---- per-tree allometry -------------------------------------------------------------------------------------

# Jucker et al. 2017 (Global Change Biology 23:177-190), fitted on 108,753 trees worldwide:
#   stem diameter  D (cm) = 0.557 (H x CD)^0.809 x 1.002              (eq. 6)
#   above-ground biomass (kg): angiosperms 0.016 (H x CD)^2.013 x 1.021, gymnosperms 0.109 (H x CD)^1.790 x 1.021
#     (eq. 7, with the correction factor exp(RSE^2 / 2) for the log fit)
# H in metres, CD crown diameter in metres.
# Chojnacky, Heath & Jenkins 2014 (Forestry 87:129-151), ln(AGB kg) = b0 + b1 ln(D cm), US species groups:
CHOJNACKY = {
    "white_pine": (-2.6177, 2.4638),   # Pinus, specific gravity < 0.45
    "hemlock": (-2.3480, 2.3876),      # Tsuga < 0.40
    "spruce_fir": (-2.1364, 2.3233),   # Picea >= 0.35
    "forest_oak": (-2.0705, 2.4410),   # Fagaceae, deciduous (oaks)
    "forest_maple": (-1.8011, 2.3852),  # Acer, hard maple (specific gravity >= 0.50)
    "forest_birch": (-2.2271, 2.4513),  # Betula 0.40-0.49
    "evergreen": (-2.3480, 2.3876),
    "deciduous": (-2.0705, 2.4410),
}


def dbh_jucker(H, CD):
    return 0.557 * (np.asarray(H) * np.asarray(CD)) ** 0.809 * 1.002


def agb_jucker(H, CD, evergreen):
    hc = np.asarray(H, float) * np.asarray(CD, float)
    return np.where(evergreen, 0.109 * hc ** 1.790, 0.016 * hc ** 2.013) * 1.021


def agb_chojnacky(D, group):
    b0, b1 = CHOJNACKY.get(group, CHOJNACKY["deciduous"])
    return np.exp(b0 + b1 * np.log(np.asarray(D, float)))


def tree_biomass(trees):
    """Adds dbh_est_cm, agb_kg (Jucker eq. 7) and agb_chojnacky_kg (Jucker eq. 6 diameter into Chojnacky) to
    each tree dict, using its LiDAR height and crown diameter and its leaf habit."""
    for t in trees:
        H, CD = t["height_m"], t["crown_diam_m"]
        ev = t.get("leaf") == "evergreen"
        D = float(dbh_jucker(H, CD))
        t["dbh_est_cm"] = round(D, 1)
        t["agb_kg"] = round(float(agb_jucker(H, CD, ev)), 1)
        form = str(t.get("type") or "").split("~")[0]  # forest form without its crown-base variant
        grp = form if form in CHOJNACKY else ("evergreen" if ev else "deciduous")
        t["agb_chojnacky_kg"] = round(float(agb_chojnacky(D, grp)), 1)
    return trees


def per_cell(trees, box, cell=30.0, field=None):
    """Sum (or count, if field is None) per cell of trees by trunk position. Returns (ny, nx) array per hectare."""
    x0, y0, x1, y1 = box
    nx, ny = int(np.ceil((x1 - x0) / cell)), int(np.ceil((y1 - y0) / cell))
    out = np.zeros(ny * nx)
    for t in trees:
        c = int((t["trunk_x"] - x0) // cell)
        r = int((y1 - t["trunk_y"]) // cell)
        if 0 <= r < ny and 0 <= c < nx:
            out[r * nx + c] += 1.0 if field is None else t[field]
    return out.reshape(ny, nx) / (cell * cell / 1e4)


# ---- driver ------------------------------------------------------------------------------------------------

def structure(run_dir, laz, dem=None, cell=10.0, log=print):
    """Surfaces, canopy cover, understory density, stems and biomass for a finished run.

    Writes <run>/structure/{dtm,dsm,ndsm,chm}.tif (0.5 m), grid.tif (one band per metric, `cell` m) and
    structure.json; adds dbh_est_cm and agb_kg to each tree in trees.json. dem: optional bare-earth GeoTIFF(s)
    (e.g. the MassGIS 2021 0.5 m DEM) to check the ground model against."""
    import glob
    import json
    from pathlib import Path

    from .lidar import read_las

    run_dir = Path(run_dir)
    d = json.loads((run_dir / "trees.json").read_text())
    meta, trees = d["meta"], d["trees"]
    crs = meta.get("crs", 6348)
    c = meta["core"]
    box = (c[0] - 20, c[1] - 20, c[2] + 20, c[3] + 20)
    P = read_las([laz] if isinstance(laz, (str, Path)) else laz, box)
    g, s = surfaces(P, box)
    od = run_dir / "structure"
    od.mkdir(exist_ok=True)
    # crop to the core so grids line up with the run
    i0, j0 = int(round((box[3] - c[3]) / g.res)), int(round((c[0] - box[0]) / g.res))
    gc = type(g)(c, g.res)
    crop = lambda a: a[i0 : i0 + gc.ny, j0 : j0 + gc.nx]
    for k, a in s.items():
        write_tif(od / f"{k}.tif", crop(a), gc, crs)
    cv = cover(P, g, s["dtm"], s["chm"], cell)
    nr = nrd(P, g, s["dtm"], cell)
    tree_biomass(trees)
    k0, l0 = int(round((box[3] - c[3]) / cell)), int(round((c[0] - box[0]) / cell))
    ny, nx = int(np.ceil((c[3] - c[1]) / cell)), int(np.ceil((c[2] - c[0]) / cell))
    # metric grids start at the box corner; the 20 m margin is a whole number of 10 m cells
    grids = {k: v[k0 : k0 + ny, l0 : l0 + nx] for k, v in {**cv, **nr}.items()}
    grids["stems_ha"] = per_cell(trees, c, cell)[:ny, :nx]
    grids["agb_mg_ha"] = per_cell(trees, c, cell, "agb_kg")[:ny, :nx] / 1000.0
    import rasterio
    from rasterio.transform import from_origin

    names = list(grids)
    with rasterio.open(od / "grid.tif", "w", driver="GTiff", count=len(names), dtype="float32",
                       crs=f"EPSG:{crs}", transform=from_origin(c[0], c[3], cell, cell), width=nx, height=ny,
                       compress="deflate") as dst:
        for i, k in enumerate(names):
            dst.write(grids[k].astype(np.float32), i + 1)
            dst.set_band_description(i + 1, k)
    area_ha = (c[2] - c[0]) * (c[3] - c[1]) / 1e4
    ch = crop(s["chm"])
    hs = np.array([t["height_m"] for t in trees])
    leaf = np.array([t.get("leaf") == "evergreen" for t in trees])
    rep = dict(
        area_ha=round(area_ha, 1), cell_m=cell,
        canopy_cover=dict(first_return=round(float(np.nanmean(grids["cover_first"])), 3),
                          all_return=round(float(np.nanmean(grids["cover_all"])), 3),
                          chm_over_2m=round(float((ch > 2).mean()), 3), chm_over_5m=round(float((ch > 5).mean()), 3)),
        canopy_height=dict(p50=round(float(np.median(ch[ch > 2])), 1), p95=round(float(np.percentile(ch[ch > 2], 95)), 1)),
        understory_nrd_median={k: round(float(np.nanmedian(grids[k])), 3) for k in nr},
        stems=dict(per_ha=round(len(trees) / area_ha, 1),
                   by_height={f"{a}-{b} m": int(((hs >= a) & (hs < b)).sum()) for a, b in ((3, 10), (10, 20), (20, 30), (30, 60))},
                   evergreen_share=round(float(leaf.mean()), 3) if len(trees) else None),
        biomass=dict(agb_mg_ha_jucker=round(sum(t["agb_kg"] for t in trees) / 1000 / area_ha, 1),
                     agb_mg_ha_chojnacky=round(sum(t["agb_chojnacky_kg"] for t in trees) / 1000 / area_ha, 1)),
    )
    if dem:
        rep["dtm_check"] = dtm_check(s["dtm"], g, sorted(glob.glob(dem)) if isinstance(dem, str) else dem, s["chm"])
    (od / "structure.json").write_text(json.dumps(rep, indent=1))
    meta["structure"] = rep
    (run_dir / "trees.json").write_text(json.dumps(d))
    log(json.dumps(rep))
    return rep


def dtm_check(dtm, g, dem_paths, chm=None):
    """Compare the ground model with a bare-earth DEM: median offset (vertical datum), then the spread."""
    import rasterio
    from rasterio.merge import merge

    srcs = [rasterio.open(p) for p in dem_paths]
    try:
        A, _ = merge(srcs, bounds=(g.x0, g.y0, g.x1, g.y1), res=g.res)
        nod = srcs[0].nodata
    finally:
        for s in srcs:
            s.close()
    v = A[0][: g.ny, : g.nx].astype(float)
    ok = np.isfinite(v) & (v > -1000) & ((v != nod) if nod is not None else True)
    dd = (dtm - v)[ok]
    off = float(np.median(dd))
    e = dd - off
    rep = dict(offset_m=round(off, 3), rmse_m=round(float(np.sqrt(np.mean(e ** 2))), 3),
               mad_m=round(float(np.median(np.abs(e))), 3), p95_abs_m=round(float(np.percentile(np.abs(e), 95)), 3))
    if chm is not None:
        cm = chm[ok]
        for name, m in (("under_canopy", cm > 5), ("open", cm < 1)):
            if m.any():
                rep[f"rmse_{name}_m"] = round(float(np.sqrt(np.mean(e[m] ** 2))), 3)
    return rep
