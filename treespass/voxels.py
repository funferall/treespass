"""Voxel (3D) forest structure from discrete-return airborne LiDAR.

Plant area density (PAD, m2 of leaf and wood per m3) is estimated per voxel with the gap-probability form of the
MacArthur-Horn (1969) / Beer-Lambert model, the way leaf area density profiles are made from airborne LiDAR in
leafR and lidR (Almeida et al. 2019; Kamoske et al. 2019):

    Pgap(z)  = share of the column's pulses that pass height z without a return
    PAD(layer z0..z1) = ln(Pgap(z1) / Pgap(z0)) / (G * dz)          G = 0.5 (random leaf angles)

Each return carries the weight 1 / number_of_returns, so a pulse adds up to one whatever it hits; Pgap is then
an estimate of gap probability in the sense of Armston et al. (2013) rather than a raw count of points. Pulses are treated as vertical:
the MassGIS 2021 copy read through EPT has no scan angle, GPS time or flight line, so true ray tracing
(AMAPVox and similar) is not possible; at the usual +-20 degree scan the path through a layer is at most 6%
longer than dz. Occlusion is handled the way voxel tools do it: a voxel that fewer than `min_beams` pulses
reach is marked unsampled (NaN), not empty, because nothing can be said about what is inside it.

Per column metrics (`cell` m, pooled from the voxels below it):
  pai              plant area index above `z0` (m2/m2), the integral of PAD
  pai_under        plant area between z0 and 5.5 m: shrubs and saplings, as a density rather than a point share
  pai_shrub        plant area between z0 and 2.5 m: the shrub layer alone
  pgap_{2,5,10,20} gap probability at the layer boundary just above that height (2.5, 5.5, 10.5, 20.5 m): the
                   share of pulses, and so of straight-down sky light, that get that far
  fhd              foliage height diversity (MacArthur & MacArthur 1961): Shannon index of PAD over 1 m layers
  h_pad_max        height of the densest layer
  unsampled        share of voxels below the canopy top that too few pulses reached
  euphotic, oligophotic, closed_gap, open_gap
                   canopy volume classes (Lefsky et al. 1999), m3 per m2 of ground: filled voxels in the top
                   65% of each column's filled voxels, filled voxels below them, empty voxels under the column
                   top, and empty space above the column top up to the cell's tallest column

The MassGIS flight was leaf-off (March-April 2021): in deciduous crowns PAD is mostly wood area, in evergreen
crowns it is needles plus wood. METHODS.md has the voxel-size test and what this can and cannot support.
"""

import json
from pathlib import Path

import numpy as np

G = 0.5
NOISE = (7, 18)
BUILDING = 6
GROUND_LIKE = (2, 9, 20)  # ground, water, ignored ground


def load_points(laz, box, dtm_path):
    """Returns inside box with height above the DTM and a pulse weight of 1 / number_of_returns."""
    import rasterio

    from .lidar import read_las

    P = read_las(list(laz) if isinstance(laz, (list, tuple)) else [laz], box)
    with rasterio.open(dtm_path) as r:
        dtm = r.read(1)
        T = r.transform
    cls = P["classification"]
    keep = ~np.isin(cls, NOISE + (BUILDING,))
    x, y, z = P["x"][keep], P["y"][keep], P["z"][keep]
    c = np.clip(((x - T.c) / T.a).astype(int), 0, dtm.shape[1] - 1)
    r_ = np.clip(((y - T.f) / T.e).astype(int), 0, dtm.shape[0] - 1)
    h = np.where(np.isin(cls[keep], GROUND_LIKE), 0.0, z - dtm[r_, c])
    nr = np.maximum(P["number_of_returns"][keep], 1)
    return dict(x=x, y=y, h=h, w=1.0 / nr, first=P["return_number"][keep] == 1)


def histogram(pts, box, res=2.0, dz=1.0, z0=0.5, top=50.0):
    """Weighted return counts per voxel. Layer 0 holds everything below z0 (ground and near-ground returns,
    which the 0.18 m DTM error cannot separate); layer k >= 1 spans z0 + (k-1) dz .. z0 + k dz."""
    nx = int(round((box[2] - box[0]) / res))
    ny = int(round((box[3] - box[1]) / res))
    nz = 1 + int(np.ceil((top - z0) / dz))
    ix = ((pts["x"] - box[0]) / res).astype(int)
    iy = ((box[3] - pts["y"]) / res).astype(int)  # row 0 at the top (north)
    iz = np.where(pts["h"] < z0, 0, 1 + ((pts["h"] - z0) / dz).astype(int))
    m = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & (iz < nz)
    k = (iy[m] * nx + ix[m]) * nz + iz[m]
    W = np.bincount(k, pts["w"][m], minlength=ny * nx * nz).reshape(ny, nx, nz)
    return W, dict(res=res, dz=dz, z0=z0, nz=nz, box=list(box))


def pool(W, f):
    """Sum counts over f x f columns (a coarser grain)."""
    ny, nx, nz = W.shape
    ny2, nx2 = ny // f, nx // f
    return W[: ny2 * f, : nx2 * f].reshape(ny2, f, nx2, f, nz).sum(axis=(1, 3))


def pad(W, dz=1.0, min_beams=5.0):
    """PAD per voxel (m2/m3) from weighted counts, plus the pulses that reached each voxel's top.

    Voxels reached by fewer than min_beams pulses are NaN (unsampled). A voxel that stops every pulse that
    reaches it gets the value for half a pulse getting through, the usual cap."""
    total = W.sum(axis=-1, keepdims=True)
    above = np.cumsum(W[..., ::-1], axis=-1)[..., ::-1]  # weight at or above each layer
    hits_above_top = above - W  # weight above the layer's top
    n_in = total - hits_above_top  # pulses reaching the layer's top
    n_out = n_in - W  # pulses passing below the layer's bottom
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.log(n_in / np.maximum(n_out, 0.5)) / (G * dz)
    p[..., 0] = np.nan  # the ground layer is not vegetation
    p[n_in < min_beams] = np.nan
    return p, total[..., 0], n_in


def canopy_volume(W, meta, cell_f):
    """Lefsky et al. (1999) canopy volume classes, m3 per m2, per cell of cell_f x cell_f columns."""
    dz = meta["dz"]
    filled = W[..., 1:] > 0
    nz = filled.shape[-1]
    idx = np.arange(nz)
    has = filled.any(-1)
    topk = np.where(has, nz - 1 - np.argmax(filled[..., ::-1], axis=-1), -1)  # highest filled layer
    nfill = filled.sum(-1)
    # rank of each filled voxel from the top
    rank_from_top = np.cumsum(filled[..., ::-1], axis=-1)[..., ::-1]
    eup = filled & (rank_from_top <= np.ceil(0.65 * nfill)[..., None])
    olig = filled & ~eup
    below_top = idx[None, None, :] <= topk[..., None]
    closed = ~filled & below_top
    ny, nx = topk.shape
    ny2, nx2 = ny // cell_f, nx // cell_f
    blk = lambda a: a[: ny2 * cell_f, : nx2 * cell_f].reshape(ny2, cell_f, nx2, cell_f, *a.shape[2:])
    cell_top = blk(topk).max(axis=(1, 3))
    open_gap = np.maximum(cell_top[:, None, :, None] - blk(topk), 0).mean(axis=(1, 3)) * dz
    out = {}
    for k, a in (("euphotic", eup), ("oligophotic", olig), ("closed_gap", closed)):
        out[k] = blk(a.sum(-1)).mean(axis=(1, 3)) * dz
    out["open_gap"] = open_gap
    return out, eup, olig


def column_metrics(Wc, meta):
    """Per-cell metrics from counts pooled to the cell grain."""
    dz, z0 = meta["dz"], meta["z0"]
    p, total, n_in = pad(Wc, dz)
    nz = Wc.shape[-1]
    zc = z0 + (np.arange(nz) - 0.5) * dz  # layer centres (layer 0 unused)
    pv = np.nan_to_num(p)
    out = {"pai": pv.sum(-1) * dz}
    under = (zc > z0) & (zc < 5.5)
    out["pai_under"] = np.where(np.isnan(p[..., under]).any(-1), np.nan, pv[..., under].sum(-1) * dz)
    shrub = (zc > z0) & (zc < 2.5)
    out["pai_shrub"] = np.where(np.isnan(p[..., shrub]).any(-1), np.nan, pv[..., shrub].sum(-1) * dz)
    above = np.cumsum(Wc[..., ::-1], axis=-1)[..., ::-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        for hgt in (2, 5, 10, 20):
            k = 1 + int(np.ceil((hgt - z0) / dz))  # first layer starting above hgt (2.5, 5.5, 10.5, 20.5 m)
            hit = above[..., k] if k < nz else np.zeros_like(total)
            out[f"pgap_{hgt}"] = np.where(total > 0, 1 - hit / total, np.nan)
        s = pv.sum(-1, keepdims=True)
        q = np.where(s > 0, pv / s, 0)
        out["fhd"] = np.where(s[..., 0] > 0, -(np.where(q > 0, q * np.log(q), 0)).sum(-1), np.nan)
    out["h_pad_max"] = np.where(pv.max(-1) > 0, zc[np.argmax(pv, -1)], np.nan)
    filled = Wc[..., 1:] > 0
    topk = np.where(filled.any(-1), nz - 1 - np.argmax(filled[..., ::-1], axis=-1), 0)
    below = np.arange(1, nz)[None, None, :] <= topk[..., None]
    out["unsampled"] = np.where(below.sum(-1) > 0, (np.isnan(p[..., 1:]) & below).sum(-1) / np.maximum(below.sum(-1), 1), np.nan)
    out["pulses_m2"] = total / (meta["res"] ** 2)
    return out, p


def grain_test(W, meta, grains=(1, 2, 5, 10), below=10.0):
    """How the choice of column size changes PAI and how much of the lower canopy goes unsampled.
    W must be at 1 m."""
    dz, z0 = meta["dz"], meta["z0"]
    nz = W.shape[-1]
    zc = z0 + (np.arange(nz) - 0.5) * dz
    low = (zc > z0) & (zc < below)
    rows = []
    for gsz in grains:
        Wg = pool(W, gsz) if gsz > 1 else W
        p, total, _ = pad(Wg, dz)
        pai = np.nan_to_num(p).sum(-1) * dz
        rows.append(dict(grain_m=gsz, pulses_per_column=round(float(np.median(total)), 1),
                         pai_mean=round(float(pai.mean()), 2),
                         unsampled_below_10m=round(float(np.isnan(p[..., low]).mean()), 3),
                         saturated=round(float(_saturated(Wg)), 4)))
    return rows


def _saturated(W, min_beams=5.0):
    """Share of sampled vegetation voxels that stop every pulse reaching them (PAD then hits its cap)."""
    total = W.sum(axis=-1, keepdims=True)
    above = np.cumsum(W[..., ::-1], axis=-1)[..., ::-1]
    n_in = (total - (above - W))[..., 1:]
    w = W[..., 1:]
    sampled = n_in >= min_beams
    return ((n_in - w < 0.5) & sampled & (w > 0)).sum() / max(sampled.sum(), 1)


def habit_share(trees, box, res, shape):
    """Raster of crown leaf habit at the voxel grain: 1 evergreen, 0 deciduous, -1 no crown."""
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    from shapely import wkt

    shapes = [(wkt.loads(t["crown_wkt"]), 1 if t.get("leaf") == "evergreen" else 0)
              for t in trees if t.get("crown_wkt")]
    if not shapes:
        return np.full(shape, -1, np.int8)
    return rasterize(shapes, out_shape=shape, transform=from_origin(box[0], box[3], res, res), fill=-1,
                     dtype="int16").astype(np.int8)


def voxels(run_dir, laz, res=2.0, cell=10.0, log=print):
    """Voxel metrics for a finished run: <run>/structure/voxels.npz (PAD at res x res x 1 m), voxels.tif
    (per-cell metrics) and voxels.json (summary, profiles, grain test)."""
    import rasterio
    from rasterio.transform import from_origin

    run_dir = Path(run_dir)
    d = json.loads((run_dir / "trees.json").read_text())
    box = d["meta"]["core"]
    crs = d["meta"].get("crs", 6348)
    sd = run_dir / "structure"
    pts = load_points(laz, box, sd / "dtm.tif")
    log(f"{len(pts['h']):,} returns, {pts['first'].sum() / ((box[2] - box[0]) * (box[3] - box[1])):.1f} first returns per m2")
    W1, m1 = histogram(pts, box, res=1.0)
    grains = grain_test(W1, m1)
    log(json.dumps(grains))
    f = int(round(res))
    W = pool(W1, f) if f > 1 else W1
    meta = dict(m1, res=res)
    P, n_top, n_in = pad(W, meta["dz"])
    cf = int(round(cell / res))
    cols, Pc = column_metrics(pool(W, cf), dict(meta, res=cell))
    cv, eup, olig = canopy_volume(W, meta, cf)
    cols.update(cv)
    hab = habit_share(d["trees"], box, res, W.shape[:2])
    nz = W.shape[-1]
    zc = m1["z0"] + (np.arange(nz) - 0.5) * m1["dz"]
    pv = np.nan_to_num(P)
    prof = {}
    for name, sel in (("all", np.ones(hab.shape, bool)), ("evergreen", hab == 1), ("deciduous", hab == 0), ("no crown", hab == -1)):
        prof[name] = [round(float(v), 4) for v in pv[sel].mean(0)[1:]] if sel.any() else None
    area_m2 = (box[2] - box[0]) * (box[3] - box[1])
    pai_all = float(np.nanmean(cols["pai"]))
    ever_pa = float(pv[hab == 1].sum() * res * res * m1["dz"])
    tot_pa = float(pv.sum() * res * res * m1["dz"])
    rep = dict(
        voxel_m=[res, res, m1["dz"]], ground_layer_below_m=m1["z0"], G=G, cell_m=cell,
        pulses_per_m2=round(float(np.median(cols["pulses_m2"])), 1),
        pai_mean=round(pai_all, 2), pai_under_median=round(float(np.nanmedian(cols["pai_under"])), 3),
        pai_shrub_median=round(float(np.nanmedian(cols["pai_shrub"])), 3),
        pgap={k: round(float(np.nanmean(cols[k])), 3) for k in ("pgap_2", "pgap_5", "pgap_10", "pgap_20")},
        fhd_median=round(float(np.nanmedian(cols["fhd"])), 2),
        unsampled_below_top=round(float(np.nanmean(cols["unsampled"])), 3),
        canopy_volume_m3_m2={k: round(float(np.mean(cv[k])), 2) for k in cv},
        evergreen_share_of_plant_area=round(ever_pa / tot_pa, 3) if tot_pa else None,
        evergreen_share_of_crown_area=round(float((hab == 1).sum() / max((hab >= 0).sum(), 1)), 3),
        profile_heights_m=[round(float(v), 1) for v in zc[1:]], profiles=prof, grain_test=grains,
    )
    np.savez_compressed(sd / "voxels.npz", pad=P.astype(np.float32), n_in=n_in.astype(np.float32),
                        euphotic=eup, oligophotic=olig, habit=hab, box=np.array(box), res=res, dz=m1["dz"], z0=m1["z0"])
    names = list(cols)
    ny, nx = cols["pai"].shape
    with rasterio.open(sd / "voxels.tif", "w", driver="GTiff", count=len(names), dtype="float32", crs=f"EPSG:{crs}",
                       transform=from_origin(box[0], box[3], cell, cell), width=nx, height=ny, compress="deflate") as dst:
        for i, k in enumerate(names):
            dst.write(cols[k].astype(np.float32), i + 1)
            dst.set_band_description(i + 1, k)
    (sd / "voxels.json").write_text(json.dumps(rep, indent=1))
    log(json.dumps({k: v for k, v in rep.items() if k not in ("profiles", "profile_heights_m")}))
    return rep
