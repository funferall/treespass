"""Canopy, crown condition and biomass change across photo years (NAIP, 4-band, leaf-on summers).

What a photo can and cannot show
  Photos see the top of the canopy in colour, not its height. So across years they can show where canopy
  appeared or disappeared and whether a crown's leaves are as green as its neighbours', but not how much a
  standing tree grew. Biomass change is therefore measured only where canopy is lost or gained; the growth of
  intact forest comes from the literature (labelled as such), and a second LiDAR flight is the only way to
  measure it (Hudak et al. 2012).

Canopy from photos, trained by the LiDAR
  The 2021 LiDAR says where canopy stands (pit-free CHM >= 5 m) and where it does not (< 1 m). A classifier
  learns those two classes from the photo closest to the flight, then labels every photo year. Each image is
  standardised on its own first (per-image z-scores), because NAIP years differ in camera, sun, date and
  colour balancing (Monahan et al. 2022), so raw values are not comparable between years.

Crown condition
  Each LiDAR crown's mean NDVI in each summer photo is compared with crowns of the same leaf habit in the
  same photo (robust z-score). A crown well below its peers in two or more years is flagged as persistently
  weak; one that is dark in the photos after the flight but stood tall in 2021 is flagged as lost or dead.
  This is a screening tool: NAIP colour alone placed crowns in the right health class about 9 times in 10 in
  US-wide tests, but only 55% in the Massachusetts 2012 test (Monahan et al. 2022).
"""

import numpy as np
from scipy import ndimage as ndi

from . import naip as N

LEAF_ON = (6, 7, 8, 9)  # months usable for leaf-on comparisons (October onward has autumn colour, November leaf-off)


def summer_years(box, crs):
    """{year: date} of NAIP flown in June to September over box."""
    import requests

    items = requests.post(N.STAC, json={"collections": ["naip"], "bbox": N._ll_box(box, crs), "limit": 200},
                          timeout=60).json()["features"]
    out = {}
    for it in items:
        d = it["properties"]["datetime"][:10]
        y, m = int(d[:4]), int(d[5:7])
        out.setdefault(y, set()).add((d, m in LEAF_ON))
    return {y: sorted(v) for y, v in sorted(out.items())}


def on_grid(img, tr, src_crs, g, crs):
    """Resample a (4, H, W) photo onto grid g (bilinear). Returns float32 (4, ny, nx), NaN outside."""
    from rasterio.transform import from_origin
    from rasterio.warp import Resampling, reproject

    dst = np.full((img.shape[0], g.ny, g.nx), np.nan, np.float32)
    reproject(img.astype(np.float32), dst, src_transform=tr, src_crs=src_crs, src_nodata=0,
              dst_transform=from_origin(g.x0, g.y1, g.res, g.res), dst_crs=f"EPSG:{crs}", dst_nodata=np.nan,
              resampling=Resampling.bilinear)
    return dst


def _z(a, m):
    v = a[m & np.isfinite(a)]
    if v.size == 0:
        return a * np.nan
    med = np.median(v)
    mad = np.median(np.abs(v - med)) * 1.4826 + 1e-6
    return (a - med) / mad


def pixel_features(A):
    """Per-image standardised features for each pixel of a (4, ny, nx) photo on a 1 m grid."""
    R, G, B, NIR = A
    ok = np.isfinite(A).all(0)
    ndvi = (NIR - R) / (NIR + R + 1)
    bright = (R + G + B) / 3
    f = [ndvi, NIR, bright, G / (R + 1), B / (R + G + B + 1)]
    nir0 = np.nan_to_num(NIR)
    f.append(np.sqrt(np.clip(ndi.uniform_filter(nir0 ** 2, 3) - ndi.uniform_filter(nir0, 3) ** 2, 0, None)))
    f.append(np.sqrt(np.clip(ndi.uniform_filter(nir0 ** 2, 7) - ndi.uniform_filter(nir0, 7) ** 2, 0, None)))
    f.append(ndi.uniform_filter(np.nan_to_num(ndvi), 5))
    f.append(ndi.minimum_filter(np.nan_to_num(bright), 3))  # crown shadows
    F = np.stack([_z(x, ok) for x in f])
    F[:, ~ok] = np.nan
    return F


def train_canopy(F, chm, n=30000, seed=0, block=50):
    """Random forest canopy-or-not classifier from photo features, labels from the LiDAR CHM (>= 5 m canopy,
    < 1 m open; in between left out). Classes are sampled evenly, since closed forest is mostly canopy.
    Returns (model, spatial block cross-validated balanced accuracy)."""
    from sklearn.ensemble import RandomForestClassifier

    rng = np.random.default_rng(seed)
    yes, no = chm >= 5.0, chm < 1.0
    ok = np.isfinite(F).all(0)
    rs, cs = [], []
    for m in (yes & ok, no & ok):
        r, c = np.nonzero(m)
        pick = rng.choice(len(r), min(n, len(r)), replace=False)
        rs.append(r[pick])
        cs.append(c[pick])
    r, c = np.concatenate(rs), np.concatenate(cs)
    X = F[:, r, c].T
    y = yes[r, c]
    blk = (r // block) * 1000 + (c // block)
    fold = np.unique(blk, return_inverse=True)[1] % 5
    acc = []
    for k in range(5):
        m = RandomForestClassifier(150, min_samples_leaf=5, n_jobs=-1, random_state=seed,
                                   class_weight="balanced").fit(X[fold != k], y[fold != k])
        acc.append(balanced(y[fold == k], m.predict(X[fold == k])))
    model = RandomForestClassifier(150, min_samples_leaf=5, n_jobs=-1, random_state=seed,
                                   class_weight="balanced").fit(X, y)
    return model, float(np.mean(acc))


def balanced(y, p):
    """Mean of the recall of each class."""
    return float(np.mean([(p[y == k] == k).mean() for k in (False, True) if (y == k).any()]))


def align_chm(A, chm, reach=8):
    """Shift (dx, dy) in metres to add to map coordinates before reading the photo, found by matching sunlit
    crowns and shaded gaps in the near-infrared band with the LiDAR canopy (both high-passed). A, chm on one
    1 m grid. Returns (shift, correlation at the shift, correlation without a shift)."""
    nir = np.nan_to_num(A[3], nan=np.nanmean(A[3]))
    hp = lambda a: a - ndi.uniform_filter(a, 15)
    a, b = hp(chm.astype(float)), hp(nir)
    m = reach
    core = a[m:-m, m:-m]
    best, sh, zero = -2.0, (0.0, 0.0), 0.0
    for di in range(-m, m + 1):
        for dj in range(-m, m + 1):
            q = b[m + di : b.shape[0] - m + di, m + dj : b.shape[1] - m + dj]
            r = float(np.corrcoef(core.ravel(), q.ravel())[0, 1])
            if di == 0 and dj == 0:
                zero = r
            if r > best:
                best, sh = r, (float(dj), float(-di))
    return sh, best, zero


def canopy_prob(model, F):
    ok = np.isfinite(F).all(0)
    p = np.full(F.shape[1:], np.nan, np.float32)
    p[ok] = model.predict_proba(F[:, ok].T)[:, 1]
    return p


def block_mean(a, f):
    ny, nx = a.shape
    py, px = (-ny) % f, (-nx) % f
    a = np.pad(a.astype(float), ((0, py), (0, px)), constant_values=np.nan)
    v = a.reshape(a.shape[0] // f, f, a.shape[1] // f, f).swapaxes(1, 2).reshape(a.shape[0] // f, a.shape[1] // f, -1)
    with np.errstate(invalid="ignore"):
        return np.nanmean(v, -1)


def crown_ndvi(trees, img, tr, shift):
    """Mean NDVI of the inner 60% of each crown in one photo."""
    X, Y, T = N._crown_points(trees, rel=0.6)
    v = N._ndvi(N._sample(img, tr, X + shift[0], Y + shift[1]))
    s = np.bincount(T, np.nan_to_num(v), len(trees))
    n = np.bincount(T, np.isfinite(v), len(trees))
    with np.errstate(invalid="ignore"):
        return np.where(n > 0, s / np.maximum(n, 1), np.nan)


def crown_condition(trees, ndvi_by_year, flight_year=2021, z_weak=-2.0):
    """Adds per-tree `ndvi_z` {year: z} (robust z within leaf habit and photo), `weak_years`, and `condition`:
    'persistently weak' (z below z_weak in 2+ years), 'lost or dead since <flight>' (below -3 in every photo after
    the flight), 'weak once', or 'normal'."""
    leaf = np.array([t.get("leaf", "deciduous") for t in trees])
    tall = np.array([t["height_m"] >= 8 for t in trees])
    Z = {}
    for y, v in ndvi_by_year.items():
        z = np.full(len(trees), np.nan)
        for lf in np.unique(leaf):
            m = leaf == lf
            z[m] = _z(v, m & tall & np.isfinite(v))[m]
        Z[y] = z
    years = sorted(Z)
    after = [y for y in years if y > flight_year]
    for i, t in enumerate(trees):
        zz = {y: (None if not np.isfinite(Z[y][i]) else round(float(Z[y][i]), 2)) for y in years}
        weak = [y for y in years if zz[y] is not None and zz[y] < z_weak]
        t["ndvi_z"], t["weak_years"] = zz, weak
        if after and all(zz[y] is not None and zz[y] < -3 for y in after) and t["height_m"] >= 8:
            t["condition"] = f"lost or dead since {flight_year}"
        elif len(weak) >= 2:
            t["condition"] = "persistently weak"
        elif weak:
            t["condition"] = "weak once"
        else:
            t["condition"] = "normal"
    return trees


def evergreen_winter(trees, z_pale=-2.0):
    """Evergreen crowns in the leaf-off 4-band photo (MassGIS spring 2021): NDVI z-score within each evergreen
    form. Leafless deciduous crowns carry no health signal in a leaf-off photo, but a hemlock or pine that is
    pale next to its own kind may be thinning (hemlock woolly adelgid and needle diseases show this way).
    Adds `winter_z` and, below z_pale, `winter_pale` = True. Needs `treespass forest --ortho` first."""
    v = np.array([(t.get("features") or {}).get("lo_ndvi") for t in trees], float)
    form = np.array([str(t.get("type") or "").split("~")[0] for t in trees])
    ev = np.array([t.get("leaf") == "evergreen" for t in trees])
    tall = np.array([t["height_m"] >= 8 for t in trees])
    n = 0
    for f in np.unique(form[ev]):
        m = ev & (form == f)
        z = _z(v, m & tall & np.isfinite(v))
        for i in np.nonzero(m)[0]:
            if np.isfinite(z[i]):
                trees[i]["winter_z"] = round(float(z[i]), 2)
                trees[i]["winter_pale"] = bool(z[i] < z_pale)
                n += trees[i]["winter_pale"]
    return n


# ---- driver ------------------------------------------------------------------------------------------------

# Literature rate for intact forest, never measured here: live-tree carbon accumulation in Massachusetts forests
# of about 0.74 tonnes of carbon per acre per year (MassWildlife carbon analysis, Hawthorne 2020, FIA based).
GROWTH_TC_AC_YR = 0.74


def run_vintages(run_dir, chm_tif, years=None, anchor=None, cell=10.0, flight_year=2021, drop_min=0.5, log=print):
    """Canopy per photo year, crown condition, and biomass lost and regrown, for a finished forest run.

    chm_tif: the pit-free CHM from `treespass structure` (or any CHM GeoTIFF on the run's CRS).
    years: NAIP years to use (default: every year flown June to September). anchor: the year the canopy
    classifier is trained on (default: the summer year closest to the flight)."""
    import json
    from pathlib import Path

    import rasterio
    from rasterio.transform import Affine

    from . import ecology as E
    from .segment import Grid

    run_dir = Path(run_dir)
    d = json.loads((run_dir / "trees.json").read_text())
    meta, trees = d["meta"], d["trees"]
    crs = meta.get("crs", 6348)
    core = meta["core"]
    g = Grid(core, 1.0)
    with rasterio.open(chm_tif) as src:
        from rasterio.warp import Resampling, reproject

        chm = np.zeros((g.ny, g.nx), np.float32)
        from rasterio.transform import from_origin

        reproject(rasterio.band(src, 1), chm, dst_transform=from_origin(g.x0, g.y1, 1.0, 1.0), dst_crs=src.crs,
                  resampling=Resampling.max)
    avail = summer_years(core, crs)
    summer = [y for y, v in avail.items() if any(ok for _, ok in v)]
    years = sorted(years or summer)
    anchor = anchor or min(summer, key=lambda y: (abs(y - flight_year), -y))
    f = int(round(cell / g.res))
    feats, ndvi, info = {}, {}, {}
    cache = run_dir / "vintages" / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    for y in sorted(set(years) | {anchor}):
        cf = cache / f"naip_{y}.npz"
        if cf.exists():  # photo features from an earlier call on this run
            z = np.load(cf, allow_pickle=False)
            feats[y], ndvi[y] = z["F"].astype(np.float32), z["ndvi"]
            info[y] = json.loads(str(z["info"]))
            continue
        img, tr, ncrs, _ = N.mosaic(core, crs, year=y)
        img = img.astype(np.float32)
        sh, r1, r0 = align_chm(on_grid(img, tr, ncrs, g, crs), chm)
        ndvi[y] = crown_ndvi(trees, img, tr, sh)
        tr2 = Affine(tr.a, tr.b, tr.c - sh[0], tr.d, tr.e, tr.f - sh[1])  # move the photo onto the LiDAR crowns
        A = on_grid(img, tr2, ncrs, g, crs)
        feats[y] = pixel_features(A)
        info[y] = dict(date=[dd for dd, _ in avail.get(y, [])], shift_m=[round(v, 2) for v in sh],
                       chm_corr=[round(r0, 3), round(r1, 3)], res_m=round(abs(tr.a), 2))
        log(f"NAIP {y}: shift {sh}, CHM correlation {r0:.3f} -> {r1:.3f}")
        np.savez_compressed(cf, F=feats[y].astype(np.float16), ndvi=ndvi[y], info=json.dumps(info[y]))
    model, cv = train_canopy(feats[anchor], chm)
    yes, no = chm >= 5.0, chm < 1.0
    frac, agree = {}, {}
    for y in years:
        p = canopy_prob(model, feats[y]) >= 0.5
        lab = yes | no
        ok = lab & np.isfinite(feats[y]).all(0)
        agree[y] = round(balanced(yes[ok], p[ok]), 3)
        frac[y] = block_mean(np.where(np.isfinite(feats[y][0]), p, np.nan), f)
        info[y]["balanced_agreement_with_lidar_2021"] = agree[y]
    lidar_frac = block_mean(chm >= 5.0, f)
    # biomass from the 2021 LiDAR crowns (Jucker et al. 2017), Mg per hectare per cell
    E.tree_biomass(trees)
    agb = E.per_cell(trees, core, cell, "agb_kg") / 1000.0
    agb = agb[: lidar_frac.shape[0], : lidar_frac.shape[1]]
    intact = lidar_frac >= 0.8
    ref = float(np.median(agb[intact])) if intact.any() else float("nan")
    ha = cell * cell / 1e4
    ys = sorted(years)
    # A cell counts as lost between two photo years only if its canopy share falls by at least `drop_min` and
    # stays down in every later photo. A loss before the flight must also show in the 2021 LiDAR (canopy share
    # under 0.5 there); a loss after it must have had LiDAR canopy (0.5 or more) to lose. Single-year dips are
    # what photo-to-photo noise looks like in closed forest, so they are counted separately as the noise floor.
    steps = []
    early = np.zeros_like(lidar_frac, bool)
    loss_year = np.zeros(lidar_frac.shape, np.int16)  # photo year in which a lasting loss first shows
    for i, (a, b) in enumerate(zip(ys[:-1], ys[1:])):
        fa, fb = frac[a], frac[b]
        later = [frac[y] for y in ys[i + 1 :]]
        drop = np.clip(fa - fb, 0, None)
        dip = (fa >= 0.5) & (drop >= drop_min)
        stays = np.all([f <= fa - drop_min for f in later], axis=0)
        # before the flight: the LiDAR no longer sees canopy there; what stood there is estimated from intact stands
        pre = dip & stays & (lidar_frac < 0.5) if a < flight_year else np.zeros_like(dip)
        # after the flight: the LiDAR measured what stood there
        post = dip & stays & (lidar_frac >= 0.5) if b > flight_year else np.zeros_like(dip)
        share = np.clip(drop / np.maximum(lidar_frac, 0.1), 0, 1)
        mg_pre = float((drop[pre] * ref * ha).sum())
        mg_post = float((share[post] * agb[post] * ha).sum())
        lost = pre | post
        early |= pre
        how = []
        if a < flight_year:
            how.append("before the 2021 flight: canopy share lost x median biomass of intact 2021 stands (estimate), "
                       "loss confirmed by the LiDAR")
        if b > flight_year:
            how.append("after the flight: 2021 LiDAR biomass of the cells that lost canopy"
                       + ("; not yet confirmed by a later photo" if b == ys[-1] else ""))
        mg = mg_pre + mg_post
        gained = (fb - fa) >= drop_min
        steps.append(dict(years=f"{a}-{b}", canopy_share=[round(float(np.nanmean(fa)), 3), round(float(np.nanmean(fb)), 3)],
                          ha_lost=round(float(lost.sum() * ha), 2),
                          ha_lost_before_flight=round(float(pre.sum() * ha), 2), ha_lost_after_flight=round(float(post.sum() * ha), 2),
                          biomass_lost_before_flight_mg=round(mg_pre, 1), biomass_lost_after_flight_mg=round(mg_post, 1),
                          ha_dips_not_lasting=round(float((dip & ~lost).sum() * ha), 2),
                          ha_gained_one_year=round(float(gained.sum() * ha), 2), biomass_lost_mg=round(mg, 1), how="; ".join(how)))
        loss_year[lost & (loss_year == 0)] = b
    area_ha = float(np.isfinite(lidar_frac).sum() * ha)
    crown_condition(trees, {y: ndvi[y] for y in years}, flight_year)
    from collections import Counter

    pale = evergreen_winter(trees)
    cond = Counter(t["condition"] for t in trees)
    out = dict(
        years=info, anchor=anchor, canopy_classifier_block_cv_balanced_accuracy=round(cv, 3),
        canopy_share_lidar_2021=round(float(np.nanmean(lidar_frac)), 3),
        agb_mg_ha_mean=round(float(agb.sum() * ha / area_ha), 1), agb_mg_ha_intact_median=round(ref, 1),
        agb_total_mg=round(float(agb.sum() * ha), 0), area_ha=round(area_ha, 1),
        steps=steps,
        regrowth_on_early_losses=dict(cells=int(early.sum()),
                                      agb_mg_ha_2021=round(float(agb[early].mean()), 1) if early.any() else None),
        growth_of_intact_forest=dict(not_measured=True, literature_tC_per_acre_per_year=GROWTH_TC_AC_YR,
                                     source="MassWildlife carbon analysis (Hawthorne 2020), FIA based"),
        crown_condition=dict(cond), evergreen_pale_in_leafoff_photo=int(pale),
        evergreen_pale_and_weak_in_summer=int(sum(1 for t in trees if t.get("winter_pale") and t["condition"] != "normal")),
    )
    od = run_dir / "vintages"
    od.mkdir(exist_ok=True)
    from rasterio.transform import from_origin

    prof = dict(driver="GTiff", count=len(years), dtype="float32", crs=f"EPSG:{crs}", compress="deflate",
                transform=from_origin(g.x0, g.y1, cell, cell), width=lidar_frac.shape[1], height=lidar_frac.shape[0])
    with rasterio.open(od / "canopy_share_by_year.tif", "w", **prof) as dst:
        for i, y in enumerate(years):
            dst.write(frac[y][: prof["height"], : prof["width"]].astype(np.float32), i + 1)
            dst.set_band_description(i + 1, str(y))
    with rasterio.open(od / "loss_year.tif", "w", **{**prof, "count": 1, "dtype": "int16"}) as dst:
        dst.write(loss_year[: prof["height"], : prof["width"]], 1)
    (od / "vintages.json").write_text(json.dumps(out, indent=1))
    meta["vintages"] = {k: out[k] for k in ("anchor", "canopy_classifier_block_cv_balanced_accuracy", "crown_condition")}
    (run_dir / "trees.json").write_text(json.dumps(d))
    log(json.dumps({k: out[k] for k in ("canopy_classifier_block_cv_balanced_accuracy", "agb_mg_ha_mean", "crown_condition")}))
    return out
