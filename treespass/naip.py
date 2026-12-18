"""Leaf-on colour from NAIP (USDA, 4-band RGBN, summer) through Microsoft Planetary Computer.

The LiDAR is leaf-off, so colour in leaf is the strongest extra clue to the species type (the Cambridge genus
work found the same). NAIP is orthorectified to the ground, so crowns lean and quads carry metres of offset:
each area is aligned by the shift that puts the most NDVI inside the LiDAR crowns.
Needs planetarycomputer.microsoft.com and naipeuwest.blob.core.windows.net."""

import os

import numpy as np

STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
TOKEN = "https://planetarycomputer.microsoft.com/api/sas/v1/token/naip"
RADII = (1.5, 3.0)
NAMES = ([f"n_{b}_{s}" for s in ("c", "r15", "r3") for b in ("R", "G", "B", "N", "ndvi", "gr", "br")]
         + [f"n_{b}std_{s}" for s in ("c", "r3") for b in ("N", "ndvi", "br")] + ["n_dark_c", "n_hue_c", "n_sat_c"])


def _ll_box(box, crs):
    from pyproj import Transformer

    tr = Transformer.from_crs(crs, 4326, always_xy=True)
    xs, ys = tr.transform([box[0], box[2], box[0], box[2]], [box[1], box[1], box[3], box[3]])
    return [min(xs), min(ys), max(xs), max(ys)]


def find_items(box, crs, year=None, near=2021):
    """NAIP items covering box: the given year, else the year closest to `near` (the LiDAR flight)."""
    import requests

    S = requests.Session()
    items = S.post(STAC, json={"collections": ["naip"], "bbox": _ll_box(box, crs), "limit": 200}, timeout=60).json()["features"]
    if not items:
        raise ValueError("No NAIP over this box")
    years = sorted({int(i["properties"]["datetime"][:4]) for i in items})
    y = year or min(years, key=lambda v: (abs(v - near), -v))
    items = [i for i in items if i["properties"]["datetime"].startswith(str(y))]
    seen = {}
    for it in sorted(items, key=lambda i: not i["id"].startswith("ma_")):
        seen.setdefault(os.path.basename(it["assets"]["image"]["href"]), it)
    tok = S.get(TOKEN, timeout=60).json()["token"]
    return y, list(seen.values()), tok


def mosaic(box, crs, year=None, near=2021, res=None):
    """Read NAIP over box (in crs) into one array (4, H, W) uint8 on the NAIP grid. Returns (img, transform, crs, year)."""
    import rasterio
    from rasterio.merge import merge
    from rasterio.warp import transform_bounds

    os.environ.setdefault("CURL_CA_BUNDLE", os.path.expanduser("~/.ccr/ca-bundle.crt")) if os.path.exists(
        os.path.expanduser("~/.ccr/ca-bundle.crt")) else None
    y, items, tok = find_items(box, crs, year, near)
    srcs = [rasterio.open(f"/vsicurl/{it['assets']['image']['href']}?{tok}") for it in items]
    try:
        b = transform_bounds(f"EPSG:{crs}" if isinstance(crs, int) else crs, srcs[0].crs, *box)
        img, tr = merge(srcs, bounds=b, res=res)
        return img[:4], tr, srcs[0].crs, y
    finally:
        for s in srcs:
            s.close()


def _sample(img, tr, x, y):
    """Nearest-pixel values (bands, n) at map points; NaN outside."""
    inv = ~tr
    col, row = inv * (np.asarray(x), np.asarray(y))
    col, row = np.floor(col).astype(int), np.floor(row).astype(int)
    ok = (row >= 0) & (row < img.shape[1]) & (col >= 0) & (col < img.shape[2])
    out = np.full((img.shape[0], len(col)), np.nan, np.float32)
    out[:, ok] = img[:, row[ok], col[ok]]
    return out


def _crown_points(trees, rel=0.6, step=0.6, cap=400):
    """Sample points inside each crown: a disk of rel x crown radius around the crown centre."""
    X, Y, T = [], [], []
    for k, t in enumerate(trees):
        r = max(0.6, rel * t["crown_diam_m"] / 2)
        g = np.arange(-r, r + 1e-6, step)
        gx, gy = np.meshgrid(g, g)
        m = gx**2 + gy**2 <= r * r
        px, py = gx[m], gy[m]
        if len(px) > cap:
            sel = np.linspace(0, len(px) - 1, cap).astype(int)
            px, py = px[sel], py[sel]
        X.append(t["crown_cx"] + px)
        Y.append(t["crown_cy"] + py)
        T.append(np.full(len(px), k))
    return np.concatenate(X), np.concatenate(Y), np.concatenate(T)


def _ndvi(v):
    return (v[3] - v[0]) / (v[3] + v[0] + 1)


def align(trees, img, tr, reach=6.0, step=0.6):
    """Shift (dx, dy) in metres to add to map coordinates before sampling NAIP, chosen to maximise the
    NDVI contrast between crown centres and a ring just outside the crowns."""
    if len(trees) < 20:
        return (0.0, 0.0), 0.0
    big = [t for t in trees if t["crown_diam_m"] >= 4][:600] or trees[:600]
    X, Y, _ = _crown_points(big, rel=0.5, step=0.6, cap=60)
    ang = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    RX = np.concatenate([t["crown_cx"] + (t["crown_diam_m"] / 2 + 2.0) * np.cos(ang) for t in big])
    RY = np.concatenate([t["crown_cy"] + (t["crown_diam_m"] / 2 + 2.0) * np.sin(ang) for t in big])
    best, base, sh = -9, None, (0.0, 0.0)
    for dy in np.arange(-reach, reach + 1e-6, step):
        for dx in np.arange(-reach, reach + 1e-6, step):
            a = np.nanmean(_ndvi(_sample(img, tr, X + dx, Y + dy)))
            b = np.nanmean(_ndvi(_sample(img, tr, RX + dx, RY + dy)))
            s = a - b
            if dx == 0 and dy == 0:
                base = s
            if s > best:
                best, sh = s, (float(dx), float(dy))
    return sh, float(best - (base or 0))


def features(trees, img, tr, shift=(0.0, 0.0)):
    """Per-tree NAIP colour features (dict name -> value), NaN where NAIP doesn't cover the tree."""
    out = np.full((len(trees), len(NAMES)), np.nan, np.float32)
    if not trees:
        return out
    X, Y, T = _crown_points(trees, rel=0.7)
    V = _sample(img, tr, X + shift[0], Y + shift[1]).astype(np.float32)
    cx = np.array([t["crown_cx"] for t in trees]) + shift[0]
    cy = np.array([t["crown_cy"] for t in trees]) + shift[1]
    for k in range(len(trees)):
        rows = []
        v = V[:, T == k]
        disks = [v]
        for r in RADII:
            g = np.arange(-r, r + 1e-6, 0.6)
            gx, gy = np.meshgrid(g, g)
            m = gx**2 + gy**2 <= r * r
            disks.append(_sample(img, tr, cx[k] + gx[m], cy[k] + gy[m]))
        stats = []
        for d in disks:
            if d.shape[1] == 0 or np.isnan(d).all():
                stats.append([np.nan] * 7)
                continue
            nd = _ndvi(d)
            br = d[:3].mean(0)
            stats.append([*np.nanmean(d, 1), np.nanmean(nd), np.nanmean(d[1] / (d[0] + 1)), np.nanmean(br)])
        rows = stats[0] + stats[1] + stats[2]
        for d in (disks[0], disks[2]):
            if d.shape[1] == 0 or np.isnan(d).all():
                rows += [np.nan] * 3
            else:
                rows += [np.nanstd(d[3]), np.nanstd(_ndvi(d)), np.nanstd(d[:3].mean(0))]
        if v.shape[1] and not np.isnan(v).all():
            br = v[:3].mean(0)
            mx, mn = v[:3].max(0), v[:3].min(0)
            sat = np.where(mx > 0, (mx - mn) / (mx + 1e-6), 0)
            # hue angle of the mean colour (degrees)
            mr, mg, mb = np.nanmean(v[:3], 1)
            hue = np.degrees(np.arctan2(np.sqrt(3) * (mg - mb), 2 * mr - mg - mb)) % 360
            rows += [np.nanmean(br < 45), hue, np.nanmean(sat)]
        else:
            rows += [np.nan] * 3
        out[k] = rows
    return out


def add_to_run(run_dir, year=None, near=2021, log=print):
    """Fetch NAIP for a finished run, align it, and store n_* features in trees.json."""
    import json
    from pathlib import Path

    p = Path(run_dir) / "trees.json"
    d = json.loads(p.read_text())
    meta, trees = d["meta"], d["trees"]
    c = meta["core"]
    box = (c[0] - 15, c[1] - 15, c[2] + 15, c[3] + 15)
    img, tr, ncrs, y = mosaic(box, meta.get("crs", 6348), year, near)
    img = img.astype(np.float32)
    sh, gain = align(trees, img, tr)
    if gain < 0.05:  # weak peak: trust the photo's own position
        sh = (0.0, 0.0)
    F = features(trees, img, tr, sh)
    for t, row in zip(trees, F):
        t["naip"] = {n: (None if not np.isfinite(v) else round(float(v), 4)) for n, v in zip(NAMES, row)}
    meta["naip"] = dict(year=y, shift_m=sh, align_gain=round(gain, 4), crs=str(ncrs))
    p.write_text(json.dumps(d))
    log(f"{Path(run_dir).name}: NAIP {y}, shift {sh}, gain {gain:.3f}")
    return meta["naip"]
