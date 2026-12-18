"""Per-tree measurements from its own points: position, size, crown shape in 16 directions, lean, features."""

import numpy as np

NDIR = 16
BAND = 1.0  # metres
FEATURES = [
    "height_m", "crown_base_m", "cbh_ratio", "crown_diam_m", "diam_height_ratio", "crown_area_m2",
    "elong", "n_points", "pts_per_m2", "frac_single", "frac_first", "mean_nret", "frac_low",
    "frac_high", "int_mean", "int_std", "int_p90", "lean_deg", "top_flat", "asym",
    *[f"vprof_{i}" for i in range(10)], *[f"rprof_{i}" for i in range(5)],
    "r25", "r50", "r75", "z_rmax", "skew_z", "kurt_z", "hull_fill", "pen_all", "pen_first",
]


def envelope(dx, dy, h, cbh, top):
    """Crown radius per (1 m band from crown base to top) x 16 directions, from the trunk axis.
    95th percentile of radial distance in each cell; empty cells filled from neighbours, then lightly smoothed."""
    nb = max(1, int(np.ceil((top - cbh) / BAND)))
    ang = (np.arctan2(dy, dx) % (2 * np.pi)) / (2 * np.pi) * NDIR
    s = np.minimum(ang.astype(int), NDIR - 1)
    b = np.clip(((h - cbh) / BAND).astype(int), 0, nb - 1)
    rad = np.hypot(dx, dy)
    E = np.full((nb, NDIR), np.nan)
    m = h >= cbh - 0.5
    key = b[m] * NDIR + s[m]
    if m.any():
        o = np.argsort(key)
        ks, st = np.unique(key[o], return_index=True)
        st = np.r_[st, len(o)]
        rv = rad[m][o]
        for k, a, z in zip(ks, st[:-1], st[1:]):
            E.flat[k] = np.percentile(rv[a:z], 95) if z - a > 2 else rv[a:z].max()
    # fill gaps: per band from sector neighbours (circular), then from bands above/below
    for i in range(nb):
        row = E[i]
        if np.isfinite(row).sum() >= 2:
            idx = np.where(np.isfinite(row))[0]
            xs = np.r_[idx - NDIR, idx, idx + NDIR]
            E[i] = np.interp(np.arange(NDIR), xs, np.r_[row[idx], row[idx], row[idx]])
    for j in range(NDIR):
        col = E[:, j]
        ok = np.isfinite(col)
        if ok.sum() >= 1:
            E[:, j] = np.interp(np.arange(nb), np.where(ok)[0], col[ok])
    E = np.nan_to_num(E, nan=np.nanmedian(E) if np.isfinite(E).any() else 0.5)
    # light smoothing (circular in direction, linear in height)
    Es = (np.roll(E, 1, 1) + 2 * E + np.roll(E, -1, 1)) / 4
    if nb >= 3:
        Es[1:-1] = (Es[:-2] + 2 * Es[1:-1] + Es[2:]) / 4
    return np.maximum(Es, 0.3)


def measure(pts, cells_area, trunk_xy=None, res=0.5):
    """pts: dict of arrays x, y, z, hag, intensity, return_number, number_of_returns, classification.
    trunk_xy: known trunk position (inventory), else estimated from the lowest returns."""
    x, y, h = pts["x"], pts["y"], pts["hag"]
    n = len(x)
    it = int(np.argmax(h))
    top_xy = np.array([x[it], y[it]])
    H = float(h[it])
    if trunk_xy is None:
        low = h < max(0.35 * H, 2.5)
        if low.sum() >= 5:
            trunk_xy = np.array([np.median(x[low]), np.median(y[low])])
            # trunks rarely sit outside the crown core: pull back toward the top if far out
            v = trunk_xy - top_xy
            dd = np.hypot(*v)
            if dd > 0.25 * H:
                trunk_xy = top_xy + v * (0.25 * H / dd)
            trunk_src = "lowest returns"
        else:
            trunk_xy, trunk_src = top_xy.copy(), "tree top"
    else:
        trunk_xy, trunk_src = np.asarray(trunk_xy, float), "inventory"
    dx, dy = x - trunk_xy[0], y - trunk_xy[1]
    rad = np.hypot(dx, dy)
    hz = h[h > 1.5]
    cbh = float(np.clip(np.percentile(hz, 5) if len(hz) > 5 else 0.3 * H, 1.0, 0.8 * H))
    E = envelope(dx, dy, h, cbh, H)
    # 2D crown: principal axes of points above crown base
    cm = h >= cbh
    X = np.c_[x[cm], y[cm]] if cm.sum() >= 3 else np.c_[x, y]
    cen = X.mean(0)
    if len(X) >= 3:
        w, V = np.linalg.eigh(np.cov((X - cen).T))
        proj = (X - cen) @ V
        ext = np.percentile(proj, 97.5, 0) - np.percentile(proj, 2.5, 0)
        d_major, d_minor = float(ext[1]), float(ext[0])
    else:
        d_major = d_minor = 1.0
    diam = 0.5 * (d_major + d_minor)
    lean_v = cen - trunk_xy
    lean_deg = float(np.degrees(np.arctan2(np.hypot(*lean_v), max(H - cbh / 2, 1.0))))
    area = float(cells_area)
    cls = pts["classification"]
    rn, nr = pts["return_number"], pts["number_of_returns"]
    inten = pts["intensity"].astype(float)
    vb = np.clip((h / max(H, 1e-3) * 10).astype(int), 0, 9)
    vprof = np.bincount(vb, minlength=10) / n
    rmax = max(rad.max(), 1e-3)
    rprof = np.bincount(np.clip((rad / rmax * 5).astype(int), 0, 4), minlength=5) / n
    prof = E.max(1)
    nb = len(prof)
    q = lambda f: float(prof[min(nb - 1, int(f * nb))] / max(prof.max(), 1e-3))
    hn = (h - h.mean()) / (h.std() + 1e-6)
    top_flat = float((h > H - 1.0).sum() / max(n, 1))
    asym = float(E.mean(0).std() / max(E.mean(), 1e-3))
    hull_fill = float(n / max(area * (H - cbh + 1), 1))
    feat = dict(
        height_m=H, crown_base_m=cbh, cbh_ratio=cbh / max(H, 1e-3), crown_diam_m=diam,
        diam_height_ratio=diam / max(H, 1e-3), crown_area_m2=area, elong=d_minor / max(d_major, 1e-3),
        n_points=n, pts_per_m2=n / max(area, 0.25), frac_single=float((nr == 1).mean()),
        frac_first=float((rn == 1).mean()), mean_nret=float(nr.mean()), frac_low=float((cls == 3).mean()),
        frac_high=float((cls == 5).mean()), int_mean=float(inten.mean()), int_std=float(inten.std()),
        int_p90=float(np.percentile(inten, 90)), lean_deg=lean_deg, top_flat=top_flat, asym=asym,
        r25=q(0.25), r50=q(0.5), r75=q(0.75), z_rmax=float((np.argmax(prof) + 0.5) / nb),
        skew_z=float((hn**3).mean()), kurt_z=float((hn**4).mean()), hull_fill=hull_fill,
    )
    for i in range(10):
        feat[f"vprof_{i}"] = float(vprof[i])
    for i in range(5):
        feat[f"rprof_{i}"] = float(rprof[i])
    return dict(
        trunk_xy=trunk_xy, trunk_src=trunk_src, top_xy=top_xy, height=H, cbh=cbh, envelope=E,
        crown_center=cen, d_major=d_major, d_minor=d_minor, diam=diam, lean_deg=lean_deg,
        lean_dir_deg=float(np.degrees(np.arctan2(lean_v[1], lean_v[0]))), features=feat,
    )
