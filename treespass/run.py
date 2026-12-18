"""One area: points -> segments -> measured trees -> species type. Writes trees.json, trees.gpkg, features.csv."""

import json
import time
from pathlib import Path

import numpy as np

from . import measure as M
from . import segment as S
from . import species as SP
from .lidar import GROUND, read_las


def load_inventory(path, crs, box, genus_field="genus", id_field=None, dbh_field=None):
    """Inventory points in the working CRS inside box. Returns dict(xy, genus, id, dbh_in)."""
    import geopandas as gpd

    t = gpd.read_file(path).to_crs(crs)
    x, y = t.geometry.x.values, t.geometry.y.values
    m = (x >= box[0]) & (x < box[2]) & (y >= box[1]) & (y < box[3])
    t = t[m]
    return dict(
        xy=np.c_[x[m], y[m]],
        genus=t[genus_field].astype(str).values if genus_field in t else np.array([""] * m.sum()),
        id=t[id_field].astype(str).values if id_field and id_field in t else np.arange(m.sum()).astype(str),
        dbh_in=t[dbh_field].astype(float).values if dbh_field and dbh_field in t else np.full(m.sum(), np.nan),
    )


def crown_polygon(lab, g, k, r0, r1, c0, c1):
    from shapely.geometry import Polygon
    from skimage.measure import find_contours

    sub = np.pad(lab[r0:r1, c0:c1] == k, 1).astype(float)
    cs = find_contours(sub, 0.5)
    if not cs:
        return None
    c = max(cs, key=len)
    rr, cc = c[:, 0] - 1 + r0, c[:, 1] - 1 + c0
    xs = g.x0 + (cc + 0.5) * g.res
    ys = g.y1 - (rr + 0.5) * g.res
    p = Polygon(np.c_[xs, ys])
    return p.buffer(0).simplify(0.25) if p.is_valid or p.buffer(0).area > 0 else None


def run(laz, out, core, halo=30.0, low="under", inventory=None, model=None, crs=6348, min_points=15, log=print,
        method="urban", params=None, surface=None):
    t0 = time.time()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    box = (core[0] - halo, core[1] - halo, core[2] + halo, core[3] + halo)
    P = read_las([laz] if isinstance(laz, (str, Path)) else laz, box)
    inv = load_inventory(inventory["path"], crs, box, **inventory.get("fields", {})) if inventory else None
    seeds = inv["xy"] if inv is not None else None
    g, ground, h, lab, tree, hag, markers = S.segment(P, box, low=low, seeds=seeds, method=method, params=params,
                                                     surface=surface or S.SURFACE[method])
    o, st, labs = S.tree_points(P, g, lab, tree, hag)
    cell_area = np.bincount(lab.ravel(), minlength=len(markers) + 1) * g.res**2
    # leaf-off penetration under each crown: share of all returns and of first returns that reach the ground
    pr, pc = g.rc(P["x"], P["y"])
    pl = lab[pr, pc]
    isg = P["classification"] == GROUND
    first = P["return_number"] == 1
    nl = len(markers) + 1
    pen_all = np.bincount(pl, isg, nl) / np.maximum(np.bincount(pl, None, nl), 1)
    pen_first = np.bincount(pl[first], isg[first], nl) / np.maximum(np.bincount(pl[first], None, nl), 1)
    objs = ndi_objects(lab)
    trees, used = [], set()
    for li, k in enumerate(labs):
        idx = o[st[li] : st[li + 1]]
        if len(idx) < min_points:
            continue
        m = markers[k - 1]
        pts = {f: P[f][idx] for f in ("x", "y", "z", "intensity", "return_number", "number_of_returns", "classification")}
        pts["hag"] = hag[idx]
        seed = m["seed"]
        trunk = inv["xy"][seed] if seed >= 0 else None
        r = M.measure(pts, cell_area[k], trunk)
        r["features"].update(pen_all=float(pen_all[k]), pen_first=float(pen_first[k]))
        tx, ty = r["trunk_xy"]
        if not (core[0] <= tx < core[2] and core[1] <= ty < core[3]):
            continue  # owned by a neighbouring tile
        if r["height"] < 3.0 and seed < 0:
            continue
        sl = objs[k - 1]
        poly = crown_polygon(lab, g, k, sl[0].start, sl[0].stop, sl[1].start, sl[1].stop) if sl else None
        gr, gc = g.rc(np.array([tx]), np.array([ty]))
        rec = dict(
            tid=len(trees), seed=int(seed), trunk_x=float(tx), trunk_y=float(ty),
            ground_z=float(ground[gr[0], gc[0]]), height_m=r["height"], crown_base_m=r["cbh"],
            crown_diam_m=r["diam"], crown_major_m=r["d_major"], crown_minor_m=r["d_minor"],
            crown_cx=float(r["crown_center"][0]), crown_cy=float(r["crown_center"][1]),
            lean_deg=r["lean_deg"], lean_dir_deg=r["lean_dir_deg"], trunk_src=r["trunk_src"],
            n_points=int(len(idx)), envelope=np.round(r["envelope"], 2).tolist(), features=r["features"],
            crown_wkt=poly.wkt if poly is not None and not poly.is_empty else None,
        )
        if seed >= 0:
            used.add(seed)
        trees.append(rec)
    # inventory genus: seeded trees take their own record; others the nearest unused record within 3 m
    if inv is not None:
        from scipy.spatial import cKDTree

        T = cKDTree(inv["xy"])
        for t in trees:
            s = t["seed"]
            if s < 0:
                d, j = T.query([t["trunk_x"], t["trunk_y"]])
                if d <= 3.0 and j not in used:
                    s = int(j)
                    used.add(s)
            if s >= 0:
                t.update(inv_id=str(inv["id"][s]), genus=str(inv["genus"][s]), dbh_in=float(inv["dbh_in"][s]))
    SP.assign(trees, model)
    meta = dict(
        laz=str(laz), core=list(core), halo=halo, low=low, crs=crs, n_points=int(len(P["x"])),
        method=method, surface=surface or S.SURFACE[method], n_tree_points=int(tree.sum()), n_trees=len(trees), n_markers=len(markers),
        n_inventory=int(len(inv["xy"])) if inv is not None else 0, seconds=round(time.time() - t0, 1),
    )
    (out / "trees.json").write_text(json.dumps(dict(meta=meta, trees=trees)))
    write_gpkg(trees, out / "trees.gpkg", crs)
    log(f"{meta['n_trees']} trees from {meta['n_points']:,} points in {meta['seconds']} s")
    return meta, trees


def retype(run_dir, model_path):
    """Assign species types again with a (new) model, e.g. after adding NAIP colour. Rewrites trees.json/.gpkg."""
    from collections import Counter

    p = Path(run_dir) / "trees.json"
    d = json.loads(p.read_text())
    model = SP.TypeModel.load(model_path)
    missing = [f for f in model.features if f.startswith("n_")]
    if missing and "naip" not in d["meta"]:
        raise ValueError("This model uses NAIP colour: run `python -m treespass naip` on the run first")
    SP.assign(d["trees"], model)
    d["meta"]["model"] = str(model_path)
    p.write_text(json.dumps(d))
    write_gpkg(d["trees"], Path(run_dir) / "trees.gpkg", d["meta"]["crs"])
    return {f"{s}:{k}": n for (s, k), n in Counter((t["type_src"], t["type"]) for t in d["trees"]).most_common()}


def forest(run_dir, ortho=None, leaf_model=None, log=print):
    """Forest pass on a run: leaf-off photo colour (if given), evergreen or deciduous per tree, and a forest tree
    model per tree from its leaf habit and crown shape. Rewrites trees.json/.gpkg."""
    from collections import Counter

    run_dir = Path(run_dir)
    if ortho:
        from .leafoff import add_to_run

        add_to_run(run_dir, ortho, log=log)
    p = run_dir / "trees.json"
    d = json.loads(p.read_text())
    model = SP.LeafModel.load(leaf_model) if leaf_model else None
    info = SP.assign_leaf_mixture(d["trees"], model)
    SP.assign_forest(d["trees"])
    d["meta"]["leaf"] = info
    p.write_text(json.dumps(d))
    write_gpkg(d["trees"], run_dir / "trees.gpkg", d["meta"]["crs"])
    leaf = Counter(t["leaf"] for t in d["trees"])
    forms = Counter(t["type_label"] for t in d["trees"])
    log(f"leaf: {dict(leaf)}; forms: {dict(forms.most_common())}")
    return dict(leaf=dict(leaf), forms=dict(forms), mixture=info)


def ndi_objects(lab):
    from scipy import ndimage as ndi

    return ndi.find_objects(lab)


ATTRS = ["tid", "inv_id", "genus", "type", "type_label", "type_src", "type_conf", "height_m", "crown_base_m",
         "crown_diam_m", "crown_major_m", "crown_minor_m", "lean_deg", "lean_dir_deg", "ground_z", "n_points",
         "trunk_src", "dbh_in", "leaf", "leaf_src", "leaf_p"]


def write_gpkg(trees, path, crs):
    import geopandas as gpd
    from shapely import wkt
    from shapely.geometry import Point

    if not trees:
        return
    rows = [{a: t.get(a) for a in ATTRS} for t in trees]
    pts = gpd.GeoDataFrame(rows, geometry=[Point(t["trunk_x"], t["trunk_y"]) for t in trees], crs=crs)
    path = Path(path)
    if path.exists():
        path.unlink()
    pts.to_file(path, layer="trees", driver="GPKG")
    cr = [(r, wkt.loads(t["crown_wkt"])) for r, t in zip(rows, trees) if t.get("crown_wkt")]
    if cr:
        gpd.GeoDataFrame([r for r, _ in cr], geometry=[p for _, p in cr], crs=crs).to_file(
            path, layer="crowns", driver="GPKG"
        )
