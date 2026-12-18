"""A self-contained three.js viewer folder for one run: open index.html from a local web server
(python -m http.server) or publish the folder. Uses the same ENU frame as the 3D Tiles, so eavesdrip
buildings and ground in that frame (y-up GLB) can be dropped in beside the trees."""

import json
import shutil
from pathlib import Path

import numpy as np

from . import assets, gltf
from .export import shell_mesh
from .frame import frame as make_frame
from .species import FALLBACK, label_of

HERE = Path(__file__).resolve().parent


def build(run_dir, out_dir, grid=None, geoid=None, crs=None, extras=(), title=None, seed=2026, ground=None):
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads((run_dir / "trees.json").read_text())
    trees, meta = data["trees"], data["meta"]
    core = meta["core"]
    center = ((core[0] + core[2]) / 2, (core[1] + core[3]) / 2)
    fr = make_frame(center, crs or f"EPSG:{meta.get('crs', 6348)}+5703", grid=grid, geoid=geoid)
    enu = fr.enu(np.array([[t["trunk_x"], t["trunk_y"], t["ground_z"]] for t in trees]))
    yaw = np.random.default_rng(seed).uniform(0, 2 * np.pi, len(trees))
    types = assets.keys_in(trees)
    detail = "high" if len(trees) <= 3000 else "low"  # thousands of instances: lighter models
    for season in assets.SEASONS:
        g = gltf.GLB()
        for k, t in enumerate(types):
            g.node(assets.add_asset(g, t, season, assets.seed_of(t, seed), detail), name=t)
        g.write(out_dir / f"assets_{season}.glb")
    # measured shells, one mesh, feature id per vertex = tree index
    g = gltf.GLB()
    V, F, C, FID, nv = [], [], [], [], 0
    thin = (1, 1) if len(trees) <= 3000 else (3, 2)  # keep big areas loadable in a browser
    for i, t in enumerate(trees):
        v, f, nc = shell_mesh(t, enu[i], thin)
        spec = assets.spec_of(t.get("type") or FALLBACK)
        c = np.tile(spec["summer"], (len(v), 1))
        c[nc:] = spec["bark"]
        V.append(v); F.append(f + nv); C.append(c); FID.append(np.full(len(v), i, float)); nv += len(v)
    pos = assets.to_yup(np.vstack(V))
    idx = np.vstack(F).reshape(-1).astype(np.uint32)
    m = g.material("shell", rough=0.95)
    g.node(g.mesh([dict(pos=pos, nrm=gltf.normals(pos, idx), idx=idx, col=np.vstack(C), mat=m,
                        fid=np.concatenate(FID))], name="shells"), name="shells")
    g.write(out_dir / "shells.glb")
    rows = []
    for i, t in enumerate(trees):
        rows.append(dict(i=i, e=round(float(enu[i, 0]), 2), n=round(float(enu[i, 1]), 2),
                         u=round(float(enu[i, 2]), 2), yaw=round(float(yaw[i]), 3),
                         d=round(max(t["crown_diam_m"], 1.0), 2), h=round(max(t["height_m"], 2.0), 2),
                         cbh=round(t["crown_base_m"], 2), type=t.get("type") or FALLBACK,
                         label=t.get("type_label") or "", src=t.get("type_src") or "",
                         conf=round(t.get("type_conf") or 0, 2), genus=t.get("genus") or "",
                         inv=t.get("inv_id") or "", trunk=t.get("trunk_src") or "",
                         **({"leaf": t["leaf"], "leaf_src": t.get("leaf_src"), "leaf_p": t.get("leaf_p")} if t.get("leaf") else {})))
    labels = {k: label_of(k) for k in types}
    colours = {k: dict(summer=assets.spec_of(k)["summer"], autumn=assets.spec_of(k).get("autumn", assets.spec_of(k)["summer"]))
               for k in types}
    extra_names = []
    if ground:
        ground_glb(ground, core, out_dir / "ground.glb", fr, halo=10.0)
        extra_names.append("ground.glb")
    for p in extras:
        p = Path(p)
        dst = out_dir / p.name
        if p.resolve() != dst.resolve():
            shutil.copy(p, dst)
        extra_names.append(p.name)
    (out_dir / "trees.json").write_text(json.dumps(dict(
        title=title or "Treespass", meta=dict(n=len(trees), core=core, low=meta.get("low"),
                                              frame=fr.metadata()),
        types=types, labels=labels, colours=colours, extras=extra_names, trees=rows), separators=(",", ":")))
    shutil.copy(HERE / "viewer.html", out_dir / "index.html")
    return out_dir


def ground_glb(laz, core, out_path, frame, cell=2.0, halo=0.0):
    """Bare-earth mesh (class 2 points, `cell` m grid, holes filled) in the viewer's ENU frame, y-up GLB."""
    from scipy import ndimage as ndi

    from .lidar import GROUND, read_las

    x0, y0, x1, y1 = core[0] - halo, core[1] - halo, core[2] + halo, core[3] + halo
    P = read_las([laz] if isinstance(laz, (str, Path)) else laz, (x0, y0, x1, y1))
    k = P["classification"] == GROUND
    P = {kk: v[k] for kk, v in P.items()}
    nx, ny = int(np.ceil((x1 - x0) / cell)) + 1, int(np.ceil((y1 - y0) / cell)) + 1
    ix = np.clip(((P["x"] - x0) / cell).round().astype(int), 0, nx - 1)
    iy = np.clip(((P["y"] - y0) / cell).round().astype(int), 0, ny - 1)
    s = np.zeros((ny, nx)); n = np.zeros((ny, nx))
    np.add.at(s, (iy, ix), P["z"]); np.add.at(n, (iy, ix), 1)
    z = np.where(n > 0, s / np.maximum(n, 1), np.nan)
    if np.isnan(z).any():
        _, (r, c) = ndi.distance_transform_edt(np.isnan(z), return_indices=True)
        z = z[r, c]
    gx, gy = np.meshgrid(x0 + np.arange(nx) * cell, y0 + np.arange(ny) * cell)
    enu = frame.enu(np.column_stack([gx.ravel(), gy.ravel(), z.ravel()]))
    k = np.arange(nx * ny).reshape(ny, nx)
    a, b, c_, d = k[:-1, :-1].ravel(), k[:-1, 1:].ravel(), k[1:, :-1].ravel(), k[1:, 1:].ravel()
    idx = np.column_stack([a, b, c_, b, d, c_]).reshape(-1).astype(np.uint32)
    pos = assets.to_yup(enu)
    nrm = gltf.normals(pos, idx)
    shade = np.clip(0.75 + 0.35 * nrm[:, 1] - 0.3, 0.3, 1.0)[:, None]
    col = np.clip(np.array([0.42, 0.37, 0.28]) * shade, 0, 1)
    g = gltf.GLB()
    g.node(g.mesh([dict(pos=pos, nrm=nrm, idx=idx, col=col, mat=g.material("ground", rough=1.0))], name="ground"), name="ground")
    g.write(out_path)
    return out_path
