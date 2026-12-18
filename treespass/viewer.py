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
from .species import FALLBACK, TYPES

HERE = Path(__file__).resolve().parent


def build(run_dir, out_dir, grid=None, geoid=None, crs=None, extras=(), title=None, seed=2026):
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads((run_dir / "trees.json").read_text())
    trees, meta = data["trees"], data["meta"]
    core = meta["core"]
    center = ((core[0] + core[2]) / 2, (core[1] + core[3]) / 2)
    fr = make_frame(center, crs or f"EPSG:{meta.get('crs', 6348)}+5703", grid=grid, geoid=geoid)
    enu = fr.enu(np.array([[t["trunk_x"], t["trunk_y"], t["ground_z"]] for t in trees]))
    yaw = np.random.default_rng(seed).uniform(0, 2 * np.pi, len(trees))
    types = list(TYPES) + [FALLBACK]
    for season in assets.SEASONS:
        g = gltf.GLB()
        for k, t in enumerate(types):
            g.node(assets.add_asset(g, t, season, seed + k), name=t)
        g.write(out_dir / f"assets_{season}.glb")
    # measured shells, one mesh, feature id per vertex = tree index
    g = gltf.GLB()
    V, F, C, FID, nv = [], [], [], [], 0
    for i, t in enumerate(trees):
        v, f, nc = shell_mesh(t, enu[i])
        spec = assets.SPEC.get(t.get("type") or FALLBACK, assets.SPEC[FALLBACK])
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
                         inv=t.get("inv_id") or "", trunk=t.get("trunk_src") or ""))
    labels = {k: v[0] for k, v in TYPES.items()}
    labels[FALLBACK] = "Other or unsure"
    colours = {k: dict(summer=assets.SPEC[k]["summer"], autumn=assets.SPEC[k].get("autumn", assets.SPEC[k]["summer"]))
               for k in types}
    extra_names = []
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
