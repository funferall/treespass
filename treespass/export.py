"""3D Tiles 1.1 from a Treespass run.

Two layers, each one tileset per season or one tileset:
  trees_<season>/tileset.json  every tree is an instance (EXT_mesh_gpu_instancing) of its type's
                               static asset, scaled to measured crown width and height, with per-tree
                               attributes (EXT_instance_features + EXT_structural_metadata)
  shells/tileset.json          measured crown shells (LOD2): 16 directions x 1 m bands, plus the trunk
Content is cut into square cells; each cell is one GLB.
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import assets, gltf
from .frame import frame as make_frame
from .measure import BAND, NDIR
from .species import FALLBACK

PROPS = ["tid", "type", "type_label", "type_src", "type_conf", "genus", "inv_id", "height_m",
         "crown_base_m", "crown_diam_m", "ground_z", "trunk_src"]


def _table_columns(trees):
    cols = {}
    for k in PROPS:
        v = [t.get(k) for t in trees]
        if k in ("type", "type_label", "type_src", "genus", "inv_id", "trunk_src"):
            cols[k] = ["" if x is None else str(x) for x in v]
        else:
            cols[k] = [np.nan if x is None else float(x) for x in v]
    return cols


def _box(lo, hi):
    c = (lo + hi) / 2
    h = (hi - lo) / 2 + 0.5
    return c.tolist() + [h[0], 0, 0, 0, h[1], 0, 0, 0, h[2]]


def _tileset(out, frame, cells, meta, error=40.0):
    lo = np.min([c["lo"] for c in cells], 0)
    hi = np.max([c["hi"] for c in cells], 0)
    root = dict(transform=frame.transform(), refine="ADD", geometricError=error,
                boundingVolume=dict(box=_box(lo, hi)),
                children=[dict(boundingVolume=dict(box=_box(c["lo"], c["hi"])), geometricError=0,
                               content=dict(uri=c["uri"])) for c in cells])
    ts = dict(asset=dict(version="1.1", generator="Treespass", tilesetVersion=meta.get("version", "")),
              geometricError=error * 4, root=root, extras=dict(treespass=meta))
    (out / "tileset.json").write_text(json.dumps(ts, indent=1))


def shell_mesh(t, enu_base, thin=(1, 1)):
    """Closed crown shell + trunk prism for one tree, in local ENU (z up), around enu_base (trunk foot).
    thin = (keep every n-th height band, every n-th direction) for big areas."""
    E = np.asarray(t["envelope"], float)
    bstep, dstep = thin
    nb0 = len(E)
    if bstep > 1 or dstep > 1:
        E = np.array([E[i:i + bstep].max(0) for i in range(0, nb0, bstep)])
        E = np.array([E[:, j:j + dstep].mean(1) for j in range(0, E.shape[1], dstep)]).T
    nb = len(E)
    NDIR = E.shape[1]
    cbh, H = t["crown_base_m"], t["height_m"]
    ang = (np.arange(NDIR) * dstep + 0.5 * dstep) / (NDIR * dstep) * 2 * np.pi
    cs, sn = np.cos(ang), np.sin(ang)
    zs = cbh + (np.arange(nb) + 0.5) * BAND * bstep
    zs = np.minimum(zs, H - 0.2)
    # crown centre offset: envelope is measured from the trunk axis, as stored
    rings = [np.column_stack([E[i] * cs, E[i] * sn, np.full(NDIR, zs[i])]) for i in range(nb)]
    bottom = np.column_stack([E[0] * 0.55 * cs, E[0] * 0.55 * sn, np.full(NDIR, max(cbh - 0.2, 0.3))])
    V = [np.array([[0, 0, max(cbh - 0.4, 0.2)]]), bottom] + rings + [np.array([[0, 0, H]])]
    V = np.vstack(V)
    nr = nb + 1  # rings incl. bottom
    F = []
    k = np.arange(NDIR)
    k1 = (k + 1) % NDIR
    F.append(np.column_stack([np.zeros(NDIR, int), 1 + k1, 1 + k]))
    for r in range(nr - 1):
        a, b = 1 + r * NDIR, 1 + (r + 1) * NDIR
        F.append(np.column_stack([a + k, a + k1, b + k]))
        F.append(np.column_stack([a + k1, b + k1, b + k]))
    top = len(V) - 1
    a = 1 + (nr - 1) * NDIR
    F.append(np.column_stack([a + k, a + k1, np.full(NDIR, top)]))
    F = np.vstack(F)
    # trunk: 6-sided prism from ground to crown base
    r0 = max(0.12, (t.get("dbh_in") or 0) * 0.0254 / 2) if t.get("dbh_in") else 0.15
    a6 = np.linspace(0, 2 * np.pi, 6, endpoint=False)
    tb = np.column_stack([r0 * np.cos(a6), r0 * np.sin(a6), np.zeros(6)])
    tt = tb + [0, 0, max(cbh, 0.5)]
    o = len(V)
    TV = np.vstack([tb, tt])
    j = np.arange(6)
    j1 = (j + 1) % 6
    TF = np.vstack([np.column_stack([o + j, o + j1, o + 6 + j]), np.column_stack([o + j1, o + 6 + j1, o + 6 + j])])
    return np.vstack([V, TV]) + enu_base, np.vstack([F, TF]), len(V)


def export(run_dir, out_dir, center=None, crs=None, grid=None, geoid=None, cell=500.0,
           seasons=assets.SEASONS, shells=True, seed=2026):
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    data = json.loads((run_dir / "trees.json").read_text())
    trees, meta = data["trees"], data["meta"]
    core = meta["core"]
    if center is None:
        center = ((core[0] + core[2]) / 2, (core[1] + core[3]) / 2)
    fr = make_frame(center, crs or f"EPSG:{meta.get('crs', 6348)}+5703", grid=grid, geoid=geoid)
    P = np.array([[t["trunk_x"], t["trunk_y"], t["ground_z"]] for t in trees])
    enu = fr.enu(P)
    rng = np.random.default_rng(seed)
    yaw = rng.uniform(0, 2 * np.pi, len(trees))
    cid = np.floor((P[:, :2] - [core[0], core[1]]) / cell).astype(int)
    groups = defaultdict(list)
    for i, c in enumerate(map(tuple, cid)):
        groups[c].append(i)
    info = dict(version="0.1", run=meta, center=list(center), frame=fr.metadata(), n_trees=len(trees))
    types = assets.keys_in(trees)
    written = {}
    for season in seasons:
        out = out_dir / f"trees_{season}"
        out.mkdir(parents=True, exist_ok=True)
        cells = []
        for (ci, cj), members in sorted(groups.items()):
            g = gltf.GLB()
            sub = [trees[i] for i in members]
            table = g.property_table("tree", _table_columns(sub))
            meshes = {}
            for ttype in types:
                rows = [r for r, i in enumerate(members) if (trees[i].get("type") or FALLBACK) == ttype]
                if not rows:
                    continue
                if ttype not in meshes:
                    meshes[ttype] = assets.add_asset(g, ttype, season, assets.seed_of(ttype, seed))
                idx = [members[r] for r in rows]
                e = enu[idx]
                T = np.column_stack([e[:, 0], e[:, 2], -e[:, 1]])
                a = yaw[idx]
                R = np.column_stack([np.zeros(len(a)), np.sin(a / 2), np.zeros(len(a)), np.cos(a / 2)])
                d = np.array([max(trees[i]["crown_diam_m"], 1.0) for i in idx])
                h = np.array([max(trees[i]["height_m"], 2.0) for i in idx])
                S = np.column_stack([d, h, d])
                g.instances(meshes[ttype], T, R, S, feature_ids=np.array(rows, float),
                            name=f"{ttype} x{len(rows)}", property_table=table)
            uri = f"cell_{ci}_{cj}.glb"
            g.write(out / uri)
            e = enu[members]
            dmax = max(trees[i]["crown_diam_m"] for i in members) / 2 + 1
            hmax = max(trees[i]["height_m"] for i in members) + 1
            lo = e.min(0) - [dmax, dmax, 1]
            hi = e.max(0) + [dmax, dmax, hmax]
            cells.append(dict(uri=uri, lo=lo, hi=hi))
        _tileset(out, fr, cells, dict(info, layer="trees", season=season))
        written[f"trees_{season}"] = str(out / "tileset.json")
    if shells:
        out = out_dir / "shells"
        out.mkdir(parents=True, exist_ok=True)
        cells = []
        for (ci, cj), members in sorted(groups.items()):
            g = gltf.GLB()
            sub = [trees[i] for i in members]
            table = g.property_table("tree", _table_columns(sub))
            V, F, C, FID = [], [], [], []
            nv = 0
            for r, i in enumerate(members):
                t = trees[i]
                v, f, ncrown = shell_mesh(t, enu[i])
                spec = assets.spec_of(t.get("type") or FALLBACK)
                c = np.tile(spec["summer"], (len(v), 1))
                c[ncrown:] = spec["bark"]
                V.append(v)
                F.append(f + nv)
                C.append(c)
                FID.append(np.full(len(v), r, float))
                nv += len(v)
            V = np.vstack(V)
            F = np.vstack(F)
            # flat-ish shading: split vertices per face for crisp facets would triple size; use smooth normals
            pos = assets.to_yup(V)
            idx = F.reshape(-1).astype(np.uint32)
            nrm = gltf.normals(pos, idx)
            m = g.material("shell", rough=0.95)
            mesh = g.mesh([dict(pos=pos, nrm=nrm, idx=idx, col=np.vstack(C), mat=m, fid=np.concatenate(FID),
                                table=table)], name="crown shells")
            g.node(mesh, name="crown shells")
            uri = f"cell_{ci}_{cj}.glb"
            g.write(out / uri)
            cells.append(dict(uri=uri, lo=V.min(0), hi=V.max(0)))
        _tileset(out, fr, cells, dict(info, layer="shells"))
        written["shells"] = str(out / "tileset.json")
    return written
