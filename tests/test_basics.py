import json

import numpy as np
import pytest

from treespass import assets, gltf, segment
from treespass.export import shell_mesh
from treespass.measure import NDIR
from treespass.species import FALLBACK, TYPES, type_of_genus


def test_genus_types():
    assert type_of_genus("Acer") == "maple"
    assert type_of_genus("Gleditsia") == "locust"
    assert type_of_genus("Nonesuch") == FALLBACK
    assert len(TYPES) == 12


@pytest.mark.parametrize("ttype", list(TYPES) + [FALLBACK])
def test_assets_fit_unit_box(ttype):
    for season in ("summer", "winter"):
        prims, tris = assets.build_mesh(assets.SPEC[ttype], season, seed=1)
        P = np.vstack([p["pos"] for p in prims])
        assert P[:, 2].min() >= -0.05 and P[:, 2].max() <= 1.1
        assert np.abs(P[:, :2]).max() <= 0.65
        assert 500 < tris < 25000
        names = [p["name"] for p in prims]
        bare = season == "winter" and not assets.SPEC[ttype].get("evergreen")
        assert ("foliage" in names) != bare


def test_glb_roundtrip(tmp_path):
    g = gltf.GLB()
    m = assets.add_asset(g, "maple", "summer", 0)
    table = g.property_table("tree", {"tid": [0.0, 1.0], "type": ["maple", "maple"]})
    g.instances(m, [[0, 0, 0], [5, 0, 5]], [[0, 0, 0, 1]] * 2, [[4, 8, 4]] * 2, feature_ids=[0, 1], property_table=table)
    g.write(tmp_path / "a.glb")
    js, b = gltf.read_glb(tmp_path / "a.glb")
    assert "EXT_mesh_gpu_instancing" in js["extensionsUsed"]
    assert js["extensions"]["EXT_structural_metadata"]["propertyTables"][0]["count"] == 2
    assert len(b) == js["buffers"][0]["byteLength"]


def test_shell_is_closed_and_outward():
    E = np.full((4, NDIR), 2.0)
    t = dict(envelope=E.tolist(), crown_base_m=3.0, height_m=8.0, dbh_in=10)
    V, F, nc = shell_mesh(t, np.zeros(3))
    Fc = F[np.all(F < nc, axis=1)]
    # signed volume of the crown part is positive (faces point outward)
    vol = np.einsum("ij,ij->i", V[Fc[:, 0]], np.cross(V[Fc[:, 1]], V[Fc[:, 2]])).sum() / 6
    assert vol > 0
    # every crown edge is shared by exactly two faces
    e = np.sort(np.vstack([Fc[:, [0, 1]], Fc[:, [1, 2]], Fc[:, [2, 0]]]), axis=1)
    _, cnt = np.unique(e, axis=0, return_counts=True)
    assert (cnt == 2).all()


def _synthetic():
    rng = np.random.default_rng(0)
    pts = []
    gx, gy = np.meshgrid(np.arange(0, 40, 0.3), np.arange(0, 40, 0.3))
    pts.append(np.c_[gx.ravel(), gy.ravel(), np.zeros(gx.size), np.full(gx.size, 2)])
    for cx, cy, h, r in [(12, 20, 14, 4.0), (28, 20, 10, 3.0)]:
        n = 4000
        u = rng.uniform(-1, 1, (n, 3))
        u = u[np.linalg.norm(u, axis=1) <= 1]
        z = h - r + u[:, 2] * r
        pts.append(np.c_[cx + u[:, 0] * r, cy + u[:, 1] * r, z, np.full(len(u), 5)])
    A = np.vstack(pts)
    n = len(A)
    return dict(x=A[:, 0], y=A[:, 1], z=A[:, 2], classification=A[:, 3].astype(np.uint8),
                intensity=np.full(n, 100), return_number=np.ones(n, np.uint8), number_of_returns=np.ones(n, np.uint8))


def test_segment_finds_two_trees():
    P = _synthetic()
    g, ground, h, lab, tree, hag, markers = segment.segment(P, (0, 0, 40, 40), low="none")
    big = [k for k in range(1, lab.max() + 1) if (lab == k).sum() * g.res**2 > 10]
    assert len(big) == 2
    assert abs(float(np.median(ground))) < 0.05


def test_naip_features_on_synthetic_image():
    import numpy as np
    from affine import Affine
    from treespass import naip
    from treespass.species import feature_matrix
    # 4-band image, 1 m pixels, north-up, a bright-NIR disc of radius 4 m around (20, 20)
    img = np.full((4, 40, 40), 60.0, np.float32)
    yy, xx = np.mgrid[0:40, 0:40]
    img[3][(xx + 0.5 - 20) ** 2 + (39.5 - yy - 20) ** 2 < 4] = 200.0
    tr = Affine(1.0, 0.0, 0.0, 0.0, -1.0, 40.0)
    trees = [dict(crown_cx=20.0, crown_cy=20.0, crown_diam_m=4.0, features={"h": 10.0})]
    f = naip.features(trees, img, tr)
    assert f.shape == (1, len(naip.NAMES))
    trees[0]["naip"] = dict(zip(naip.NAMES, map(float, f[0])))
    F = feature_matrix(trees, ["h", "n_ndvi_c", "n_ndvi_r3"])
    assert F[0, 0] == 10.0
    assert F[0, 1] > 0.3 > F[0, 2]  # green inside the crown, diluted over the 3 m disk


@pytest.mark.parametrize("key", assets.all_keys()[len(TYPES) + 1:])
def test_forest_assets(key):
    spec = assets.spec_of(key)
    for season, detail in (("summer", "low"), ("winter", "low"), ("summer", "high")):
        prims, tris = assets.build_mesh(spec, season, seed=1, detail=detail)
        P = np.vstack([p["pos"] for p in prims])
        assert P[:, 2].min() >= -0.05 and P[:, 2].max() <= 1.1
        assert tris < (5000 if detail == "low" else 25000)


def test_forest_split_on_simulated_plot():
    from treespass import synthetic as S

    trees = S.plot(size=60.0, density=450, evergreen=0.5, seed=3, understory=60)
    P = S.points(trees, size=60.0, ppm2=20.0, seed=4)
    g, ground, h, lab, tree, hag, markers = segment.segment(P, (-15, -15, 75, 75), low="under", method="forest")
    r = S.score(trees, g, lab, (0, 0, 60, 60))
    assert r["recall"] > 0.55 and r["precision"] > 0.8


def test_leaf_mixture_separates_two_groups():
    from treespass import species as SP

    rng = np.random.default_rng(0)
    trees = []
    for i in range(400):
        ev = i < 150
        trees.append(dict(height_m=18.0, features=dict(pen_first=rng.normal(0.15 if ev else 0.38, 0.05),
                                                     lo_ndvi=rng.normal(0.30 if ev else 0.14, 0.04)), ev=ev))
    p, info = SP.leaf_mixture(trees)
    assert info["used"]
    acc = np.mean([(pp >= 0.5) == t["ev"] for pp, t in zip(p, trees)])
    assert acc > 0.95
    SP.assign_leaf_mixture(trees)
    SP.assign_forest(trees := [dict(t, crown_diam_m=4.0, crown_base_m=5.0) for t in trees])
    assert all("~" in t["type"] for t in trees)
