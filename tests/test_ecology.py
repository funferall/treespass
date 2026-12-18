import numpy as np

from treespass import ecology as E
from treespass import segment as S
from treespass import synthetic as SY
from treespass.lidar import GROUND


def test_tin_is_exact_on_a_plane():
    rng = np.random.default_rng(0)
    g = S.Grid((0, 0, 20, 20), 0.5)
    x, y = rng.uniform(0, 20, 2000), rng.uniform(0, 20, 2000)
    h = 3 + 0.2 * x - 0.1 * y
    t = E._tin(x, y, h, g, max_edge=2.0)
    X, Y = np.meshgrid(g.x0 + (np.arange(g.nx) + 0.5) * g.res, g.y1 - (np.arange(g.ny) + 0.5) * g.res)
    m = np.isfinite(t)
    assert m.mean() > 0.9
    assert np.abs(t[m] - (3 + 0.2 * X - 0.1 * Y)[m]).max() < 1e-6


def test_pitfree_fills_a_pit_in_a_crown():
    rng = np.random.default_rng(1)
    g = S.Grid((0, 0, 20, 20), 0.5)
    x, y = rng.uniform(0, 20, 6000), rng.uniform(0, 20, 6000)
    d = np.hypot(x - 10, y - 10)
    h = np.where(d < 6, 20 - 0.5 * d, 0.0)
    pit = d < 0.6  # pulses that slipped through the middle of the crown
    h[pit] = 4.0
    c = E.pitfree_chm(x, y, h, g)
    centre = c[18:22, 18:22]
    assert centre.min() > 18  # the pit is gone
    plain = np.zeros(g.ny * g.nx)
    r, cc = g.rc(x, y)
    np.maximum.at(plain, r * g.nx + cc, np.where(pit, h, -1))
    assert plain.reshape(g.ny, g.nx)[18:22, 18:22].max() <= 4.0  # a max-per-cell surface keeps it


def test_cover_and_understory_on_a_simulated_plot():
    trees = SY.plot(size=60, seed=3, understory=0)
    P = SY.points(trees, size=60, seed=4)
    box = (0, 0, 60, 60)
    g, s = E.surfaces(P, box)
    truth = SY.truth_crowns(trees, g) > 0
    cv = E.cover(P, g, s["dtm"], s["chm"], cell=10)
    # CHM cover matches the true crown cover within 10 points; leaf-off first-return cover is lower
    assert abs(float(np.nanmean(cv["cover_chm"])) - truth.mean()) < 0.10
    assert np.nanmean(cv["cover_first"]) < np.nanmean(cv["cover_chm"])
    # adding a dense shrub layer raises the understory NRD
    rng = np.random.default_rng(5)
    n = 20000
    sx, sy = rng.uniform(0, 60, n), rng.uniform(0, 60, n)
    Q = {k: v.copy() for k, v in P.items()}
    for k, v in dict(x=sx, y=sy, z=SY.ground(sx, sy) + rng.uniform(0.3, 1.6, n), classification=np.full(n, 3),
                     return_number=np.full(n, 2), number_of_returns=np.full(n, 3), intensity=np.full(n, 300)).items():
        Q[k] = np.r_[Q[k], v.astype(Q[k].dtype)]
    a = np.nanmedian(E.nrd(P, g, s["dtm"], cell=10)["nrd_under"])
    b = np.nanmedian(E.nrd(Q, g, s["dtm"], cell=10)["nrd_under"])
    assert b > a + 0.1


def test_allometry_values():
    # Jucker et al. 2017 eq. 6 and 7 for a 20 m tree with an 8 m crown
    assert abs(float(E.dbh_jucker(20, 8)) - 33.9) < 0.5
    assert 400 < float(E.agb_jucker(20, 8, False)) < 500
    assert abs(float(E.agb_jucker(20, 8, True)) - 0.109 * 160 ** 1.790 * 1.021) < 1e-6  # gymnosperm form
    # Chojnacky et al. 2014: a 30 cm oak is a few hundred kg
    assert 400 < float(E.agb_chojnacky(30, "forest_oak")) < 700
    t = [dict(height_m=20.0, crown_diam_m=8.0, leaf="deciduous", type="forest_oak", trunk_x=5, trunk_y=5)]
    E.tree_biomass(t)
    assert t[0]["agb_kg"] > 0 and t[0]["dbh_est_cm"] > 30
    assert E.per_cell(t, (0, 0, 10, 10), cell=10, field="agb_kg")[0, 0] == t[0]["agb_kg"] * 100
