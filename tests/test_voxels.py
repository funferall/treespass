import numpy as np

from treespass import voxels as V


def _column(layers, n=1000, nz=12):
    """One 1-column grid: `layers` maps layer index -> share of the pulses reaching it that stop there."""
    W = np.zeros((1, 1, nz))
    left = float(n)
    for k in sorted(layers, reverse=True):
        hit = left * layers[k]
        W[0, 0, k] = hit
        left -= hit
    W[0, 0, 0] = left  # the rest reach the ground
    return W


def test_pad_beer_lambert():
    W = _column({10: 0.5})
    p, total, _ = V.pad(W, dz=1.0)
    assert np.isclose(total[0, 0], 1000)
    assert np.isclose(p[0, 0, 10], np.log(2) / 0.5)
    assert np.allclose(np.nan_to_num(p[0, 0, 1:10]), 0)


def test_lower_layer_uses_pulses_that_reach_it():
    # the lower layer stops half of what is left, so it has the same density as the upper one
    W = _column({10: 0.5, 4: 0.5})
    p, _, _ = V.pad(W, dz=1.0)
    assert np.isclose(p[0, 0, 4], p[0, 0, 10])


def test_occluded_voxels_are_unsampled_not_empty():
    W = _column({10: 0.998}, n=1000)  # two pulses get through
    p, _, n_in = V.pad(W, dz=1.0, min_beams=5)
    assert np.isnan(p[0, 0, 5])
    assert n_in[0, 0, 5] < 5


def test_column_metrics_pgap_and_fhd():
    W = _column({10: 0.5})
    cols, _ = V.column_metrics(W, dict(dz=1.0, z0=0.5, res=1.0))
    assert np.isclose(cols["pgap_5"][0, 0], 0.5)
    assert np.isclose(cols["pgap_20"][0, 0], 1.0)
    assert np.isclose(cols["fhd"][0, 0], 0.0)  # one layer only
    assert np.isclose(cols["pai"][0, 0], np.log(2) / 0.5)


def test_canopy_volume_classes():
    W = np.zeros((2, 2, 12))
    W[..., 0] = 10
    W[:, :, 5:11] = 1  # filled layers 5..10
    W[0, 0, 7:11] = 0
    W[0, 0, 5:7] = 1  # this column is shorter
    cv, eup, olig = V.canopy_volume(W, dict(dz=1.0), 2)
    full = 6
    assert eup[1, 1].sum() == np.ceil(0.65 * full)
    assert eup[1, 1].sum() + olig[1, 1].sum() == full
    assert cv["open_gap"][0, 0] > 0
