import numpy as np
import pytest

from phonontrap.geometry import chip_from_preset
from phonontrap.materials import absorption
from phonontrap.mc import lambertian, run
from phonontrap.presets import load_preset

P = load_preset("baity2026")


def test_mc_conserves_phonons():
    c = chip_from_preset(P, design=np.full((100, 100), 0.1))
    edges = np.r_[0, np.geomspace(1e-9, 1e-3, 60), np.inf]  # the source sits under a qubit: arrivals start near 0
    res = run(c, (c.Lx / 2, c.Ly / 2), None, 20_000, seed=0, t_edges=edges)
    assert sum(res.absorbed.values()) == 20_000
    assert res.dose.shape == (49,) and np.all(res.dose > 0)
    assert res.arrivals.shape == (49, 61) and res.arrivals.sum(1) == pytest.approx(res.dose, rel=1e-12)


def test_mc_lambertian():
    rng = np.random.default_rng(0)
    n = 100_000
    for axis in range(3):
        for sign in (1, -1):
            u = lambertian(np.full(n, axis), np.full(n, sign), rng)
            assert np.allclose((u**2).sum(1), 1)
            assert (sign * u[:, axis]).mean() == pytest.approx(2 / 3, abs=1e-2)


def test_mc_face_rate():
    p = dict(P)
    p["die_size"], p["p_wall"] = [0.04, 0.04], 0.0
    cover = 0.1 / absorption(p["design_material"], p["design_thickness"], p["band_energy"])
    c = chip_from_preset(p, design=np.full((400, 400), cover))  # back face absorbs 0.1 per hit, the top nothing
    res = run(c, (0.02, 0.02), None, 100_000, seed=1)
    assert res.absorbed["top"] == 0 and res.absorbed["edge"] == 0
    # the MC sits about 1.7 % low (seeds 1 to 3: 0.9845, 0.9803, 0.9836): an isotropic first flight to the
    # back face is shorter on average than the Lambertian round trip kinetic theory assumes
    assert res.mean_time == pytest.approx(4 * c.d / (0.1 * c.cs), rel=0.02)


def test_mc_needs_a_sink():
    p = dict(P)
    p["p_wall"] = 0.0
    with pytest.raises(ValueError):
        run(chip_from_preset(p), (0.005, 0.005), None, 10, seed=0)
