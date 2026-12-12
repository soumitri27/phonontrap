import numpy as np
import pytest
from scipy.constants import e
from scipy.special import k0

from phonontrap.geometry import cell_of, chip_from_preset
from phonontrap.phonon import (chip_operator, dose_maps, face_absorption, flight_average, kappa, layer_absorption, operator,
                               walk_coefficients)
from phonontrap.presets import load_preset

UEV = 1e-6 * e


def unit(n, c):
    b = np.zeros(n)
    b[c] = 1.0
    return b


def baity(phi=0.1, **over):
    p = load_preset("baity2026")
    p.update(over)
    n = round(p["die_size"][0] / p["grid"])
    return chip_from_preset(p, design=np.full((n, n), phi))


def test_k0_uniform_sink():
    n, h, D, L = 401, 100e-6, 3.15, 2e-3
    op = operator(n, n, h, D, np.full((n, n), D / L**2), 0.0)
    c = n // 2
    N = op.solve(unit(n * n, c * n + c)).reshape(n, n)
    k = np.arange(1, c + 1)
    for r, vals in ((k * h, N[c, c + k]), (np.sqrt(2) * k * h, N[c + k, c + k])):
        m = (r > 3 * h) & (r < 0.3 * n * h)
        exact = k0(r[m] / L) / (2 * np.pi * D)
        assert np.max(np.abs(vals[m] / exact - 1)) < 0.01


def test_energy_balance():
    # a patchy map, so the lateral D varies from cell to cell: the faces still only move phonons
    p = load_preset("baity2026")
    chip = chip_from_preset(p, design=np.random.default_rng(5).uniform(0, 0.64, (100, 100)))
    op, Gel, _ = chip_operator(chip)
    c = np.random.default_rng(0).integers(chip.ncell)
    N = op.solve(unit(chip.ncell, c))
    edge = 1 / (chip.h / (2 * chip.D) + 4 / (chip.cs * chip.p_wall))
    faces = np.zeros((chip.ny, chip.nx))
    faces[:, [0, -1]] += 1
    faces[[0, -1], :] += 1
    absorbed = chip.h**2 * walk_coefficients(chip)[1].ravel() @ N + chip.h * edge * faces.ravel() @ N  # gamma includes electrodes
    assert absorbed == pytest.approx(1.0, rel=1e-9)


def test_reciprocity():
    chip = baity(0.1)
    op, Gel, _ = chip_operator(chip)
    U = dose_maps(op, Gel)
    cells = cell_of(chip, chip.qubits)
    for i, j in np.random.default_rng(1).integers(len(cells), size=(5, 2)):
        N = op.solve(unit(chip.ncell, cells[i]))
        assert (Gel[[j]] @ N)[0] == pytest.approx(U[j, cells[i]], rel=1e-10)


def test_grid_convergence():
    # spec: doses change by less than 1 % between the two finest of h, h/2, h/4 (h = 100 um)
    doses = []
    for h in (50e-6, 25e-6):
        chip = baity(0.32, grid=h)
        U = dose_maps(*chip_operator(chip))  # every qubit, as the spec's check asks
        ix, iy = round(3.3e-3 / h), round(4.1e-3 / h)  # impact on a vertex shared by both grids
        cells = [(iy - a) * chip.nx + (ix - b) for a in (0, 1) for b in (0, 1)]
        doses.append(U[:, cells].mean(1))
    assert np.max(np.abs(doses[1] / doses[0] - 1)) < 0.01


def test_more_copper_never_raises_dose():
    p = load_preset("baity2026")
    phi = np.full((100, 100), 0.1)
    U0 = dose_maps(*chip_operator(chip_from_preset(p, design=phi)))
    phi2 = phi.copy()
    phi2.ravel()[np.random.default_rng(2).choice(10000, 10, replace=False)] += 0.3
    U1 = dose_maps(*chip_operator(chip_from_preset(p, design=phi2)))
    assert np.all(U1 < U0)


def test_no_sink_refused():
    chip = baity(0.0, p_wall=0.0, band_energy=300 * UEV)  # below 2 Delta_Al: the electrodes absorb nothing either
    with pytest.raises(ValueError, match="no phonon sink"):
        chip_operator(chip)
    bare = baity(0.0, p_wall=0.0)  # bare faces and closed walls: every phonon ends in an electrode
    U = dose_maps(*chip_operator(bare))
    assert U.sum(0) == pytest.approx(np.ones(bare.ncell), rel=1e-9)


def test_harmful_film_refused():
    harmful = baity(0.0, back_films=[{"material": "Ti", "thickness": 1e-7, "coverage": 0.5}],
                    film_gaps={"Ti": 220 * UEV}, band_energy=500 * UEV)
    with pytest.raises(ValueError, match="pair-breaking"):
        walk_coefficients(harmful)
    al = baity(0.0, back_films=[{"material": "Al", "thickness": 1e-7, "coverage": 0.5}])
    with pytest.warns(UserWarning, match="optimistic"):
        g = walk_coefficients(al)[1]
    assert np.all(g > 0)


def test_face_absorption():
    chip = baity(0.64, top_films=[{"material": "Cu", "thickness": 1e-5, "coverage": 0.3}])
    P = layer_absorption(chip, chip.design)
    xt, xb = face_absorption(chip)
    assert np.allclose(xt, 0.3 * P) and np.allclose(xb, 0.64 * P)
    assert np.allclose(face_absorption(chip, include_design=False)[1], 0)
    stacked = baity(0.64, back_films=[{"material": "Cu", "thickness": 1e-5, "coverage": 1.0}])
    with pytest.raises(ValueError, match="overlap"):
        face_absorption(stacked)


def test_flight_average():
    chip = baity(0.0)
    one = np.ones((chip.ny, chip.nx))
    assert np.allclose(flight_average(chip, 0.3 * one), 0.3, rtol=1e-12)  # renormalised at the die edge
    assert np.all(flight_average(chip, 0 * one) == 0)
    x = np.zeros_like(one)
    x[50, 50] = 1.0
    # a neighbour of a lone absorbing cell takes in its share of the landing kernel d^2 / pi (rho^2 + d^2)^2
    expect = chip.h**2 * chip.d**2 / (np.pi * (chip.h**2 + chip.d**2) ** 2)
    assert flight_average(chip, x)[50, 51] == pytest.approx(expect, rel=0.02)
    a, g = np.random.default_rng(3).random((2, chip.ny, chip.nx))
    assert (flight_average(chip, a) * g).sum() == pytest.approx((a * flight_average(chip, g, adjoint=True)).sum(), rel=1e-12)


@pytest.mark.parametrize("xt, xb", [(0.0, 0.47), (0.3, 0.0), (0.2, 0.5), (0.0, 0.0)])
def test_uniform_films_match_the_walk(xt, xb):
    # The hop walk the Monte Carlo runs, with uniform films: a phonon released isotropically at a random
    # depth hits the top face (2 - xb) / (2 Q) times on average, Q = 1 - (1 - xt)(1 - xb) (half go up
    # first). The model counts the first flight (1/2) plus kappa s / (kappa Q) from the diffusive field,
    # and the survivors of a round trip spread with D (1 - Q).
    chip = baity(0.0)
    one = np.ones((chip.ny, chip.nx))
    D, gamma, s = walk_coefficients(chip, xt * one, xb * one)
    _, gamma0, _ = walk_coefficients(chip, 0 * one, 0 * one)
    Q = 1 - (1 - xt) * (1 - xb)
    assert np.allclose(D, chip.D * (1 - Q), rtol=1e-12)
    assert np.allclose(gamma - gamma0, kappa(chip) * Q, rtol=1e-12, atol=1e-9 * kappa(chip))
    if Q == 0:
        assert np.all(s == 1)
        return
    assert np.allclose(0.5 + s / Q, (2 - xb) / (2 * Q), rtol=1e-12)
