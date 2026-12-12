import numpy as np
import pytest
import scipy.sparse as sp
from scipy.integrate import dblquad, quad

from phonontrap.geometry import cell_of, chip_from_preset
from phonontrap.materials import absorption
from phonontrap.phonon import (chip_operator, dose_maps, first_flight, first_flight_cells, flight_kernel,
                               time_steps, transient)
from phonontrap.presets import load_preset


def baity(phi=0.1):
    return chip_from_preset(load_preset("baity2026"), design=np.full((100, 100), phi))


def p_el(chip):
    el = chip.electrode
    return absorption(el.material, el.thickness, chip.band_energy, gap=el.gap)


def forward_init(chip, c0):
    init = np.zeros(chip.ncell)
    init[c0] = 1 / chip.h**2  # Q = 1
    return init


def test_time_steps():
    dt = time_steps(20e-6)
    assert dt[:4] == pytest.approx([1e-8] * 4, rel=1e-12)
    assert dt[24:28] == pytest.approx([0.64e-6] * 4, rel=1e-12)
    assert dt[28] == pytest.approx(1e-6, rel=1e-12) and dt.sum() == pytest.approx(20e-6, rel=1e-12)
    fine = time_steps(20e-6, refine=2)
    assert len(fine) == 2 * len(dt)
    assert np.cumsum(fine)[1::2] == pytest.approx(np.cumsum(dt), rel=1e-12)


def test_time_integral_equals_steady():
    chip = baity(0.1)
    op, Gel, _ = chip_operator(chip)  # release factor 1: these check the numerics
    U = dose_maps(op, Gel)
    c0 = cell_of(chip, [[4.2e-3, 5.6e-3]])[0]
    t, v = transient(op, forward_init(chip, c0), Gel, time_steps(1e-3), rel_tol=1e-10)
    assert t[-1] < 1e-3  # stopped early once the energy was gone
    dt = np.diff(t, prepend=0.0)
    assert (dt[:, None] * v[:, :, 0]).sum(0) == pytest.approx(U[:, c0], rel=1e-6)


def test_adjoint_matches_forward():
    chip = baity(0.1)
    op, Gel, _ = chip_operator(chip)  # release factor 1: these check the numerics
    c0 = cell_of(chip, [[4.2e-3, 5.6e-3]])[0]
    dt = time_steps(1e-3)
    _, fwd = transient(op, forward_init(chip, c0), Gel, dt)
    probe = sp.csr_matrix(([1.0], ([0], [c0])), shape=(1, chip.ncell))
    _, adj = transient(op, Gel.T, probe, dt)
    k = min(len(fwd), len(adj))
    f, a = fwd[:k, :, 0], adj[:k, 0, :] / chip.h**2  # Q / h^2 * adjoint value
    assert np.max(np.abs(a - f)) <= 1e-10 * np.max(np.abs(f))


@pytest.mark.parametrize("depth", [None, 0.5])
def test_first_flight_integrates_to_half(depth):
    d = 5.25e-4
    z0 = None if depth is None else depth * d
    # integrate in units of d, so quad sees features of order 1
    total = quad(lambda u: 2 * np.pi * u * d * flight_kernel(u * d, d, z0) * d, 0, np.inf,
                 epsabs=1e-13, epsrel=1e-12, limit=400)[0]
    assert total == pytest.approx(0.5, abs=1e-8)


def test_same_cell_average(tmp_path):
    f = tmp_path / "q.csv"
    f.write_text("stim_id,x_um,y_um\n1,30,70\n")  # electrode at (0.3 h, 0.7 h) in cell 0
    chip = chip_from_preset(load_preset("baity2026"), qubits_csv=str(f))
    h, d, e = chip.h, chip.d, np.array([0.3, 0.7]) * chip.h
    pa = p_el(chip) * chip.electrode.area
    impact = [[0.5 * h, 0.5 * h]]
    rho_c = np.hypot(*(np.array(impact[0]) - e))
    # 1/rho over the cell, by adaptive quadrature of the four rectangles the electrode cuts it into
    inv_rho = sum(dblquad(lambda y, x: 1 / np.hypot(x, y), 0, a, 0, b, epsabs=1e-16, epsrel=1e-12)[0]
                  for a in (e[0], h - e[0]) for b in (e[1], h - e[1])) / h**2
    expect = pa * (inv_rho - 1 / np.hypot(rho_c, d)) / (4 * np.pi * d)
    assert first_flight(chip, impact)[0, 0] == pytest.approx(expect, rel=1e-9)
    # point source at z0 = 0.1 h: the kernel is smooth, so a 2000 x 2000 midpoint average is exact enough
    m = (np.arange(2000) + 0.5) * h / 2000
    X, Y = np.meshgrid(m, m)
    z0 = 0.1 * h
    mid = np.mean(z0 / (4 * np.pi * ((X - e[0])**2 + (Y - e[1])**2 + z0**2) ** 1.5))
    assert first_flight(chip, impact, depth=z0)[0, 0] == pytest.approx(pa * mid, rel=1e-6)


@pytest.mark.parametrize("depth", [None, 0.0, 1e-9, 2.625e-4])
def test_impact_on_electrode_finite(depth):
    chip = baity(0.1)
    B = first_flight(chip, chip.qubits, depth)
    assert np.all(np.isfinite(B)) and np.all(B >= 0)
    assert B.max() <= 0.5 * p_el(chip)  # an electrode can catch at most the upward half


def test_first_flight_cells_matches_points():
    chip = baity(0.1)
    B = first_flight_cells(chip)
    assert B.shape == (49, chip.ncell) and np.all(np.isfinite(B))
    c = 1234
    xy = [[(c % chip.nx + 0.5) * chip.h, (c // chip.nx + 0.5) * chip.h]]
    assert B[:, c] == pytest.approx(first_flight(chip, xy)[:, 0], rel=1e-12)
