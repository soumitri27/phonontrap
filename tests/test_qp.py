import warnings

import numpy as np
import pytest
from scipy.constants import e, h as planck
from scipy.integrate import solve_ivp

from phonontrap.geometry import cell_of, chip_from_preset
from phonontrap.phonon import chip_operator, first_flight, time_steps, transient
from phonontrap.presets import load_preset
from phonontrap.qp import (baity_dephasing, injected_density, op_pauli, qp_from_preset, riccati_step,
                           round_integrals, round_pauli, t1_coefficient, with_phase_flip, x_closed, x_integral)
from phonontrap.surrogate import basis_flip

UEV = 1e-6 * e


def baity_qp(**over):
    p = load_preset("baity2026")
    p.update(over)
    return qp_from_preset(p)


def ode(qp, g):
    return lambda t, y: [g - qp.s * y[0] - qp.r * y[0] ** 2, y[0]]


def test_closed_form_vs_solve_ivp():
    qp = baity_qp(s=5e4, r=1e8)
    X, t = 1e-4, np.linspace(0, 100e-6, 50)
    sol = solve_ivp(ode(qp, 0.0), (0, 100e-6), [X, 0.0], method="RK45", rtol=1e-10, atol=1e-16, t_eval=t)
    assert x_closed(X, t, qp) == pytest.approx(sol.y[0], rel=1e-7, abs=1e-7 * X * 1e-3)
    assert x_integral(X, t, qp) == pytest.approx(sol.y[1], rel=1e-7, abs=1e-20)
    # a 10 us square pulse of g, on backward-Euler steps, through round_integrals
    g0, x0, n = 5.0, 2e-5, 30
    dt = time_steps(10e-6)
    I = round_integrals(np.full(len(dt), g0), dt, x0, 1e-6, n, qp)
    on = solve_ivp(ode(qp, g0), (0, 10e-6), [x0, 0.0], method="RK45", rtol=1e-10, atol=1e-16,
                   t_eval=np.linspace(0, 10e-6, 11))
    off = solve_ivp(ode(qp, 0.0), (10e-6, 30e-6), on.y[:, -1], method="RK45", rtol=1e-10, atol=1e-16,
                    t_eval=np.linspace(10e-6, 30e-6, 21))
    cum = np.concatenate([on.y[1], off.y[1][1:]])
    assert I == pytest.approx(np.diff(cum), rel=1e-6)


def test_s_zero_limit():
    qp = baity_qp(s=0.0)
    X, t = 3e-4, np.linspace(0, 50e-6, 11)
    assert x_closed(X, t, qp) == pytest.approx(X / (1 + qp.r * X * t), rel=1e-12)
    assert x_integral(X, t, qp) == pytest.approx(np.log1p(qp.r * X * t) / qp.r, rel=1e-12, abs=1e-30)
    x1, i1 = riccati_step(X, 0.0, 1e-6, 0.0, qp.r)  # k = 0
    assert np.isfinite([x1, i1]).all() and x1 == pytest.approx(X / (1 + qp.r * X * 1e-6), rel=1e-12)
    near = baity_qp(s=1e-30)  # continuous at s = 0
    assert x_closed(X, t, near) == pytest.approx(x_closed(X, t, qp), rel=1e-12)
    I = round_integrals(np.array([0.0, 2.0, 0.0]), np.array([1e-6, 1e-6, 1e-6]), X, 1e-6, 10, qp)
    assert np.isfinite(I).all() and np.all(I > 0)
    with pytest.warns(UserWarning, match="phase above pi"):
        assert np.isfinite(round_pauli(I, baity_qp(s=0.0, t1_coupling=False), 1e-6)).all()


def test_qp_from_preset_validates():
    with pytest.raises(ValueError):
        baity_qp(r=0.0)
    with pytest.raises(ValueError):
        baity_qp(T2b=3e-4)  # T2 cannot exceed 2 T1


def test_t1_coefficient():
    assert t1_coefficient(baity_qp()) == pytest.approx(4.298074e10, rel=1e-6)
    assert t1_coefficient(baity_qp(t1_coupling=False)) == 0.0


def test_injected_density():
    qp = baity_qp()
    E = 1.0 * e
    assert injected_density(E, qp) == pytest.approx(0.57 * E / (191 * UEV * 4.38e24 * 1e-17), rel=1e-12)


def test_baseline_rates():
    px, py, pz = round_pauli(0.0, baity_qp(), 1e-6)
    assert px == pytest.approx(0.00248754, rel=1e-3) and py == px
    assert pz == pytest.approx(6.219e-6, rel=1e-3)


def test_baity_dephasing():
    ec = planck * 0.4e9
    assert baity_dephasing(1e-5, ec) == pytest.approx(952.681581, rel=1e-6)
    assert baity_dephasing(0.0, ec) == 0.0
    assert baity_dephasing(1e-5, None) == 0.0


def test_phase_composition():
    x, y, z = with_phase_flip(0.01, 0.01, 0.001, 0.3)
    assert (x, y) == pytest.approx((0.01, 0.01), rel=1e-12)
    assert z == pytest.approx(0.2944, rel=1e-12)


def test_strong_burst_valid():
    qp = baity_qp()
    x = np.concatenate([[0.0], np.logspace(-9, -2, 50)])
    X0 = x[:, None]
    x1, I = riccati_step(X0, 1e6, 1e-6, qp.s, qp.r)  # a strong source on top of a strong burst
    assert np.isfinite(x1).all() and np.isfinite(I).all() and np.all(I >= 0)
    for rates in [round_pauli(x * 1e-6, qp, 1e-6)] + [op_pauli(x, qp, t) for t in (30e-9, 40e-9, 140e-9, 1e-6)]:
        px, py, pz = (np.asarray(r) for r in rates)
        for r in (px, py, pz):
            assert np.isfinite(r).all() and np.all(r >= 0) and np.all(r <= 1)
        assert np.all(px + py + pz <= 1)


def test_time_step_convergence():
    p = load_preset("baity2026")
    chip = chip_from_preset(p, design=np.full((100, 100), 0.1))
    qp = qp_from_preset(p)
    op, Gel, _ = chip_operator(chip)  # release factor 1: these check the numerics
    j = int(np.argmin(np.hypot(*(chip.qubits - 5e-3).T)))  # qubit nearest the die centre
    impact = chip.qubits[j] + [0.5e-3, 0.0]
    c0 = cell_of(chip, [impact])[0]
    Q = qp.f_ph * p["impact_energy"]
    x0 = injected_density(Q * first_flight(chip, [impact])[j, 0], qp)
    out = []
    for refine in (1, 2):
        dt = time_steps(20e-6, refine)
        init = np.zeros(chip.ncell)
        init[c0] = Q / chip.h**2
        t, v = transient(op, init, Gel[[j]], dt)
        out.append(round_integrals(injected_density(v[:, 0, 0], qp), dt[:len(t)], x0, p["t_c"], 20, qp))
    assert np.all(out[0] > 0)
    assert np.max(np.abs(out[1] / out[0] - 1)) < 0.01


def test_phase_wrap_warns_only_without_t1_coupling():
    # sin^2(phase / 2) is periodic: past phase pi more quasiparticles give fewer phase errors, which
    # only the T1 term hides, so the phase-limited preset must say so
    p = load_preset("phase_limited")
    qp = qp_from_preset(p)
    past_pi = np.array([0.6 / (qp.a_shift * qp.f_q)])  # phase 1.2 pi
    for run in (lambda: round_pauli(past_pi, qp, p["t_c"]), lambda: basis_flip(past_pi, qp, p["t_c"], "x")):
        with pytest.warns(UserWarning, match="phase above pi"):
            run()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        round_pauli(past_pi / 2, qp, p["t_c"])  # phase 0.6 pi
        t1_on = load_preset("baity2026")
        round_pauli(past_pi, qp_from_preset(t1_on), t1_on["t_c"])
