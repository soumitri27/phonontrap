import numpy as np
import pytest

from phonontrap.geometry import chip_from_preset
from phonontrap.geometry import cell_centres
from phonontrap.optimise import Objective, _start, check_budget, density_filter, families, oc_step, optimise
from phonontrap.phonon import chip_operator, dose_maps
from phonontrap.presets import load_preset
from phonontrap.qp import qp_from_preset

P = load_preset("baity2026")
QP = qp_from_preset(P)
PARAMS = {"d": 5, "z": (3.0, 4.0), "x": (2.5, 3.5)}  # stand-in fit: these tests check calculus, not physics
STEP = 1e-4  # at 1e-6 the quotient carries ~2e-6 of roundoff (J = 0.63 against g = 2.5e-4); its error falls as 1/step


def chip(**over):
    p = dict(P)
    p.update(over)
    return chip_from_preset(p)


@pytest.mark.parametrize("face", ["back", "top"])
@pytest.mark.parametrize("kind", ["logical", "energy"])
def test_adjoint_gradient_fd(kind, face):
    c = chip(design_face=face)
    obj = Objective(c, QP, kind, params=PARAMS if kind == "logical" else None)
    phi = np.full((c.ny, c.nx), 0.1)
    _, g = obj(phi)
    rng = np.random.default_rng(0)  # half the cells are impact cells, where top copper also sets the source factor
    for k in np.r_[rng.choice(c.ncell, 10, replace=False), rng.choice(obj.cells, 10, replace=False)]:
        up, dn = phi.copy(), phi.copy()
        up.flat[k] += STEP
        dn.flat[k] -= STEP
        assert g.flat[k] == pytest.approx((obj(up)[0] - obj(dn)[0]) / (2 * STEP), rel=1e-6)


@pytest.mark.parametrize("face", ["back", "top"])
def test_objective_matches_forward_model(face):
    # the objective's dose (walk coefficients, release, first flight) is the forward model's, on either face
    c = chip(design_face=face)
    phi = 0.3 * ~c.keepout[face]
    obj = Objective(c, QP, "energy")
    fwd = chip_from_preset(c.preset, design=phi)
    U = dose_maps(*chip_operator(fwd))
    ref = obj.Q.sum() * (U[:, obj.cells] + obj.B).sum() / (len(obj.cells) * len(obj.Q))
    assert obj(phi)[0] == pytest.approx(ref, rel=1e-10)


def test_impacts_centred():
    c = chip()
    xy = cell_centres(c.nx, c.ny, c.h)[Objective(c, QP, "energy").cells]
    assert np.abs(xy.mean(0) - [c.Lx / 2, c.Ly / 2]).max() <= 0.5 * c.h * (1 + 1e-9)


def test_random_start_at_full_budget():
    c = chip()
    allowed = np.ones(c.ncell, bool)
    dV = np.random.default_rng(4).uniform(0.5, 1.5, c.ncell)
    rho = _start(1, allowed, dV, dV.sum() * (1 + 1e-13))  # within check_budget's rounding allowance
    assert rho.max() <= 1 and dV @ rho == pytest.approx(dV.sum(), rel=1e-12)  # the old start looped forever here


def test_filter_rows_sum_one():
    c = chip()
    allowed = ~c.keepout["top"]
    W = density_filter(c, allowed, 250e-6)
    rows, cols = np.asarray(W.sum(1)).ravel(), np.asarray(W.sum(0)).ravel()
    assert rows[allowed.ravel()] == pytest.approx(np.ones(allowed.sum()), rel=1e-12)
    assert not rows[~allowed.ravel()].any() and not cols[~allowed.ravel()].any()
    W = density_filter(c, ~c.keepout["back"], 250e-6)
    k = 50 * c.nx + 50
    assert W[k, k] / W[k, k + 1] == pytest.approx(250 / 150, rel=1e-12)  # weights max(0, radius - distance)


def test_area_constraint():
    rng = np.random.default_rng(1)
    dV = rng.uniform(0.5, 1.5, 400)
    rho = np.full(400, 0.3)
    target = dV @ rho
    for _ in range(5):
        new = oc_step(rho, -rng.uniform(0.1, 10, 400), dV, target)
        assert dV @ new == pytest.approx(target, rel=1e-9)
        assert new.min() >= 0 and new.max() <= 1 and np.abs(new - rho).max() <= 0.2 + 1e-12
        rho = new


def test_keepout_respected():
    c = chip()
    res = optimise(c, QP, 0.05, face="top", kind="energy", starts=("uniform",), max_iter=5)[0]
    assert not res.phi[c.keepout["top"]].any()
    assert res.phi.sum() * c.h**2 == pytest.approx(0.05 * c.Lx * c.Ly, rel=1e-9)
    top = chip(design_face="top")
    for _, _, phi in families(top, 0.05, 0.64):
        assert not phi[top.keepout["top"]].any()


def test_budget_infeasible_raises():
    c = chip()
    with pytest.raises(ValueError):
        check_budget(0.65, ~c.keepout["back"], 0.64)
    allowed = ~c.keepout["top"]
    check_budget(0.64 * allowed.mean(), allowed, 0.64)  # the limit itself is feasible
    with pytest.raises(ValueError):
        optimise(c, QP, 0.64 * allowed.mean() + 0.01, face="top", kind="energy")


def test_J_decreases():
    res = optimise(chip(), QP, 0.1, kind="logical", starts=("uniform",), max_iter=20, params=PARAMS)[0]
    assert res.history[-1] < res.history[0]
    assert res.phi.sum() * 1e-8 == pytest.approx(0.1 * 1e-4, rel=1e-9)


def test_random_starts_meet_budget():
    res = optimise(chip(), QP, 0.2, kind="energy", starts=(1, 2), max_iter=2)
    assert len(res) == 2 and not np.allclose(res[0].rho, res[1].rho)
    for r in res:
        assert r.phi.sum() * 1e-8 == pytest.approx(0.2 * 1e-4, rel=1e-9)


def test_families_area():
    c = chip()
    fam = families(c, 0.1, 0.64)
    assert {n for n, _, _ in fam} == {"square", "disc", "ring", "band", "stripes"}
    for _, _, phi in fam:
        assert phi.sum() * c.h**2 == pytest.approx(0.1 * c.Lx * c.Ly, rel=1e-9)
        assert phi.min() >= 0 and phi.max() <= 0.64 + 1e-12


def test_objective_defaults_to_the_presets_energy():
    p = dict(P, impact_energy=3 * P["impact_energy"])
    obj = Objective(chip_from_preset(p), qp_from_preset(p), "energy")
    np.testing.assert_allclose(obj.Q, [qp_from_preset(p).f_ph * p["impact_energy"]])
