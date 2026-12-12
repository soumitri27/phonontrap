import json
import platform
from pathlib import Path

import numpy as np
import pytest

from phonontrap.geometry import chip_from_preset
from phonontrap.presets import load_preset
from phonontrap.qec import protocol2_eps, qubit_types
from phonontrap.qp import qp_from_preset, round_pauli
from phonontrap.surrogate import (F, basis_flip, dF_dq, default_bins, fit_F, flip_probs, load_or_fit,
                                  surrogate_pimp, training_set)

QP = qp_from_preset(load_preset("baity2026"))
ROOT = Path(__file__).parent.parent
PARAMS = {"d": 5, "z": (3.0, 4.0), "x": (2.5, 3.5)}


def test_dF_fd():
    rng = np.random.default_rng(0)
    q = rng.uniform(1e-4, 0.3, 25)
    g = dF_dq(q, 3.0, 4.0, 5)
    fd = np.zeros(25)
    for j in range(25):
        dq = 1e-7 * q[j]
        up, dn = q.copy(), q.copy()
        up[j] += dq
        dn[j] -= dq
        fd[j] = (F(up, 3.0, 4.0, 5) - F(dn, 3.0, 4.0, 5)) / (2 * dq)
    # against the largest entry: a q of 1e-4 has dF/dq near 1e-9, below what the difference can resolve
    assert np.max(np.abs(g - fd)) <= 1e-6 * np.abs(g).max()


def test_F_monotone():
    rng = np.random.default_rng(1)
    q = rng.uniform(1e-4, 0.3, (20, 25))
    assert np.all(dF_dq(q, 3.0, 4.0, 5) > 0)
    for j in range(25):
        up = q.copy()
        up[:, j] *= 1.01
        assert np.all(F(up, 3.0, 4.0, 5) > F(q, 3.0, 4.0, 5))


@pytest.mark.parametrize("A0, m0", [(3.0, 4.0), (140.0, 0.3)])  # the distance-5 Stim fit lands near m = 0.46
def test_fit_recovers(A0, m0):
    rng = np.random.default_rng(2)
    q = rng.uniform(1e-3, 0.2, (60, 37)) ** 1.5
    eps = F(q, A0, m0, 5)
    k = np.maximum(1, np.round(eps * 1e5))
    k[0] = 0  # maps without failures are dropped
    A, m = fit_F(q, eps, k, 5)
    assert (A, m) == pytest.approx((A0, m0), rel=1e-3)


@pytest.mark.parametrize("basis", ["z", "x"])
def test_basis_flip_matches_round_pauli(basis):
    types = qubit_types(5)
    I = np.logspace(-14, -8, 40)
    rates = round_pauli(np.repeat(I[:, None], len(types), axis=1), QP, 1e-6)
    q, dq = basis_flip(I, QP, 1e-6, basis)
    assert flip_probs(*rates, basis, types) == pytest.approx(np.repeat(q[:, None], 37, axis=1), rel=1e-12)
    h = 1e-6 * I
    fd = (basis_flip(I + h, QP, 1e-6, basis)[0] - basis_flip(I - h, QP, 1e-6, basis)[0]) / (2 * h)
    assert np.max(np.abs(dq - fd)) <= 1e-6 * np.abs(dq).max()  # saturated rounds give q = 0.5 exactly


def test_default_bins():
    assert default_bins(30).tolist() == [1, 1, 1, 1, 2, 2, 4, 4, 8, 6]
    assert default_bins(300).sum() == 300


FITTED = {"d": 5, "z": (141.8, 0.458), "x": (136.2, 0.507)}  # near the distance-5 Stim fit: m < 1


@pytest.mark.parametrize("params, lo, hi, floor", [(PARAMS, 1e-7, 1e-3, 1e-5), (FITTED, 1e-8, 1e-5, 1e-7)])
def test_surrogate_grad_fd(params, lo, hi, floor):
    rng = np.random.default_rng(3)
    X = np.exp(rng.uniform(np.log(lo), np.log(hi), (5, 49)))
    p, g = surrogate_pimp(X, QP, params, 300, 1e-6)
    assert p.shape == (5,) and g.shape == (5, 49) and np.all(p > 0)
    fd = np.zeros_like(X)
    for j in range(49):
        h = 1e-4 * np.maximum(X[:, j], floor)  # a smaller step drowns in roundoff for the smallest X
        up, dn = X.copy(), X.copy()
        up[:, j] += h
        dn[:, j] -= h
        fd[:, j] = (surrogate_pimp(up, QP, params, 300, 1e-6)[0] - surrogate_pimp(dn, QP, params, 300, 1e-6)[0]) / (2 * h)
    assert np.all(np.abs(g - fd) <= 1e-6 * np.abs(g).max(axis=1, keepdims=True))
    assert surrogate_pimp(np.zeros((1, 49)), QP, params, 300, 1e-6)[0][0] == 0.0


def test_load_or_fit_saves_and_reuses(tmp_path):
    p = load_preset("baity2026")
    p["d_code"] = 3
    chip = chip_from_preset(p)
    assert training_set(chip, QP, 3, n_maps=6, seed=0).shape == (6, 17, 3)
    f = tmp_path / "surrogate.json"
    first = load_or_fit(chip, QP, 3, f, n_maps=12, shots=4000, seed=0, workers=1)
    saved = json.loads(f.read_text())
    assert saved["d"] == 3 and len(saved["z"]) == 2 and len(saved["x"]) == 2
    assert len(saved["k_z"]) == 12 and len(saved["eps_x"]) == 12  # raw counts kept for refits
    assert load_or_fit(chip, QP, 3, f, n_maps=999, shots=1, workers=1) == first  # reused, not refitted


@pytest.mark.skipif(platform.machine().lower() not in ("amd64", "x86_64"),
                    reason="Stim's seeded samples differ between SIMD widths")
@pytest.mark.parametrize("path, d", [("examples/surrogate_d5.json", 5), ("examples/surrogate_d3.json", 3),
                                     ("validation/results/surrogate_d5_1600.json", 5)])
def test_committed_fit_matches_the_code(path, d):
    # load_or_fit reuses a saved fit without rerunning Stim, so one left over from an older sampler
    # would live on unnoticed: a map's failure count must come out the same from today's code
    saved = json.loads((ROOT / path).read_text(encoding="utf-8"))
    p = dict(load_preset("baity2026"), d_code=d)
    rates = training_set(chip_from_preset(p), qp_from_preset(p), d, saved["n_maps"], saved["seed"])
    assert protocol2_eps(d, "z", rates[0], saved["shots"], 0)[1] == saved["k_z"][0]
