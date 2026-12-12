"""A fast stand-in for Stim: the per-round logical error eps = F(flip probabilities), fitted to
Protocol II runs, composed over rounds by Baity Eq. 6, with exact derivatives for the optimiser."""
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from .qec import p_imp, protocol2_eps, qubit_types
from .qp import _inv_tphi, round_pauli, t1_coefficient, warn_phase_wrap


def relevant(basis, types):
    """Qubits whose flips the basis-`basis` memory sees: data qubits and that basis's ancillas."""
    keep = "Z" if basis == "z" else "X"
    return np.array([t in ("data", keep) for t in types.values()])


def flip_probs(px, py, pz, basis, types):
    """q (..., n_relevant): P_X + P_Y in the Z basis, P_Z + P_Y in the X basis."""
    q = np.asarray(px) + np.asarray(py) if basis == "z" else np.asarray(pz) + np.asarray(py)
    return q[..., relevant(basis, types)]


def basis_flip(I, qp, t_c, basis):
    """q and dq/dI for one round with quasiparticle integral I, in closed form; equal to
    flip_probs(round_pauli(I)) for every relevant qubit (tested)."""
    I = np.asarray(I, float)
    c = t1_coefficient(qp)
    lam1 = t_c / qp.T1b + c * I
    if basis == "z":
        return -np.expm1(-lam1) / 2, c * np.exp(-lam1) / 2
    e2 = np.exp(-(lam1 / 2 + t_c * _inv_tphi(qp)))
    warn_phase_wrap(I, qp)
    w = np.pi * qp.a_shift * qp.f_q
    p = np.sin(w * I) ** 2
    return -np.expm1(-(lam1 / 2 + t_c * _inv_tphi(qp))) / 2 + e2 * p, c / 2 * e2 * (0.5 - p) + e2 * w * np.sin(2 * w * I)


def power_mean(q, m):
    return np.mean(np.asarray(q, float) ** m, axis=-1) ** (1 / m)


def F(q, A, m, d):
    """Per-round logical error 1/2 [1 - exp(-2 A M_m(q)^((d + 1)/2))] (docs/theory.md Section 10)."""
    return -0.5 * np.expm1(-2 * A * power_mean(q, m) ** ((d + 1) / 2))


def dF_dq(q, A, m, d):
    q = np.asarray(q, float)
    e, M = (d + 1) / 2, power_mean(q, m)
    dF_dM = A * e * M ** (e - 1) * np.exp(-2 * A * M**e)
    return (dF_dM * M ** (1 - m) / q.shape[-1])[..., None] * q ** (m - 1)


def fit_F(q_list, eps, k, d):
    """(A, m) by least squares on log eps, weighted by the failure counts k; k = 0 maps dropped."""
    q, eps, k = np.asarray(q_list, float), np.asarray(eps, float), np.asarray(k, float)
    keep = k > 0
    q, eps, w = q[keep], eps[keep], np.sqrt(k[keep])
    res = lambda p: w * (np.log(F(q, np.exp(p[0]), p[1], d)) - np.log(eps))
    # m has no physical floor (m -> 0 is the geometric mean); 0.01 only keeps q**m away from 1 in double precision
    sol = least_squares(res, x0=[0.0, 2.0], bounds=([-50.0, 0.01], [50.0, 50.0]), xtol=1e-14, ftol=1e-14, gtol=1e-14)
    return float(np.exp(sol.x[0])), float(sol.x[1])


def training_set(chip, qp, d, n_maps=400, seed=0):
    """Rates (n_maps, n_q, 3) for Gaussian bumps of x_qp: centre uniform on the die, width
    log-uniform in [0.5, 5] mm, peak log-uniform in [1e-7, 1e-3], with I = x t_c."""
    if list(chip.qubit_ids) != list(qubit_types(d)):
        raise ValueError(f"the chip's qubits are not the distance-{d} layout")
    rng = np.random.default_rng(seed)
    centre = rng.uniform([0.0, 0.0], [chip.Lx, chip.Ly], size=(n_maps, 2))
    width = np.exp(rng.uniform(np.log(0.5e-3), np.log(5e-3), n_maps))
    peak = np.exp(rng.uniform(np.log(1e-7), np.log(1e-3), n_maps))
    r2 = ((chip.qubits[None] - centre[:, None]) ** 2).sum(-1)
    t_c = chip.preset["t_c"]
    x = peak[:, None] * np.exp(-r2 / (2 * width[:, None] ** 2))
    return np.stack(round_pauli(x * t_c, qp, t_c), axis=-1)


def load_or_fit(chip, qp, d, path, n_maps=400, shots=100_000, seed=0, workers=None):
    """params {"d", "z": (A, m), "x": (A, m)} from the JSON at path, or fitted to Protocol II runs
    on training_set maps and saved there. F maps flip probabilities to eps, so a fit at one
    distance serves every chip."""
    path = Path(path)
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved.get("d") == d:
            return {"d": d, "z": tuple(saved["z"]), "x": tuple(saved["x"])}
    rates = training_set(chip, qp, d, n_maps, seed)
    jobs = [(d, b, rates[i], shots, 1000 * i + j) for j, b in enumerate("zx") for i in range(n_maps)]
    workers = workers or os.cpu_count()
    if workers == 1:
        out = [protocol2_eps(*job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            out = list(pool.map(protocol2_eps, *zip(*jobs)))
    types, params, raw = qubit_types(d), {"d": d}, {}
    for j, b in enumerate("zx"):
        eps, k = np.array(out[j * n_maps:(j + 1) * n_maps]).T
        params[b] = fit_F(flip_probs(*np.moveaxis(rates, -1, 0), b, types), eps, k, d)
        raw[f"eps_{b}"], raw[f"k_{b}"] = eps.tolist(), k.astype(int).tolist()
    path.parent.mkdir(parents=True, exist_ok=True)
    # the raw counts let a refit (another form of F) reuse the Stim runs; the maps follow from the seed
    path.write_text(json.dumps({**params, "n_maps": n_maps, "shots": shots, "seed": seed, **raw}), encoding="utf-8")
    return params


def default_bins(R):
    """Round bins of widths 1, 1, 1, 1, 2, 2, 4, 4, 8, 8, ..., the last cut so they sum to R."""
    widths, size = [1, 1], 1
    while sum(widths) < R:
        widths += [size, size]
        size *= 2
    widths, total = np.array(widths), np.cumsum(widths)
    widths = widths[: np.searchsorted(total, R) + 1]
    widths[-1] -= widths.sum() - R
    return widths


def _phi(t, s):
    """(1 - e^(-s t)) / s, and t when s = 0."""
    return -np.expm1(-s * t) / s if s > 0 else np.asarray(t, float)


def surrogate_pimp(X, qp, params, R, t_c, bins=None):
    """p_imp (n_imp,) and dp/dX (n_imp, n_q) for injected densities X (n_imp, n_q): injection
    after round 1, mean I per bin from x_integral, eps per bin from F, composed over the bins
    and both bases, against the surrogate's own baseline (X = 0)."""
    X = np.atleast_2d(np.asarray(X, float))
    X = np.vstack([np.zeros((1, X.shape[1])), X])  # row 0 is no impact: the baseline, through the same arithmetic
    d = params["d"]
    types = qubit_types(d)
    w = np.asarray(default_bins(R) if bins is None else bins, float)
    ends = np.cumsum(w)
    phi_s, phi_e = _phi(np.maximum(ends - w - 1, 0) * t_c, qp.s), _phi(np.maximum(ends - 1, 0) * t_c, qp.s)
    rX = qp.r * X[..., None]
    Ibar = (np.log1p(rX * phi_e) - np.log1p(rX * phi_s)) / (qp.r * w)
    dI = (phi_e / (1 + rX * phi_e) - phi_s / (1 + rX * phi_s)) / w
    e = (d + 1) / 2
    pl, dpl = {}, {}
    for b in "zx":
        A, m = params[b]
        mask = relevant(b, types)
        q, dq = basis_flip(Ibar[:, mask], qp, t_c, b)
        M = np.mean(q**m, axis=1) ** (1 / m)
        S = (w * M**e).sum(-1)
        pl[b] = -0.5 * np.expm1(-2 * A * S)
        dS = (w * e * M ** (e - 1) * M ** (1 - m) / mask.sum())[:, None, :] * q ** (m - 1) * dq * dI[:, mask]
        g = np.zeros_like(X)
        g[:, mask] = dS.sum(-1)
        dpl[b] = (A * np.exp(-2 * A * S))[:, None] * g
    PL = 1 - (1 - pl["z"]) * (1 - pl["x"])
    dPL = (1 - pl["x"])[:, None] * dpl["z"] + (1 - pl["z"])[:, None] * dpl["x"]
    return p_imp(PL[1:], PL[0]), dPL[1:] / (1 - 2 * PL[0])
