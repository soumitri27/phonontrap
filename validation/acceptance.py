"""The surrogate's acceptance test and the design's fallbacks (theory Section 16), scored on the main
comparison's decoded values in examples/ without new decoding.

Forms: the saved fit the comparison used (the verdict row, which repeats summary.json); F refitted
on 1,600 maps; F with a free exponent beta, F = 1/2 [1 - exp(-2 A M_m(q)^beta)], fitted to the same
1,600 maps' counts; and the time-resolved model that the last fallback would put inside the
optimiser, checked forward: the saved F applied round by round to burst_integrals, the per-round
integrals the decoder's noise comes from, in place of instant injection. Each form must reach a
Spearman of 0.9 and pick the decoder's best layout at every budget.

Shot noise: a layout is saturated when both bases fail half the time on average, within three
standard errors. For those the decoded p_imp can differ only by shot noise. The exact-ranking rows
take the truth to be an increasing function of the saved surrogate (isotonic regression of each
basis's failure fraction), redraw the shots 200 times and score the saved surrogate against each
draw: what an exact ranking would score against shots like these.

Writes validation/results/acceptance.csv and acceptance_checks.csv (shot noise and baselines); the 1,600-map refit (about 15
minutes on 12 cores) is kept in results/surrogate_d5_1600.json and reused while it exists.
Run from the repository root after the comparison: python validation/acceptance.py"""
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import isotonic_regression, least_squares
from scipy.stats import spearmanr

from common import RESULTS, write
from phonontrap.evaluate import burst_integrals, sobol_impacts, uniform_map, with_map
from phonontrap.geometry import cell_of, chip_from_preset
from phonontrap.optimise import families
from phonontrap.phonon import chip_operator, dose_maps, first_flight
from phonontrap.presets import load_preset
from phonontrap.qec import p_imp, qubit_types
from phonontrap.qp import injected_density, qp_from_preset
from phonontrap.surrogate import (F, _phi, basis_flip, default_bins, flip_probs, load_or_fit, relevant, surrogate_pimp,
                                  training_set)

OUT = Path("examples")
KINDS = ("uniform", "family", "logical", "energy")
DRAWS = 200


def F_beta(q, A, m, beta):
    """F with a free exponent; F_beta(q, A, m, (d + 1) / 2) is the package's F."""
    return -0.5 * np.expm1(-2 * A * np.mean(q**m, axis=-1) ** (beta / m))


def fit_beta(q, eps, k, start):
    """(A, m, beta) by fit_F's weighted least squares on ln eps with beta free, from start (A, m, beta)."""
    keep = k > 0
    q, eps, w = q[keep], eps[keep], np.sqrt(k[keep])
    res = lambda x: w * (np.log(F_beta(q, np.exp(x[0]), x[1], x[2])) - np.log(eps))
    sol = least_squares(res, x0=[np.log(start[0]), start[1], start[2]], bounds=([-50.0, 0.01, 0.5], [50.0, 50.0, 20.0]),
                        xtol=1e-14, ftol=1e-14, gtol=1e-14)
    return float(np.exp(sol.x[0])), float(sol.x[1]), float(sol.x[2])


def fit_quality(q, eps, k, A, m, beta):
    """Weighted rms of ln(F / eps) (weights sqrt k, as fit_F) and the worst map's factor."""
    keep = k > 0
    r = np.log(F_beta(q[keep], A, m, beta)) - np.log(eps[keep])
    return float(np.sqrt(np.sum(k[keep] * r**2) / np.sum(k[keep]))), float(np.exp(np.abs(r).max()))


def pimp_beta(X, qp, params, R, t_c):
    """surrogate_pimp's p_imp (same bins, instant injection) with params[b] = (A, m, beta)."""
    X = np.vstack([np.zeros((1, X.shape[1])), X])
    types = qubit_types(params["d"])
    w = np.asarray(default_bins(R), float)
    ends = np.cumsum(w)
    phi_s, phi_e = _phi(np.maximum(ends - w - 1, 0) * t_c, qp.s), _phi(np.maximum(ends - 1, 0) * t_c, qp.s)
    rX = qp.r * X[..., None]
    Ibar = (np.log1p(rX * phi_e) - np.log1p(rX * phi_s)) / (qp.r * w)
    pl = {}
    for b in "zx":
        A, m, beta = params[b]
        q, _ = basis_flip(Ibar[:, relevant(b, types)], qp, t_c, b)
        pl[b] = -0.5 * np.expm1(-2 * A * (w * np.mean(q**m, axis=1) ** (beta / m)).sum(-1))
    PL = 1 - (1 - pl["z"]) * (1 - pl["x"])
    return p_imp(PL[1:], PL[0])


def per_round(I, qp, params, t_c):
    """p_imp from F applied to each round's integrals I (n_imp, n_q, R), composed over the rounds
    as surrogate_pimp composes its bins, against the same arithmetic at I = 0."""
    I = np.concatenate([np.zeros((1,) + I.shape[1:]), I])
    types, e = qubit_types(params["d"]), (params["d"] + 1) / 2
    pl = {}
    for b in "zx":
        A, m = params[b]
        q, _ = basis_flip(I[:, relevant(b, types)], qp, t_c, b)
        pl[b] = -0.5 * np.expm1(-2 * A * (np.mean(q**m, axis=1) ** (e / m)).sum(-1))
    PL = 1 - (1 - pl["z"]) * (1 - pl["x"])
    return p_imp(PL[1:], PL[0])


def rho(a, b):
    return float(spearmanr(a, b).statistic)


def main():
    s = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    p = load_preset(s["preset"])
    p["design_face"] = s["face"]
    chip, qp = chip_from_preset(p), qp_from_preset(p)
    R, t_c, d = s["window"]["R"], p["t_c"], p["d_code"]
    e = (d + 1) / 2
    impacts = sobol_impacts(chip, s["impacts"])
    with open(OUT / "compare_rows.csv", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["study"] == "main"]
    base = next(r for r in rows if r["kind"] == "baseline")
    imp = [r for r in rows if r["kind"] == "impact"]
    names = list(dict.fromkeys(r["layout"] for r in imp))
    col = lambda key, f=float: {n: np.array([f(r[key]) for r in imp if r["layout"] == n]) for n in names}
    stim, saved_sur, kz, kx = col("p_imp"), col("surrogate"), col("k_z", int), col("k_x", int)
    shots, P_b = int(imp[0]["shots"]), float(base["pl"])
    cat = lambda dct, sel=names: np.concatenate([dct[n] for n in sel])

    # the layouts as compare built them: the best family from pareto.csv, the optimised maps from their CSVs
    with open(OUT / "pareto.csv", encoding="utf-8") as fh:
        par = {float(r["f"]): r for r in csv.DictReader(fh)}
    cap = p["phi_max"] * np.mean(~chip.keepout[s["face"]])
    layouts = {"none": np.zeros((chip.ny, chip.nx)), f"full {cap:g}": uniform_map(chip, cap)}
    for f in s["budgets"]:
        fam = [phi for name, extra, phi in families(chip, f, p["phi_max"])
               if name == par[f]["family"] and json.dumps(extra) == par[f]["family_params"]]
        layouts.update({f"uniform {f:g}": uniform_map(chip, f), f"family {f:g}": fam[0],
                        f"logical {f:g}": np.loadtxt(OUT / f"coverage_logical_{f:g}.csv", delimiter=","),
                        f"energy {f:g}": np.loadtxt(OUT / f"coverage_energy_{f:g}.csv", delimiter=",")})
    assert list(layouts) == names, (list(layouts), names)
    E = qp.f_ph * p["impact_energy"]
    X = {}
    for n, phi in layouts.items():  # surrogate_at's injected densities
        c = with_map(chip, phi)
        op, Gel, rel = chip_operator(c)
        X[n] = injected_density(E * (dose_maps(op, Gel, rel)[:, cell_of(c, impacts)] + first_flight(c, impacts)).T, qp)

    saved = json.loads((OUT / f"surrogate_d{d}.json").read_text(encoding="utf-8"))
    fits = {"saved": {"d": d, "z": tuple(saved["z"]), "x": tuple(saved["x"])}}
    fits["1600"] = load_or_fit(chip, qp, d, RESULTS / f"surrogate_d{d}_1600.json", n_maps=1600)
    big = json.loads((RESULTS / f"surrogate_d{d}_1600.json").read_text(encoding="utf-8"))
    types, quality = qubit_types(d), {}
    q_of = lambda raw, b: flip_probs(*np.moveaxis(training_set(chip, qp, d, raw["n_maps"], raw["seed"]), -1, 0), b, types)
    fits["beta"] = {"d": d}
    for b in "zx":
        q4, q16 = q_of(saved, b), q_of(big, b)
        counts = lambda src: (np.array(src[f"eps_{b}"], float), np.array(src[f"k_{b}"], float))
        assert np.allclose(F_beta(q4, *fits["saved"][b], e), F(q4, *fits["saved"][b], d), rtol=1e-12, atol=0)
        fits["beta"][b] = fit_beta(q16, *counts(big), (*fits["1600"][b], e))
        quality["saved", b] = fit_quality(q4, *counts(saved), *fits["saved"][b], e)
        quality["1600", b] = fit_quality(q16, *counts(big), *fits["1600"][b], e)
        quality["beta", b] = fit_quality(q16, *counts(big), *fits["beta"][b])
        assert quality["beta", b][0] <= quality["1600", b][0] + 1e-12  # beta = (d + 1) / 2 is inside its fit

    forms = {"saved fit, 400 maps": {n: surrogate_pimp(X[n], qp, fits["saved"], R, t_c)[0] for n in names}}
    assert max(np.abs(forms["saved fit, 400 maps"][n] - saved_sur[n]).max() for n in names) < 1e-6
    forms["refit, 1,600 maps"] = {n: surrogate_pimp(X[n], qp, fits["1600"], R, t_c)[0] for n in names}
    with_e = {"d": d, **{b: (*fits["saved"][b], e) for b in "zx"}}
    full = names[1]  # unsaturated, so a wrong composition would show
    assert np.allclose(pimp_beta(X[full], qp, with_e, R, t_c), forms["saved fit, 400 maps"][full], rtol=0, atol=1e-12)
    forms["free exponent, 1,600 maps"] = {n: pimp_beta(X[n], qp, fits["beta"], R, t_c) for n in names}
    # per_round on the instant-injection integrals of each round must repeat surrogate_pimp with one-round bins
    ends, rX = np.arange(1, R + 1), qp.r * X[full][..., None]
    I_inst = (np.log1p(rX * _phi(np.maximum(ends - 1, 0) * t_c, qp.s)) - np.log1p(rX * _phi(np.maximum(ends - 2, 0) * t_c, qp.s))) / qp.r
    assert np.allclose(per_round(I_inst, qp, fits["saved"], t_c), surrogate_pimp(X[full], qp, fits["saved"], R, t_c, bins=np.ones(R))[0],
                       rtol=0, atol=1e-12)
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
        jobs = {n: pool.submit(burst_integrals, chip, qp, layouts[n], impacts, R) for n in names}
        forms["time-resolved, forward only"] = {n: per_round(jobs[n].result(), qp, fits["saved"], t_c) for n in names}

    se = np.sqrt(0.25 / (len(impacts) * shots))
    sat = [n for n in names if abs((kz[n] / shots).mean() - 0.5) < 3 * se and abs((kx[n] / shots).mean() - 0.5) < 3 * se]
    uns = [n for n in names if n not in sat]
    picks = lambda pred: [min((f"{k} {f:g}" for k in KINDS), key=lambda m: pred[m].mean()) for f in s["budgets"]]
    decoder = picks(stim)
    fit_of = {"saved fit, 400 maps": "saved", "refit, 1,600 maps": "1600", "free exponent, 1,600 maps": "beta",
              "time-resolved, forward only": "saved"}
    table = []
    for form, pred in forms.items():
        key, chosen = fit_of[form], picks(pred)
        r_all, same = rho(cat(pred), cat(stim)), chosen == decoder
        params = [v for b in "zx" for v in (*fits[key][b], *([] if key == "beta" else [e]), *quality[key, b])]
        table.append([form, "verdict" if form.startswith("saved") else "reported", r_all,
                      rho(cat(pred, uns), cat(stim, uns)), rho([pred[n].mean() for n in names], [stim[n].mean() for n in names]),
                      "; ".join(chosen), "; ".join(decoder), same, bool(r_all >= 0.9 and same), *params])
    assert abs(table[0][2] - s["acceptance"]["spearman"]) < 1e-9 and table[0][7] == s["acceptance"]["same_best"]
    write("acceptance.csv", ["form", "role", "spearman", "spearman_unsaturated", "spearman_layout_means", "picks",
                             "decoder_picks", "same_best", "passed", "A_z", "m_z", "beta_z", "rms_ln_z", "worst_factor_z",
                             "A_x", "m_x", "beta_x", "rms_ln_x", "worst_factor_x"], table)

    S, O = cat(forms["saved fit, 400 maps"]), cat(stim)
    mask = np.concatenate([np.full(len(stim[n]), n in uns) for n in names])
    order, truth = np.argsort(S, kind="stable"), {}
    for b, k in (("z", kz), ("x", kx)):
        truth[b] = np.empty(len(S))
        truth[b][order] = isotonic_regression(cat(k)[order] / shots).x
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(DRAWS):
        o = p_imp(1 - (1 - rng.binomial(shots, truth["z"]) / shots) * (1 - rng.binomial(shots, truth["x"]) / shots), P_b)
        draws.append((rho(S, o), rho(S[mask], o[mask])))
    draws = np.array(draws)
    pz, px = cat(kz, sat) / shots, cat(kx, sat) / shots
    binomial = ((1 - px) ** 2 * pz * (1 - pz) + (1 - pz) ** 2 * px * (1 - px)) / shots / (1 - 2 * P_b) ** 2
    pl_sat = 1 - (1 - pz) * (1 - px)
    nb = int(base["shots"])
    q0 = {b: basis_flip(np.zeros(int(relevant(b, types).sum())), qp, t_c, b)[0] for b in "zx"}
    f0 = {b: float(F(q0[b], *fits["saved"][b], d)) for b in "zx"}  # the saved fit's eps per round at baseline noise
    dec0 = {b: 0.5 * (1 - (1 - 2 * int(base[f"k_{b}"]) / nb) ** (1 / R)) for b in "zx"}  # Eq. 6 inverted
    pb_fit = 1 - np.prod([1 - 0.5 * (1 - (1 - 2 * f0[b]) ** R) for b in "zx"])
    noise = [["decoded baseline P_L over the window", P_b, "", "", f"Protocol I, {nb} shots per basis, {R} rounds"],
             ["the saved fit's baseline P_L over the window", float(pb_fit), "", "", "F at baseline noise composed by Eq. 6"],
             *[[f"{who} baseline eps per round, {b.upper()}", v[b], "", "", note] for b in "zx"
               for who, v, note in (("decoded", dec0, "Eq. 6 inverted"), ("the saved fit's", f0, "F at baseline noise"))],
             ["saturated layouts", len(sat), "", "", "; ".join(sat)],
             ["mean P_L over the saturated layouts", float(pl_sat.mean()), "", "", "a fully random logical qubit gives 0.75"],
             ["p_imp of a fully random logical qubit", float((0.75 - P_b) / (1 - 2 * P_b)), "", "", "(0.75 - P_b) / (1 - 2 P_b)"],
             ["variance of the saturated layouts' p_imp over binomial shot noise",
              float(cat(stim, sat).var(ddof=1) / binomial.mean()), "", "", "1 when they differ only by shot noise"],
             ["Spearman of the saved fit within the saturated layouts", rho(cat(forms["saved fit, 400 maps"], sat), cat(stim, sat)),
              "", "", ""]]
    for j, label in enumerate(("all layouts", "unsaturated layouts")):
        lo, hi = np.percentile(draws[:, j], [2.5, 97.5])
        noise.append([f"exact ranking against redrawn shots: {label}", float(draws[:, j].mean()), float(lo), float(hi),
                      f"{DRAWS} draws, 2.5 and 97.5 percentiles"])
    write("acceptance_checks.csv", ["check", "value", "low", "high", "note"], noise)
    print("acceptance", "PASS" if table[0][8] else "FAIL", "| fallbacks passing:", [t[0] for t in table[1:] if t[8]] or "none")


if __name__ == "__main__":
    main()
