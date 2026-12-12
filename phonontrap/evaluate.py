"""Evaluation that does not lean on the surrogate: time-resolved phonons, the quasiparticle ODE per
qubit and impact, Pauli rates per round and Protocol I decoding at Sobol impacts; the window rule;
and the layout comparison behind the README's questions."""
import csv
import dataclasses
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.stats import qmc, spearmanr

from .geometry import cell_centres, cell_of, chip_from_preset
from .islands import dither, write_islands_csv
from .optimise import KEV, Objective, families, optimise
from .phonon import chip_operator, dose_maps, electrode_matrix, first_flight as flight, time_steps, transient
from .presets import load_preset
from .qec import bootstrap_ci, failures, noisy_circuit, p_imp, paired_ratio_ci, wilson
from .qp import injected_density, op_pauli, qp_from_preset, riccati_step, round_integrals, round_pauli, t1_coefficient
from .surrogate import load_or_fit, surrogate_pimp

BASE_CHUNK = 20_000  # baseline shots per pool job
PARETO = (0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.26, 0.32, 0.4, 0.5, 0.64)
ENERGIES = (30, 100, 300, 1000)  # keV
VARIANTS = {"Cu 0.5 um": {"design_thickness": 0.5e-6}, "die 20 mm": {"die_size": [20e-3, 20e-3]},
            "d = 3": {"d_code": 3}, "r = 1/(100 ns)": {"r": 1e7}}  # Q3: one change at a time
T1_POISONED = 10e-6  # a qubit is poisoned while T1^qp is below this (Yelton; V2)


def sobol_impacts(chip, n=64):
    """(n, 2) impact points in m: the first n points of the 2-D Sobol sequence scrambled with rng 0
    (a fixed seed, so every study uses the same points), scaled by the die."""
    return qmc.Sobol(2, scramble=True, rng=0).random(n) * [chip.Lx, chip.Ly]


def with_map(chip, phi):
    """The chip with phi (ny, nx) as its design film's coverage, checked as chip_from_preset checks it."""
    phi = np.asarray(phi, float)
    if phi.shape != (chip.ny, chip.nx) or np.any(phi < 0) or np.any(phi > 1):
        raise ValueError(f"the map must be ({chip.ny}, {chip.nx}) with values in [0, 1]")
    if np.any(phi[chip.keepout[chip.design_face]] > 0):
        raise ValueError("the map puts film in keep-out cells")
    return dataclasses.replace(chip, design=dataclasses.replace(chip.design, coverage=phi))


def uniform_map(chip, f):
    """Coverage of copper area f times the die, spread evenly over the design face's allowed cells."""
    allowed = ~chip.keepout[chip.design_face]
    return allowed * (f / allowed.mean())


def burst_integrals(chip, qp, phi, impacts, R, first_flight=True, depth=None, energy=None):
    """I (n_imp, n_q, R): the integral of x over each round at every qubit, for impacts that land
    after round 1. One adjoint transient from the electrodes gives every impact's absorption rate
    (reciprocity, as test_adjoint_matches_forward checks); the first flight adds the instant part,
    from depth (None spreads it over the depth). energy defaults to the preset's impact_energy."""
    if R < 2:
        raise ValueError("the window needs at least 2 rounds: the impact lands after round 1")
    c = with_map(chip, phi)
    t_c = c.preset["t_c"]
    impacts = np.atleast_2d(np.asarray(impacts, float))
    op, Gel, s = chip_operator(c)
    cells = cell_of(c, impacts)
    probe = sp.csr_matrix((np.ones(len(cells)), (np.arange(len(cells)), cells)), shape=(len(cells), c.ncell))
    dt = time_steps((R - 1) * t_c)
    t, adj = transient(op, Gel.T, probe, dt)
    Q = qp.f_ph * (c.preset["impact_energy"] if energy is None else energy)
    g = injected_density(Q * adj / c.h**2 * s[cells][None, :, None], qp)
    x0 = injected_density(Q * flight(c, impacts, depth).T, qp) if first_flight else np.zeros(g.shape[1:])
    I = round_integrals(g, dt[: len(t)], x0, t_c, R - 1, qp)
    return np.concatenate([np.zeros(I.shape[:-1] + (1,)), I], -1)


def burst_rates(chip, qp, phi, impacts, R, mode="round", first_flight=True, depth=None, energy=None):
    """Pauli rates per impact, {"round": (n_imp, R, n_q, 3)} from round_pauli, or in mode "gate"
    {"H", "CX", "M"} from Baity's per-operation channel (op_pauli) at each round's mean x."""
    if mode not in ("round", "gate"):
        raise ValueError(f"mode must be 'round' or 'gate', got {mode!r}")
    I = np.moveaxis(burst_integrals(chip, qp, phi, impacts, R, first_flight, depth, energy), 2, 1)
    t_c = chip.preset["t_c"]
    if mode == "round":
        return {"round": np.stack(round_pauli(I, qp, t_c), -1)}
    return {k: np.stack(op_pauli(I / t_c, qp, chip.preset[tk]), -1) for k, tk in (("H", "t_H"), ("CX", "t_CX"), ("M", "t_M"))}


def window_pl(eps, R):
    """Baseline P_L after R rounds from the per-round eps {"z", "x"}: Baity Eq. 6 in each basis,
    the bases combined as independent."""
    R = np.asarray(R, float)
    return 1 - np.prod([1 - 0.5 * (1 - (1 - 2 * e) ** R) for e in eps.values()], axis=0)


def choose_window(chip, qp, impacts, eps, R_min=300, horizon=100_000):
    """(R, truncated). R is the smallest window of at least R_min rounds after which every qubit's
    flip probability per round (P_X + P_Y + P_Z) stays within 1 % of baseline, for every impact on
    the chip without its design film. If the baseline P_L (window_pl) would pass 0.25 first, R is
    the largest window that keeps it at or below 0.25 and truncated is True. horizon bounds the
    search when the baseline hardly fails."""
    if window_pl(eps, horizon) <= 0.25:
        cap = horizon
    else:
        lo, hi = 0, horizon  # window_pl(lo) <= 0.25 < window_pl(hi)
        while hi - lo > 1:
            mid = (lo + hi) // 2
            lo, hi = (mid, hi) if window_pl(eps, mid) <= 0.25 else (lo, mid)
        cap = lo
    if cap < 2:
        raise ValueError("the baseline alone passes P_L = 0.25 within 2 rounds")
    if cap < R_min:
        return cap, True
    t_c = chip.preset["t_c"]
    I = burst_integrals(chip, qp, np.zeros((chip.ny, chip.nx)), impacts, cap)
    flips = np.sum(round_pauli(I, qp, t_c), axis=0)  # (n_imp, n_q, cap)
    base = np.sum(round_pauli(np.zeros(len(chip.qubits)), qp, t_c), axis=0)[:, None]
    noisy = np.flatnonzero(np.any(np.abs(flips - base) > 0.01 * base, axis=(0, 1)))
    if len(noisy) and noisy[-1] == cap - 1:  # still above 1 % when the cap is reached
        return cap, True
    return max(R_min, int(noisy[-1]) + 1 if len(noisy) else 0), False


def baseline_window(chip, qp, impacts, shots=200_000, seed=0):
    """(R, truncated, eps): choose_window with each basis's per-round eps found by inverting Eq. 6 on
    the baseline memory experiment decoded over 300 rounds (Protocol I), shots each, Stim seeds seed
    (Z) and seed + 1 (X). While a basis fails 40 % of the time or more, the run is cut tenfold.
    Protocol II, one noisy round between noiseless ones, understates the long-run rate several times."""
    d, t_c, n_q = chip.preset["d_code"], chip.preset["t_c"], len(chip.qubits)
    R = 300
    while True:
        P = {b: _decode(d, b, np.zeros((n_q, R)), qp, t_c, shots, seed + i) / shots for i, b in enumerate("zx")}
        if max(P.values()) < 0.4 or R == 1:
            break
        R = max(1, R // 10)
    eps = {b: 0.5 * (1 - max(1 - 2 * P[b], 1e-12) ** (1 / R)) for b in "zx"}
    return (*choose_window(chip, qp, impacts, eps), eps)


def _decode(d, basis, I, qp, t_c, shots, seed):
    """Failed shots of the memory circuit whose per-round rates follow from round integrals I (n_q, R)."""
    rates = np.stack(round_pauli(np.asarray(I).T, qp, t_c), -1)
    return failures(noisy_circuit(d, basis, {"round": rates}), shots, seed)


def _combine(pz, px):
    return 1 - (1 - pz) * (1 - px)


def evaluate(preset, layouts, impacts, shots=20000, workers=None, window=None, base_shots=200_000, energy=None,
             first_flight=True, pairs=(), first_layout=0):
    """Protocol I for every layout (name -> coverage map of the design film), impact and basis in a
    process pool, against a baseline decoded once per basis with base_shots. Stim seeds are
    1,000,000 layout + 1,000 impact + basis, layouts numbered from first_layout, the baseline as the
    next layout with its shot chunks as impacts. window (R, truncated) None picks it by
    baseline_window (seeds of the layout after the baseline). Rows (dicts, kind "baseline", "impact",
    "mean" or "ratio"): per impact P_L and p_imp with an interval from the two bases' Wilson bounds;
    per layout the mean p_imp over impacts with a bootstrap interval; per pair (a, b) the paired
    ratio of their means. Every row carries R and truncated."""
    p = load_preset(preset) if isinstance(preset, str) else preset
    chip, qp = chip_from_preset(p), qp_from_preset(p)
    d, t_c, n_q = p["d_code"], p["t_c"], len(chip.qubits)
    impacts = np.atleast_2d(np.asarray(impacts, float))
    names, n0 = list(layouts), first_layout
    if window is None:
        R, truncated, _ = baseline_window(chip, qp, impacts, base_shots, 1_000_000 * (n0 + len(names) + 1))
    else:
        R, truncated = window
    with ProcessPoolExecutor(max_workers=workers or os.cpu_count()) as pool:
        bursts = {name: pool.submit(burst_integrals, chip, qp, layouts[name], impacts, R, first_flight, None, energy)
                  for name in names}
        sizes = [BASE_CHUNK] * (base_shots // BASE_CHUNK) + ([base_shots % BASE_CHUNK] if base_shots % BASE_CHUNK else [])
        zero = np.zeros((n_q, R))
        base_jobs = {b: [pool.submit(_decode, d, b, zero, qp, t_c, n, 1_000_000 * (n0 + len(names)) + 1000 * j + i)
                         for j, n in enumerate(sizes)] for i, b in enumerate("zx")}
        jobs = {}
        for li, name in enumerate(names):
            I = bursts.pop(name).result()
            for i in range(len(impacts)):
                for bi, b in enumerate("zx"):
                    jobs[name, i, b] = pool.submit(_decode, d, b, I[i], qp, t_c, shots, 1_000_000 * (n0 + li) + 1000 * i + bi)
        k_base = {b: sum(f.result() for f in base_jobs[b]) for b in "zx"}
        k = {key: f.result() for key, f in jobs.items()}
    common = {"R": R, "truncated": truncated}
    wb = {b: wilson(k_base[b], base_shots) for b in "zx"}
    P_b = _combine(wb["z"][0], wb["x"][0])
    rows = [{"kind": "baseline", "layout": "baseline", "shots": base_shots, "k_z": k_base["z"], "k_x": k_base["x"],
             "pl": P_b, "pl_low": _combine(wb["z"][1], wb["x"][1]), "pl_high": _combine(wb["z"][2], wb["x"][2]), **common}]
    per = {}
    for name in names:
        values = []
        for i, (x, y) in enumerate(impacts):
            wz, wx = wilson(k[name, i, "z"], shots), wilson(k[name, i, "x"], shots)
            pl = _combine(wz[0], wx[0])
            values.append(p_imp(pl, P_b))
            rows.append({"kind": "impact", "layout": name, "impact": i, "x_mm": x * 1e3, "y_mm": y * 1e3, "shots": shots,
                         "k_z": k[name, i, "z"], "k_x": k[name, i, "x"], "pl": pl, "p_imp": values[-1],
                         "p_imp_low": p_imp(_combine(wz[1], wx[1]), P_b), "p_imp_high": p_imp(_combine(wz[2], wx[2]), P_b),
                         **common})
        per[name] = np.array(values)
        m, lo, hi = bootstrap_ci(per[name])
        rows.append({"kind": "mean", "layout": name, "p_imp": m, "p_imp_low": lo, "p_imp_high": hi, **common})
    for a, b in pairs:
        r, lo, hi = paired_ratio_ci(per[a], per[b])
        rows.append({"kind": "ratio", "layout": f"{a} / {b}", "p_imp": r, "p_imp_low": lo, "p_imp_high": hi, **common})
    return rows


def surrogate_at(chip, qp, phi, impacts, params, R, energy=None, first_flight=True):
    """Surrogate p_imp (n_imp,) at impact points for the coverage map phi, as the optimiser's
    Objective computes it: the steady dose of the impact's cell injected at once, plus the first
    flight from the point itself."""
    c = with_map(chip, phi)
    impacts = np.atleast_2d(np.asarray(impacts, float))
    op, Gel, s = chip_operator(c)
    frac = dose_maps(op, Gel, s)[:, cell_of(c, impacts)]
    if first_flight:
        frac = frac + flight(c, impacts)
    Q = qp.f_ph * (c.preset["impact_energy"] if energy is None else energy)
    return surrogate_pimp(injected_density(Q * frac.T, qp), qp, params, R, c.preset["t_c"])[0]


def impact_maps(chip, qp, phi, xy, t_end, depth=None, energy=None):
    """Maps (ny, nx) after one impact at xy on the chip with coverage map phi, read as V2 reads its
    row: "dose", the fraction of the phonon energy that an electrode in the cell would absorb (first
    flight plus walk); "peak_x", the largest x_qp there up to t_end; "poisoned", how long (s)
    T1^qp = 1 / (c x) stays below 10 us. Every cell holds a virtual electrode of the chip's kind,
    which probes the field without absorbing from it."""
    c = with_map(chip, phi)
    op, _, s = chip_operator(c)
    v = dataclasses.replace(c, qubits=cell_centres(c.nx, c.ny, c.h), qubit_ids=list(range(c.ncell)))
    G = electrode_matrix(v)
    cell = cell_of(c, [xy])[0]
    init = np.zeros(c.ncell)
    init[cell] = s[cell] / c.h**2
    B = flight(v, [xy], depth)[:, 0]
    E = qp.f_ph * (c.preset["impact_energy"] if energy is None else energy)
    dt = time_steps(t_end)
    t, P = transient(op, init * E, G, dt)
    x = injected_density(E * B, qp)
    peak, poisoned, x_th = x.copy(), np.zeros(c.ncell), 1 / (t1_coefficient(qp) * T1_POISONED)
    for k, step in enumerate(dt):
        x = riccati_step(x, injected_density(P[k, :, 0], qp) if k < len(t) else 0.0, step, qp.s, qp.r)[0]
        peak = np.maximum(peak, x)
        poisoned += step * (x > x_th)
    dose = G @ op.solve(init) * c.h**2 + B
    return {k: m.reshape(c.ny, c.nx) for k, m in (("dose", dose), ("peak_x", peak), ("poisoned", poisoned))}


def _optimise(chip, qp, f, kind, start, params, R, max_iter):
    r = optimise(chip, qp, f, face=chip.design_face, kind=kind, starts=(start,), max_iter=max_iter, params=params, rounds=R)[0]
    return r.phi, r.history


def _best_family(chip, qp, f, params, R):
    """(J, name, family params, phi) of the family member with the lowest surrogate J at budget f,
    and the surrogate J of uniform coverage."""
    obj = Objective(chip, qp, "logical", params=params, rounds=R)
    best = min(((obj(phi)[0], name, extra, phi) for name, extra, phi in families(chip, f, chip.preset["phi_max"])),
               key=lambda m: m[0])
    return best, obj(uniform_map(chip, f))[0]


def _design(p, out, fs, energy_fs, n_impacts, base_shots, seed, starts, max_iter, workers):
    """Surrogate fit, impacts, window, optimised maps (every start) and the best family at each budget."""
    chip, qp = chip_from_preset(p), qp_from_preset(p)
    d = p["d_code"]
    params = load_or_fit(chip, qp, d, Path(out) / f"surrogate_d{d}.json", workers=workers)
    impacts = sobol_impacts(chip, n_impacts)
    R, truncated, eps = baseline_window(chip, qp, impacts, base_shots, seed)
    with ProcessPoolExecutor(max_workers=workers or os.cpu_count()) as pool:
        opt = {(f, kind, s): pool.submit(_optimise, chip, qp, f, kind, s, params, R, max_iter)
               for f in fs for kind in (("logical", "energy") if f in energy_fs else ("logical",)) for s in starts}
        fam = {f: pool.submit(_best_family, chip, qp, f, params, R) for f in fs}
        opt = {key: job.result() for key, job in opt.items()}
        fam = {f: job.result() for f, job in fam.items()}
    best = {}
    for (f, kind, s), (phi, history) in opt.items():
        if (f, kind) not in best or history[-1] < best[f, kind][1][-1]:
            best[f, kind] = (phi, history)
    spread = {(f, kind): [opt[f, kind, s][1][-1] for s in starts] for f, kind in best}
    return {"chip": chip, "qp": qp, "params": params, "impacts": impacts, "window": (R, truncated), "eps": eps,
            "maps": {key: v[0] for key, v in best.items()}, "J": spread, "family": fam}


def _stim(rows, name):
    return np.array([r["p_imp"] for r in rows if r["kind"] == "impact" and r["layout"] == name])


def _row(rows, kind, layout):
    r = next(r for r in rows if r["kind"] == kind and r["layout"] == layout)
    return [r["p_imp"], r["p_imp_low"], r["p_imp_high"]]


def compare(preset, budgets=(0.05, 0.10, 0.20, 0.32), out="examples", shots=1000, side_shots=500, n_impacts=64,
            workers=None, base_shots=200_000, face="back", starts=("uniform", 1, 2, 3), max_iter=300, pareto=PARETO,
            energies=ENERGIES, variants=VARIANTS, q_budget=0.10, q3_budgets=(0.10, 0.32), figures=True):
    """The layout comparison. Main study at the budgets: no copper, uniform, the best family member
    (surrogate grid search), maps optimised for logical failure and for absorbed energy (best of the
    starts), and the full island grid (phi_max everywhere allowed), each decoded at n_impacts Sobol
    impacts with shots per basis, plus the surrogate's p_imp at the same impacts for the acceptance
    test. The surrogate Pareto sweep covers pareto and the budgets. Side studies with side_shots:
    Q4 (the optimised maps without the first flight), the energies (uniform and optimised at
    q_budget), and Q3 (each variant's uniform, family and optimised maps at q3_budgets, with its own
    fit, impacts and window). Writes compare_rows.csv, pareto.csv, summary.json, coverage and island
    CSVs and, with figures, the PNGs to out; returns the summary."""
    t0 = time.perf_counter()
    log = lambda msg: print(f"[{(time.perf_counter() - t0) / 60:5.1f} min] {msg}", flush=True)
    p = load_preset(preset) if isinstance(preset, str) else dict(preset)
    p["design_face"] = face
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    q = q_budget
    sweep = sorted(set(pareto) | set(budgets) | {q} | set(q3_budgets))
    n = [1]  # next free layout number for Stim seeds; 0 is the main window's baseline

    def run(pp, layouts, impacts, n_shots, window, study, **kw):
        rows = evaluate(pp, layouts, impacts, n_shots, workers, window, base_shots, first_layout=n[0], **kw)
        n[0] += len(layouts) + 2  # the layouts, the baseline and the window that evaluate could have picked
        log(f"{study}: decoded {len(layouts)} layouts")
        return [{"study": study, **r} for r in rows]

    main = _design(p, out, sweep, set(budgets), n_impacts, base_shots, 0, starts, max_iter, workers)
    chip, qp, params, impacts, (R, truncated) = (main[k] for k in ("chip", "qp", "params", "impacts", "window"))
    log(f"main study designed: R = {R} rounds (truncated {truncated}), eps {main['eps']}")
    cap = p["phi_max"] * np.mean(~chip.keepout[face])
    layouts = {"none": np.zeros((chip.ny, chip.nx)), f"full {cap:g}": uniform_map(chip, cap)}
    for f in budgets:
        layouts.update({f"uniform {f:g}": uniform_map(chip, f), f"family {f:g}": main["family"][f][0][3],
                        f"logical {f:g}": main["maps"][f, "logical"], f"energy {f:g}": main["maps"][f, "energy"]})
    pairs = [pair for f in budgets for pair in ((f"logical {f:g}", f"family {f:g}"), (f"logical {f:g}", f"uniform {f:g}"),
                                                (f"energy {f:g}", f"logical {f:g}"))]
    rows = run(p, layouts, impacts, shots, (R, truncated), "main", pairs=pairs)
    sur = {name: surrogate_at(chip, qp, phi, impacts, params, R) for name, phi in layouts.items()}
    for r in rows:
        if r["kind"] == "impact":
            r["surrogate"] = sur[r["layout"]][r["impact"]]
    stim = {name: _stim(rows, name) for name in layouts}
    rho = float(spearmanr(np.concatenate(list(sur.values())), np.concatenate(list(stim.values()))).statistic)
    best = {}
    for f in budgets:
        cands = [f"{kind} {f:g}" for kind in ("uniform", "family", "logical", "energy")]
        best[f"{f:g}"] = {"surrogate": min(cands, key=lambda m: sur[m].mean()), "stim": min(cands, key=lambda m: stim[m].mean())}
    obj = Objective(chip, qp, "logical", params=params, rounds=R)
    A_die = chip.Lx * chip.Ly
    same = all(b["surrogate"] == b["stim"] for b in best.values())
    summary = {"preset": p["name"], "face": face, "budgets": list(budgets), "shots": shots, "side_shots": side_shots,
               "base_shots": base_shots, "impacts": n_impacts, "starts": [str(s) for s in starts],
               "window": {"R": R, "truncated": truncated, "eps": main["eps"]},
               "acceptance": {"spearman": rho, "same_best": same, "passed": rho >= 0.9 and same}, "best": best,
               "spread": {f"{f:g}": {kind: main["J"][f, kind] for kind in ("logical", "energy")} for f in budgets},
               "q2": [{"budget": f, "moved": float(np.abs(main["maps"][f, "logical"] - main["maps"][f, "energy"]).sum()
                                                   * chip.h**2 / (2 * f * A_die)),
                       "logical": _row(rows, "mean", f"logical {f:g}"), "energy": _row(rows, "mean", f"energy {f:g}"),
                       "energy/logical": _row(rows, "ratio", f"energy {f:g} / logical {f:g}"),
                       "J_logical_of_energy_map": float(obj(main["maps"][f, "energy"])[0])} for f in budgets]}
    pareto_rows = []
    for f in sweep:
        (J_fam, fam_name, fam_params, _), J_uni = main["family"][f]
        J = main["J"][f, "logical"]
        pareto_rows.append({"f": f, "J_uniform": J_uni, "J_family": J_fam, "family": fam_name,
                            "family_params": json.dumps(fam_params), "J_optimised": min(J), "J_optimised_max": max(J)})
    for f in budgets:
        np.savetxt(out / f"coverage_logical_{f:g}.csv", main["maps"][f, "logical"], delimiter=",", fmt="%.6g")
        np.savetxt(out / f"coverage_energy_{f:g}.csv", main["maps"][f, "energy"], delimiter=",", fmt="%.6g")
        write_islands_csv(out / f"islands_logical_{f:g}.csv",
                          dither(main["maps"][f, "logical"], chip, p["island_pitch"], p["island_side"], p["phi_max"]))
    _write(out, rows, pareto_rows, summary, t0)
    log(f"main study written: Spearman {rho:.3f}, same best {same}")

    no_flight = run(p, {f"logical {f:g}": main["maps"][f, "logical"] for f in budgets}, impacts, side_shots,
                    (R, truncated), "q4 no first flight", first_flight=False)
    summary["q4"] = []
    for f in budgets:
        r, lo, hi = paired_ratio_ci(_stim(no_flight, f"logical {f:g}"), stim[f"logical {f:g}"])
        summary["q4"].append({"budget": f, "first_flight_share": [1 - r, 1 - hi, 1 - lo]})
    rows += no_flight
    pair = (f"logical {q:g}", f"uniform {q:g}")
    E0 = p["impact_energy"] / KEV
    summary["energies"] = [{"energy_keV": E0, "uniform": _row(rows, "mean", pair[1]), "logical": _row(rows, "mean", pair[0]),
                            "logical/uniform": _row(rows, "ratio", " / ".join(pair))}] if q in budgets else []
    for E in sorted(set(energies) - {E0}):
        er = run(p, {pair[1]: uniform_map(chip, q), pair[0]: main["maps"][q, "logical"]}, impacts, side_shots,
                 (R, truncated), f"energy {E:g} keV", energy=E * KEV, pairs=[pair])
        summary["energies"].append({"energy_keV": E, "uniform": _row(er, "mean", pair[1]), "logical": _row(er, "mean", pair[0]),
                                    "logical/uniform": _row(er, "ratio", " / ".join(pair))})
        rows += er
    _write(out, rows, pareto_rows, summary, t0)

    summary["q3"] = []
    q3 = lambda rr, f, extra: {"budget": f, **extra, **{k: _row(rr, "mean", f"{k} {f:g}") for k in ("uniform", "family", "logical")},
                               "logical/family": _row(rr, "ratio", f"logical {f:g} / family {f:g}"),
                               "logical/uniform": _row(rr, "ratio", f"logical {f:g} / uniform {f:g}")}
    summary["q3"] += [q3(rows, f, {"variant": "as preset", "R": R, "truncated": truncated}) for f in q3_budgets if f in budgets]
    for name, change in variants.items():
        pv = {**p, **change}
        v = _design(pv, out, q3_budgets, (), n_impacts, base_shots, 1_000_000 * n[0], starts, max_iter, workers)
        n[0] += 1
        vl, vpairs = {}, []
        for f in q3_budgets:
            vl.update({f"uniform {f:g}": uniform_map(v["chip"], f), f"family {f:g}": v["family"][f][0][3],
                       f"logical {f:g}": v["maps"][f, "logical"]})
            vpairs += [(f"logical {f:g}", f"family {f:g}"), (f"logical {f:g}", f"uniform {f:g}")]
        vr = run(pv, vl, v["impacts"], side_shots, v["window"], f"q3 {name}", pairs=vpairs)
        summary["q3"] += [q3(vr, f, {"variant": name, "R": v["window"][0], "truncated": v["window"][1],
                                     "J": {"uniform": v["family"][f][1], "family": v["family"][f][0][0],
                                           "logical": min(v["J"][f, "logical"])}}) for f in q3_budgets]
        rows += vr
        _write(out, rows, pareto_rows, summary, t0)

    if figures:
        from . import plots
        xy = cell_centres(chip.nx, chip.ny, chip.h)[cell_of(chip, [[chip.Lx / 2, chip.Ly / 2]])[0]]
        shown = {"no copper": layouts["none"], f"uniform {q:g}": uniform_map(chip, q),
                 f"optimised {q:g}": main["maps"][q, "logical"]}
        fields = {name: impact_maps(chip, qp, phi, xy, R * p["t_c"]) for name, phi in shown.items()}
        plots.all_figures(out, chip, p, main["maps"], budgets, pareto_rows, rows, fields, xy)
        log("figures written")
    summary["runtime_s"] = time.perf_counter() - t0
    _write(out, rows, pareto_rows, summary, t0)
    log("done")
    return summary


ROW_FIELDS = ["study", "kind", "layout", "impact", "x_mm", "y_mm", "shots", "k_z", "k_x", "pl", "pl_low", "pl_high",
              "p_imp", "p_imp_low", "p_imp_high", "surrogate", "R", "truncated"]


def _write(out, rows, pareto_rows, summary, t0):
    """compare_rows.csv, pareto.csv and summary.json, rewritten after each study so a crash keeps the rest."""
    with open(out / "compare_rows.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, ROW_FIELDS, restval="")
        w.writeheader()
        w.writerows(rows)
    with open(out / "pareto.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, list(pareto_rows[0]))
        w.writeheader()
        w.writerows(pareto_rows)
    (out / "summary.json").write_text(json.dumps({**summary, "elapsed_s": time.perf_counter() - t0}, indent=1,
                                                 default=float), encoding="utf-8")
