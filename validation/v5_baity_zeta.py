"""V5: the share of the burst penalty that full back-side copper removes, after Baity (design:
Validation, V5).

baity2026 scaled as in Baity's Fig. 3(b): a 40 mm die, 4 mm pitch, distance 3, Z basis (Baity:
"bitflip errors for Z-basis measurements"), Baity's per-operation noise
without the frequency-shift term (a_shift 0). Full back-side Cu films of 0, 200 nm, 500 nm and
13 um. 64 muon strikes through the die at a fixed impact set (the first 64 points of
the 2-D Sobol sequence scrambled with rng 0, scaled by the die; Baity: "a two-dimensional Sobol
sequence that is scaled by the chip dimensions"), each depositing the PDG minimum-ionising loss over 525 um of silicon,
spread uniformly over the depth. The strike comes after round 1 of N_c = 1500 rounds of 1 us.

Phonons: one adjoint transient per chip gives every strike's absorption rate at every qubit
(reciprocity), plus the first flight. Quasiparticles: the mean x over each round from
round_integrals. Each round's Pauli rates go through Protocol II (16,384 shots);
a round whose rates all lie within 1 % of the baseline reuses the baseline eps. p_L after each
round composes the eps (Baity Eq. 6); zeta_c is the cycle average of p_L(mu) - p_L(no mu) (Eq. 7)
averaged over the strikes; delta = |zeta_c(t) - zeta_c(0)| / zeta_c(0) (Eq. 13, as a magnitude).
Pass: delta(13 um) >= delta(500 nm) >= delta(200 nm), each within 0.10 of Baity's 0.98, 0.96 and
0.90. Reported beside it: strikes of 100 and 400 keV, and an edge loss of 2 %.
Writes validation/results/v5_baity_zeta.csv, and the per-strike zeta_c of every case to
v5_zeta_per_strike.npz as each case finishes. Takes about 70 minutes on 12 cores.
Run from the repository root: python validation/v5_baity_zeta.py"""
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy.sparse as sp
from scipy.constants import e
from scipy.stats import qmc

from common import RESULTS, write
from phonontrap.geometry import cell_of, chip_from_preset, grid_shape
from phonontrap.phonon import chip_operator, first_flight, time_steps, transient
from phonontrap.presets import load_preset
from phonontrap.qec import compose_eq6, paired_ratio_ci, protocol2_eps, qubit_types
from phonontrap.qp import injected_density, op_pauli, qp_from_preset, round_integrals

KEV = 1e3 * e
MUON = load_preset("baity2026")["muon_energy"]  # 203.5 keV; the preset entry cites the PDG table
D_CODE, N_C, SHOTS, N_IMP = 3, 1500, 16384, 64
THICK = (0.0, 200e-9, 500e-9, 13e-6)
BAITY = {200e-9: 0.90, 500e-9: 0.96, 13e-6: 0.98}
TOL = 0.10
P_WALLS = (0.025, 0.02)
ENERGIES = (MUON, 100 * KEV, 400 * KEV)


def scaled_preset():
    p = load_preset("baity2026")
    p.update(die_size=[40e-3, 40e-3], pitch=4e-3, d_code=D_CODE, a_shift=0.0)
    return p


def chip_for(p, t, p_wall):
    q = dict(p, p_wall=p_wall, design_thickness=t if t > 0 else p["design_thickness"])
    nx, ny = grid_shape(*q["die_size"], q["grid"])
    return chip_from_preset(q, design=np.ones((ny, nx)) if t > 0 else None)


def round_x(chip, qp, impacts, energies, t_c):
    """Mean x per round (n_E, n_imp, n_q, N_c) for strikes after round 1, from one adjoint transient:
    the field from each electrode, read at the strike cells, is that electrode's absorption rate
    after a unit release there (test_adjoint_matches_forward)."""
    op, Gel, s = chip_operator(chip)
    cells = cell_of(chip, impacts)
    probe = sp.csr_matrix((np.ones(len(cells)), (np.arange(len(cells)), cells)), shape=(len(cells), chip.ncell))
    dt = time_steps((N_C - 1) * t_c)
    t, adj = transient(op, Gel.T, probe, dt)
    rate = adj / chip.h**2 * s[cells][None, :, None]  # (K, n_imp, n_q): absorbed fraction per second
    B = first_flight(chip, impacts).T  # (n_imp, n_q), strikes spread over the depth
    out = []
    for E in energies:
        Eph = qp.f_ph * E
        I = round_integrals(injected_density(Eph * rate, qp), dt[: len(t)], injected_density(Eph * B, qp),
                            t_c, N_C - 1, qp)
        out.append(np.concatenate([np.zeros(I.shape[:-1] + (1,)), I], -1) / t_c)
    return np.array(out), len(t)


def op_rates(xbar, qp, p):
    """{"H", "CX", "M"}: (..., 3) Pauli rates of Baity's per-operation channel at mean density xbar."""
    return {k: np.stack(op_pauli(xbar, qp, p[tk]), -1) for k, tk in (("H", "t_H"), ("CX", "t_CX"), ("M", "t_M"))}


def eps_rounds(xbar, qp, p, eps0, base, seed, pool):
    """eps (n_imp, N_c): Protocol II per round, the baseline eps where every rate is within 1 % of it."""
    r = op_rates(np.moveaxis(xbar, -1, 1), qp, p)  # (n_imp, N_c, n_q, 3)
    quiet = np.ones(xbar.shape[0:1] + xbar.shape[-1:], bool)
    for k, v in r.items():
        quiet &= np.all(np.abs(v - base[k]) <= 0.01 * base[k], axis=(2, 3))
    eps = np.full(quiet.shape, eps0)
    idx = np.argwhere(~quiet)
    jobs = [(D_CODE, "z", {k: v[i, n] for k, v in r.items()}, SHOTS, seed + 2000 * i + n, "gate") for i, n in idx]
    if jobs:
        res = list(pool.map(protocol2_eps, *zip(*jobs), chunksize=128))
        eps[idx[:, 0], idx[:, 1]] = [x for x, _ in res]
    return eps, len(jobs)


def main():
    RESULTS.mkdir(exist_ok=True)
    p = scaled_preset()
    qp = qp_from_preset(p)
    impacts = qmc.Sobol(2, scramble=True, rng=0).random(N_IMP) * p["die_size"]
    n_q = len(qubit_types(D_CODE))
    base = op_rates(np.zeros(n_q), qp, p)
    eps0 = protocol2_eps(D_CODE, "z", base, SHOTS, 0, "gate")[0]
    pl_base = compose_eq6(np.full(N_C, eps0))
    print(f"baseline eps {eps0:.3g}", flush=True)
    X = {}  # every transient first, so the cached LUs (up to 2.5 GB) are gone before the Stim workers start
    for p_wall in P_WALLS:
        for t in THICK:
            t0 = time.perf_counter()
            energies = ENERGIES if p_wall == P_WALLS[0] else ENERGIES[:1]
            xs, steps = round_x(chip_for(p, t, p_wall), qp, impacts, energies, p["t_c"])
            X.update({(p_wall, E, t): x for E, x in zip(energies, xs)})
            print(f"p_wall {p_wall} Cu {t * 1e9:g} nm: transient {steps} steps, {time.perf_counter() - t0:.0f} s, "
                  f"peak round x {xs.max():.3g}", flush=True)
    zeta = {}
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
        for (p_wall, E, t), xbar in X.items():
            t0 = time.perf_counter()
            seed = 10_000_000 * (1 + THICK.index(t)) + 1_000_000 * P_WALLS.index(p_wall) + 200_000 * ENERGIES.index(E)
            eps, n_jobs = eps_rounds(xbar, qp, p, eps0, base, seed, pool)
            pl = np.array([compose_eq6(row) for row in eps])
            zeta[(p_wall, E, t)] = (pl - pl_base).mean(1)  # cycle average per strike (Eq. 7)
            np.savez(RESULTS / "v5_zeta_per_strike.npz",
                     **{f"pwall{k[0]}_E{k[1] / KEV:g}keV_Cu{k[2] * 1e9:g}nm": v for k, v in zeta.items()})
            print(f"p_wall {p_wall} {E / KEV:g} keV Cu {t * 1e9:g} nm: {n_jobs} Stim runs in "
                  f"{time.perf_counter() - t0:.0f} s, zeta_c {zeta[(p_wall, E, t)].mean():.4g}", flush=True)
    rows = []
    for p_wall in P_WALLS:
        for E in (ENERGIES if p_wall == P_WALLS[0] else ENERGIES[:1]):
            z0 = zeta[(p_wall, E, 0.0)]
            role = "verdict" if (p_wall, E) == (P_WALLS[0], MUON) else "reported"
            deltas = {}
            for t in THICK[1:]:
                ratio, lo, hi = paired_ratio_ci(zeta[(p_wall, E, t)], z0)
                deltas[t] = abs(ratio - 1)
                ok = abs(deltas[t] - BAITY[t]) <= TOL
                rows.append([role, E / KEV, p_wall, t * 1e9, zeta[(p_wall, E, t)].mean(), z0.mean(), deltas[t],
                             abs(hi - 1), abs(lo - 1), BAITY[t], TOL, bool(ok)])
            order = deltas[13e-6] >= deltas[500e-9] >= deltas[200e-9]
            rows.append([role, E / KEV, p_wall, "order 13 um >= 500 nm >= 200 nm", "", "", "", "", "", "", "", bool(order)])
    write("v5_baity_zeta.csv", ["role", "energy_keV", "p_wall", "cu_nm", "zeta_c", "zeta_c_no_cu", "delta",
                                "delta_ci_low", "delta_ci_high", "baity_delta", "pass_tol", "pass"], rows)
    print("V5", "PASS" if all(r[-1] for r in rows if r[0] == "verdict") else "FAIL")


if __name__ == "__main__":
    main()
