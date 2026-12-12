"""Ballistic Monte Carlo against the diffusion model (design: Validation).

Cases on baity2026, 10 x 1e5 phonons each from one impact point at uniform depth, between two
qubits near the die centre: no copper; uniform 64 % as a coverage map and as explicit 200 um islands
on the 250 um lattice; the f = 0.10 map optimised for logical failure (uniform start) as a coverage
map and as its dithered islands. A sixth case puts 64 % copper on the top face outside the keep-out,
with the impact under copper at the plaquette centre (midpoint of a diagonal qubit pair) nearest
(2.5, 2.5) mm. The diffusion model is the package's
(walk_coefficients) with the preset's effective D (D_factor).
Writes validation/results/mc_check.csv and prints the branch of the design's decision rule.
Run from the repository root: python validation/mc_check.py"""
import csv
import dataclasses
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from phonontrap.geometry import cell_centres, cell_of, chip_from_preset
from phonontrap.islands import dither, rasterise
from phonontrap.mc import run
from phonontrap.optimise import optimise
from phonontrap.phonon import chip_operator, first_flight, time_steps, transient
from phonontrap.presets import load_preset
from phonontrap.qp import qp_from_preset
from phonontrap.surrogate import load_or_fit

ROOT = Path(__file__).resolve().parent.parent
SEEDS, PER_SEED = range(10), 100_000
EDGES = np.r_[0, np.geomspace(1e-9, 1e-2, 141), np.inf]
FAR, MAX_SE = 1e-3, 0.05  # far field starts at 1 mm; the rule uses qubits whose MC dose is known to 5 %


def mc(chip, src, islands=None):
    runs = [run(chip, src, None, PER_SEED, seed, islands=islands, t_edges=EDGES) for seed in SEEDS]
    doses = np.array([r.dose for r in runs])
    return doses.mean(0), doses.std(0, ddof=1) / np.sqrt(len(runs)), sum(r.arrivals for r in runs) / len(runs), runs[0].absorbed


def release(chip, c, s):
    """Initial density (ncell,) of one phonon released in cell c, with the release strength s (ncell,)."""
    e = np.zeros(chip.ncell)
    e[c] = s[c] / chip.h**2
    return e


def diffusion(chip, c, D=None):
    """Steady dose (n_q,) of the diffusion model plus the first-flight term, for a release in cell c
    (D defaults to chip.D)."""
    chip = chip if D is None else dataclasses.replace(chip, D=D)
    op, Gel, s = chip_operator(chip)
    b = first_flight(chip, cell_centres(chip.nx, chip.ny, chip.h)[c])[:, 0]
    return Gel @ op.solve(release(chip, c, s)) * chip.h**2 + b


def diffusion_median(chip, c, b):
    """Median arrival time (s) per qubit: first flight at t = 0, then the backward-Euler transient."""
    op, Gel, s = chip_operator(chip)
    dt = np.array(time_steps(5e-3))
    times, rate = transient(op, release(chip, c, s), Gel, dt)
    cum = b[:, None] + np.cumsum(rate[:, :, 0] * dt[: len(times), None], axis=0).T
    return np.array([np.interp(row[-1] / 2, np.r_[b[j], row], np.r_[0, times]) for j, row in enumerate(cum)])


def misfit(f, fits):
    """Weighted squared log misfit of the far-field doses for D = f cs d, summed over (chip, cell, dose, w, far)."""
    return sum(np.sum(w[far] * (np.log(diffusion(ch, c, f * ch.cs * ch.d)[far]) - np.log(dose[far])) ** 2)
               for ch, c, dose, w, far in fits)


def mc_median(arrivals):
    """Median arrival time (s) per qubit from the binned MC dose, log-interpolated inside the bin."""
    out = []
    for row in arrivals:
        cum = np.cumsum(row)
        k = int(np.searchsorted(cum, cum[-1] / 2))
        lo, hi = max(EDGES[k], 1e-10), min(EDGES[k + 1], 1e-2)
        frac = (cum[-1] / 2 - (cum[k - 1] if k else 0)) / row[k]
        out.append(np.exp(np.log(lo) + frac * (np.log(hi) - np.log(lo))))
    return np.array(out)


def main():
    t0 = time.perf_counter()
    p = load_preset("baity2026")
    base, qp = chip_from_preset(p), qp_from_preset(p)
    q = base.qubits
    centre = np.argmin(np.hypot(*(q - [base.Lx / 2, base.Ly / 2]).T))
    nb = np.argsort(np.hypot(*(q - q[centre]).T))[1]
    c = int(cell_of(base, ((q[centre] + q[nb]) / 2)[None])[0])  # between two neighbouring qubits
    top = p["phi_max"] * ~base.keepout["top"]
    dq = np.hypot(*(q[:, None] - q[None]).transpose(2, 0, 1))
    i, j = np.nonzero(np.isclose(dq, np.sqrt(2) * dq[dq > 0].min()))
    mids = (q[i] + q[j]) / 2
    c_top = int(cell_of(base, mids[np.argmin(np.hypot(*(mids - 2.5e-3).T))][None])[0])
    assert top.flat[c_top] > 0, "a plaquette centre lies outside the keep-out"
    params = load_or_fit(base, qp, 5, ROOT / "examples" / "surrogate_d5.json")
    opt = optimise(base, qp, 0.10, kind="logical", starts=("uniform",), params=params)[0]
    print(f"optimised f = 0.10 map: {len(opt.history) - 1} iterations, J {opt.history[0]:.4f} -> {opt.history[-1]:.4f}", flush=True)
    full = np.full((base.ny, base.nx), p["phi_max"])
    isl64 = dither(full, base, p["island_pitch"], p["island_side"], p["phi_max"])
    isl10 = dither(opt.phi, base, p["island_pitch"], p["island_side"], p["phi_max"])
    cases = [("no copper", np.zeros_like(full), None, None, "back", c), ("uniform 64 %", full, None, None, "back", c),
             ("uniform 64 %, islands", rasterise(isl64, base), isl64, "uniform 64 %", "back", c),
             ("optimised f = 0.10", opt.phi, None, None, "back", c),
             ("optimised f = 0.10, islands", rasterise(isl10, base), isl10, "optimised f = 0.10", "back", c),
             ("top 64 % outside keep-out", top, None, None, "top", c_top)]
    rows, results, branch_far, branch_near, fits = [], {}, [], [], []
    for name, phi, islands, homog, face, cc in cases:
        chip = chip_from_preset(p, design=np.clip(phi, 0, 1), face=face)
        src = cell_centres(base.nx, base.ny, base.h)[cc]
        dist = np.hypot(*(q - src).T)
        dose, se, arr, absorbed = mc(chip, src, islands)
        results[name] = dose
        diff = diffusion(chip, cc)
        b = first_flight(chip, src)[:, 0]
        far = (dist > FAR) & (se <= MAX_SE * dose)
        w = (dose / np.maximum(se, 1e-300)) ** 2
        fits.append((chip, cc, dose, w, far))
        fit = minimize_scalar(misfit, bounds=(0.3, 3.0), method="bounded", args=(fits[-1:],), options={"xatol": 1e-3})
        ratio = diff / dose
        med_mc, med_diff = mc_median(arr), diffusion_median(chip, cc, b)
        isl_ratio = dose / results[homog] if homog else np.full(len(q), np.nan)
        dev_far = np.abs(ratio[far] - 1).max() if far.any() else np.nan
        near = dist <= FAR
        # the 5 % filter drops far qubits with few hits; this worst case includes them, so it is not hidden
        beyond = np.flatnonzero(dist > FAR)
        worst = beyond[np.abs(ratio[beyond] - 1).argmax()]
        if dev_far > 0.2:
            branch_far.append(name)
        if np.any((ratio[near] > 2) | (ratio[near] < 0.5)):
            branch_near.append(name)
        print(f"{name:28s} absorbed {absorbed}; far-field |diffusion / MC - 1| max {dev_far:.3f} over {far.sum()} qubits "
              f"(all {beyond.size}: {abs(ratio[worst] - 1):.3f}, that dose known to {se[worst] / dose[worst]:.1%}); "
              f"near-field ratio {ratio[near].min():.2f} to {ratio[near].max():.2f}; D_eff / (cs d) {fit.x:.3f}"
              + (f"; islands / map {np.nanmin(isl_ratio):.3f} to {np.nanmax(isl_ratio):.3f}" if homog else "")
              + f" ({time.perf_counter() - t0:.0f} s)", flush=True)
        for j in np.argsort(dist):
            rows.append([name, j, f"{dist[j] * 1e3:.4f}", f"{dose[j]:.6e}", f"{se[j]:.3e}", f"{diff[j]:.6e}", f"{ratio[j]:.4f}",
                         f"{med_mc[j] * 1e6:.4f}", f"{med_diff[j] * 1e6:.4f}", f"{fit.x:.4f}", f"{isl_ratio[j]:.4f}"])
    out = ROOT / "validation" / "results" / "mc_check.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["case", "qubit", "distance_mm", "dose_mc", "dose_mc_se", "dose_diffusion", "diffusion_over_mc",
                     "median_arrival_mc_us", "median_arrival_diffusion_us", "D_eff_over_cs_d", "islands_over_map"])
        wr.writerows(rows)
    print(f"wrote {out}")
    joint = minimize_scalar(misfit, bounds=(0.3, 3.0), method="bounded", args=(fits,), options={"xatol": 1e-3}).x
    print(f"effective D fitted over all cases: {joint:.3f} cs d; the model uses D_factor {p['D_factor']}")
    print(f"decision rule, far field (beyond 1 mm, more than 20 %): the model uses the Monte Carlo's effective D; "
          + (f"still above 20 % in {', '.join(branch_far)}, a gap the README reports" if branch_far else "within 20 % in every case"))
    print("decision rule, near field (within 1 mm, more than a factor 2): "
          + (f"use a near-field kernel tabulated from the Monte Carlo ({', '.join(branch_near)})" if branch_near else "keep the first-flight term"))
    print(f"total {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
