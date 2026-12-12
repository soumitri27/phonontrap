import csv
import json
import time
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import qmc

from phonontrap.evaluate import (baseline_window, burst_integrals, burst_rates, choose_window, compare, evaluate,
                                 impact_maps, sobol_impacts, surrogate_at, window_pl)
from phonontrap.geometry import cell_centres, cell_of, chip_from_preset
from phonontrap.optimise import Objective
from phonontrap.phonon import chip_operator, first_flight, time_steps, transient
from phonontrap.presets import load_preset
from phonontrap.qec import qubit_types
from phonontrap.qp import injected_density, qp_from_preset, round_integrals, round_pauli
from phonontrap.surrogate import load_or_fit

FIT_D5 = Path(__file__).resolve().parents[1] / "examples" / "surrogate_d5.json"


def small(**kw):
    p = load_preset("baity2026")
    p.update(d_code=3, **kw)
    return p


def test_sobol_impacts():
    chip = chip_from_preset(load_preset("baity2026"))
    xy = sobol_impacts(chip, 8)
    assert np.array_equal(xy, qmc.Sobol(2, scramble=True, rng=0).random(8) * [chip.Lx, chip.Ly])
    assert np.all((xy > 0) & (xy < [chip.Lx, chip.Ly]))


def test_burst_integrals_match_forward():
    # one adjoint transient for all qubits gives what a forward transient from the impact gives (reciprocity)
    p = small()
    chip, qp = chip_from_preset(p), qp_from_preset(p)
    phi = np.full((chip.ny, chip.nx), 0.3)
    xy = np.array([[3.3e-3, 6.1e-3]])
    I = burst_integrals(chip, qp, phi, xy, R=40)
    c = chip_from_preset(p, design=phi)
    op, Gel, s = chip_operator(c)
    cell = cell_of(c, xy)[0]
    init = np.zeros(c.ncell)
    init[cell] = s[cell] / c.h**2
    dt = time_steps(39 * p["t_c"])
    t, P = transient(op, init, Gel, dt)
    Q = qp.f_ph * p["impact_energy"]
    ref = round_integrals(injected_density(Q * P[:, :, 0], qp), dt[: len(t)],
                          injected_density(Q * first_flight(c, xy)[:, 0], qp), p["t_c"], 39, qp)
    assert I.shape == (1, len(c.qubits), 40)
    assert np.all(I[0, :, 0] == 0)  # the impact lands after round 1
    assert I[0, :, 1:] == pytest.approx(ref, rel=1e-6)


def test_burst_rates_shapes():
    p = small()
    chip, qp = chip_from_preset(p), qp_from_preset(p)
    xy, n = sobol_impacts(chip, 2), len(qubit_types(3))
    zero = np.zeros((chip.ny, chip.nx))
    r = burst_rates(chip, qp, zero, xy, R=20)
    base = np.stack(round_pauli(np.zeros(n), qp, p["t_c"]), -1)
    assert r["round"].shape == (2, 20, n, 3)
    assert np.array_equal(r["round"][:, 0], np.broadcast_to(base, (2, n, 3)))
    assert np.all(r["round"][:, 1].sum(-1) > base.sum(-1))  # round 2 carries the burst at every qubit
    g = burst_rates(chip, qp, zero, xy, R=20, mode="gate")
    assert set(g) == {"H", "CX", "M"} and all(v.shape == (2, 20, n, 3) for v in g.values())
    with pytest.raises(ValueError):
        burst_rates(chip, qp, zero, xy, R=20, mode="idle")


def decoded_baseline(p, impacts, R, truncated):
    return evaluate(p, {}, impacts, workers=2, window=(R, truncated), base_shots=20000)[0]["pl"]


def test_window_cap():
    # Review Focus 5: at distance 3 the baseline passes P_L = 0.25 before 300 rounds, so the window is cut
    # short, and the cap holds for the baseline the comparison decodes over the window. Protocol II's
    # rate is several times too low: over the window it allows here the baseline fails 46 % of the time
    # (validation/window_cap.py).
    p = small()
    chip, qp = chip_from_preset(p), qp_from_preset(p)
    impacts = sobol_impacts(chip, 2)
    R, truncated, eps = baseline_window(chip, qp, impacts, 20000)
    assert truncated and 2 <= R < 300
    assert window_pl(eps, R) <= 0.25 < window_pl(eps, R + 1)
    assert abs(decoded_baseline(p, impacts, R, truncated) - 0.25) < 0.015


def test_window_cap_fast_baseline():
    # a baseline T1 of 20 us fails half the time within 300 rounds, so the rate comes from a shorter run
    p = small(T1b=20e-6, T2b=40e-6)
    chip, qp = chip_from_preset(p), qp_from_preset(p)
    impacts = sobol_impacts(chip, 2)
    R, truncated, eps = baseline_window(chip, qp, impacts, 20000)
    assert truncated and 2 <= R < 30
    assert decoded_baseline(p, impacts, R, truncated) <= 0.25 + 0.015


def test_window_minimum():
    # a strong sink ends the no-copper burst early, so the window is the 300-round minimum
    p = small(back_films=[{"material": "Cu", "thickness": 10e-6, "coverage": 1.0}])
    chip, qp = chip_from_preset(p), qp_from_preset(p)
    R, truncated = choose_window(chip, qp, sobol_impacts(chip, 2), {"z": 1e-5, "x": 1e-5})
    assert (R, truncated) == (300, False)


def test_evaluate_small():
    p = small()
    chip = chip_from_preset(p)
    layouts = {"none": np.zeros((chip.ny, chip.nx)), "uniform": np.full((chip.ny, chip.nx), 0.2)}
    t0 = time.perf_counter()
    rows = evaluate(p, layouts, sobol_impacts(chip, 2), shots=2000, workers=2, window=(60, False), base_shots=20000,
                    pairs=[("uniform", "none")])
    assert time.perf_counter() - t0 < 60
    per = [r for r in rows if r["kind"] == "impact"]
    assert len(per) == 4 and all(np.isfinite(r["p_imp"]) for r in per)
    assert all(r["p_imp_low"] <= r["p_imp"] <= r["p_imp_high"] for r in per)
    assert {r["layout"] for r in rows if r["kind"] == "mean"} == set(layouts)
    ratio = [r for r in rows if r["kind"] == "ratio"]
    assert len(ratio) == 1 and ratio[0]["p_imp_low"] <= ratio[0]["p_imp"] <= ratio[0]["p_imp_high"]
    assert all(r["R"] == 60 and r["truncated"] is False for r in rows)


def test_surrogate_at_matches_objective():
    # at the Objective's own impact cells, the per-impact surrogate averages to the optimiser's J
    p = load_preset("baity2026")
    chip, qp = chip_from_preset(p), qp_from_preset(p)
    params = load_or_fit(chip, qp, 5, FIT_D5)
    phi = np.full((chip.ny, chip.nx), 0.2)
    obj = Objective(chip, qp, "logical", params=params, rounds=400)
    xy = cell_centres(chip.nx, chip.ny, chip.h)[obj.cells]
    assert surrogate_at(chip, qp, phi, xy, params, 400).mean() == pytest.approx(obj(phi)[0], rel=1e-9)


def test_impact_maps():
    p = small()
    chip, qp = chip_from_preset(p), qp_from_preset(p)
    xy = [chip.Lx / 2 + chip.h / 2, chip.Ly / 2 + chip.h / 2]  # centre of cell (ny // 2, nx // 2)
    bare = impact_maps(chip, qp, np.zeros((chip.ny, chip.nx)), xy, 300e-6)
    cu = impact_maps(chip, qp, np.full((chip.ny, chip.nx), 0.64), xy, 300e-6)
    for m in (bare, cu):
        assert all(m[k].shape == (chip.ny, chip.nx) for k in ("dose", "peak_x", "poisoned"))
        assert np.unravel_index(np.argmax(m["dose"]), m["dose"].shape) == (chip.ny // 2, chip.nx // 2)
        assert np.all(m["poisoned"] >= 0) and np.all(m["poisoned"] <= 300e-6 + 1e-12)
    assert 0 < (cu["poisoned"] > 0).sum() < (bare["poisoned"] > 0).sum()
    assert cu["dose"].sum() < bare["dose"].sum() and cu["peak_x"].max() < bare["peak_x"].max()


def test_compare_small(tmp_path):
    # wiring only: tiny settings, a stand-in surrogate fit for d = 3, one Q3 variant and one extra energy;
    # T1b = 20 us keeps the window short and truncated, so the CSV must say so (Review Focus 5)
    (tmp_path / "surrogate_d3.json").write_text(json.dumps({"d": 3, "z": [30.0, 1.0], "x": [30.0, 1.0]}))
    p = small(T1b=20e-6, T2b=40e-6)
    s = compare(p, budgets=(0.2,), out=tmp_path, shots=200, n_impacts=2, workers=2, base_shots=20000,
                starts=("uniform", 1), max_iter=2, pareto=(0.2,), energies=(30,),
                variants={"Cu 0.5 um": {"design_thickness": 0.5e-6}}, q_budget=0.2, q3_budgets=(0.2,), figures=False)
    assert 2 <= s["window"]["R"] < 300 and s["window"]["truncated"] and set(s["best"]["0.2"]) == {"surrogate", "stim"}
    with open(tmp_path / "compare_rows.csv", encoding="utf-8") as fh:
        assert {row["truncated"] for row in csv.DictReader(fh)} == {"True"}
    assert -1 <= s["acceptance"]["spearman"] <= 1
    assert len(s["q4"]) == 1 and len(s["energies"]) == 2 and len(s["q3"]) == 2  # 30 and 100 keV; as preset and Cu 0.5 um
    assert 0 <= s["q2"][0]["moved"] <= 1
    for name in ("compare_rows.csv", "pareto.csv", "summary.json", "coverage_logical_0.2.csv", "islands_logical_0.2.csv"):
        assert (tmp_path / name).exists()
