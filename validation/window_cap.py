"""The window's cap on the baseline, two ways, at distance 3 on baity2026, where the cap binds
(docs/theory.md Section 8). Each rule gives every basis a per-round eps; the window is
the largest that keeps the Eq. 6 baseline at or below 0.25 (choose_window), and the baseline is then
decoded over that window (Protocol I, 200,000 shots per basis):
- Protocol II: eps from one noisy round between two noiseless ones;
- decoded over 300 rounds: eps from the baseline memory experiment, as the comparison uses
  (evaluate.baseline_window).
There is no pass rule; both rows are reported. Writes validation/results/window_cap.csv.
Run from the repository root: python validation/window_cap.py"""
import numpy as np

from common import write
from phonontrap.evaluate import baseline_window, choose_window, evaluate, sobol_impacts, window_pl
from phonontrap.geometry import chip_from_preset
from phonontrap.presets import load_preset
from phonontrap.qec import protocol2_eps
from phonontrap.qp import qp_from_preset, round_pauli

SHOTS = 200_000

if __name__ == "__main__":
    p = load_preset("baity2026")
    p["d_code"] = 3
    chip, qp = chip_from_preset(p), qp_from_preset(p)
    impacts = sobol_impacts(chip, 64)
    base = np.stack(round_pauli(np.zeros(len(chip.qubits)), qp, p["t_c"]), -1)
    p2 = {b: protocol2_eps(3, b, base, SHOTS, i)[0] for i, b in enumerate("zx")}
    R, truncated, built = baseline_window(chip, qp, impacts, SHOTS, 0)
    rows = []
    for n, (rule, eps, window) in enumerate((("Protocol II", p2, choose_window(chip, qp, impacts, p2)),
                                             ("decoded over 300 rounds", built, (R, truncated))), 1):
        b = evaluate(p, {}, impacts, window=window, base_shots=SHOTS, first_layout=n)[0]  # seeds apart from the eps runs
        rows.append(["reported", rule, eps["z"], eps["x"], window[0], window[1], float(window_pl(eps, window[0])),
                     b["pl"], b["pl_low"], b["pl_high"]])
    write("window_cap.csv", ["role", "rule", "eps_z", "eps_x", "R", "truncated", "pl_eq6", "pl_decoded", "pl_decoded_low",
                             "pl_decoded_high"], rows)
