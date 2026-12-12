"""V2: the poisoned footprint after a gamma impact on Yelton's chip (design: Validation, V2).

One forward transient from a 100 keV impact at the die centre (the centre of the cell that holds
it, since the die centre is a cell corner), at mid-depth (the first flight from
that point plus the walk), with the back face bare or with 10 um Cu at 64 %. Virtual electrodes of
the preset's geometry sit at every cell centre of the row through the impact and give x(x, t); a
cell is poisoned while T1^qp = 1 / (c x) is below 10 us (Yelton: omega01 / 2 pi = 5 GHz). The
footprint is the longest run of poisoned cells times h; it is gone at the first time after which it
stays 0. Pass: with Cu, the largest footprint is 1.5 to 6 mm and is gone between 50 and 200 us;
with no metal, it covers at least 90 % of the line and is gone between 75 and 300 us (Yelton: at
most 3 mm, gone within 100 us; no metal fills the chip and recovers after about 150 us). Also
reported at D_factor 0.93. Writes validation/results/v2_yelton_footprint.csv.
Run from the repository root: python validation/v2_yelton_footprint.py"""
import dataclasses

import numpy as np

from common import impact_x, write
from phonontrap.geometry import cell_centres, cell_of, chip_from_preset
from phonontrap.presets import load_preset
from phonontrap.qp import qp_from_preset, t1_coefficient

T1_MAX = 10e-6
PASS = {"Cu": ((1.5e-3, 6e-3), (50e-6, 200e-6)), "none": ((None, None), (75e-6, 300e-6))}


def longest_run(mask):
    """Length of the longest run of True along the last axis."""
    best = run = np.zeros(mask.shape[:-1], int)
    for k in range(mask.shape[-1]):
        run = np.where(mask[..., k], run + 1, 0)
        best = np.maximum(best, run)
    return best


def main():
    p = load_preset("yelton2024")
    qp = qp_from_preset(p)
    base = chip_from_preset(p)
    c0 = cell_of(base, [[base.Lx / 2, base.Ly / 2]])[0]
    impact = cell_centres(base.nx, base.ny, base.h)[c0]
    row = cell_centres(base.nx, base.ny, base.h)[(c0 // base.nx) * base.nx + np.arange(base.nx)]
    x_th = 1 / (t1_coefficient(qp) * T1_MAX)
    rows = []
    for f in (p["D_factor"], 0.93):
        for case, design in (("Cu", np.full((base.ny, base.nx), p["phi_max"])), ("none", None)):
            chip = dataclasses.replace(chip_from_preset(p, design=design), D=f * base.cs * base.d)
            t, x = impact_x(chip, qp, impact, chip.d / 2, row, qp.f_ph * p["impact_energy"], 2e-3)
            fp = longest_run(x > x_th) * chip.h
            on = np.nonzero(fp > 0)[0]
            gone = t[on[-1] + 1] if len(on) and on[-1] + 1 < len(t) else np.nan
            (lo, hi), (g_lo, g_hi) = PASS[case]
            if case == "none":
                lo, hi = 0.9 * chip.Lx, np.inf
            ok = bool(lo <= fp.max() <= hi and g_lo <= gone <= g_hi)
            rows.append([f, "verdict" if f == p["D_factor"] else "reported", case, fp.max() * 1e3, gone * 1e6,
                         t[np.argmax(fp)] * 1e6, x.max(), lo * 1e3, hi * 1e3, g_lo * 1e6, g_hi * 1e6, ok])
    write("v2_yelton_footprint.csv", ["D_factor", "role", "back", "largest_footprint_mm", "gone_us", "largest_at_us",
                                      "peak_x", "pass_fp_low_mm", "pass_fp_high_mm", "pass_gone_low_us",
                                      "pass_gone_high_us", "pass"], rows)


if __name__ == "__main__":
    main()
