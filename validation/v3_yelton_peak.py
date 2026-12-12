"""V3: the peak quasiparticle density above a gamma impact on Yelton's chip (design: Validation,
V3).

A 100 keV impact at the die centre with the back face bare; a virtual electrode of the preset's
geometry directly above it. Both sit at the centre of the cell that holds the die centre, which is
a cell corner: the model's near field (first flight averaged over the impact's cell, electrodes
interpolated between cell centres) depends on where in its cell a point lies. The verdict uses a point source at mid-depth: pass if the peak of x(t)
lies in 2e-4 to 1.8e-3, a factor 3 either side of Yelton's 6e-4 (Yelton gives no depth). The peak
with the source at a quarter and at three quarters of the depth is reported beside it, with the
first-flight part on its own. Writes validation/results/v3_yelton_peak.csv.
Run from the repository root: python validation/v3_yelton_peak.py"""
import numpy as np

from common import impact_x, write
from phonontrap.geometry import cell_centres, cell_of, chip_from_preset
from phonontrap.presets import load_preset
from phonontrap.qp import qp_from_preset

LOW, HIGH = 2e-4, 1.8e-3


def main():
    p = load_preset("yelton2024")
    qp, chip = qp_from_preset(p), chip_from_preset(p)
    impact = cell_centres(chip.nx, chip.ny, chip.h)[cell_of(chip, [[chip.Lx / 2, chip.Ly / 2]])[0]]
    rows = []
    for frac in (0.5, 0.25, 0.75):
        t, x = impact_x(chip, qp, impact, frac * chip.d, [impact], qp.f_ph * p["impact_energy"], 2e-3)
        peak = x[:, 0].max()
        rows.append(["verdict" if frac == 0.5 else "reported", frac, peak, x[0, 0], t[np.argmax(x[:, 0])] * 1e6,
                     LOW, HIGH, bool(LOW <= peak <= HIGH)])
    write("v3_yelton_peak.csv", ["role", "depth_over_d", "peak_x", "first_flight_x", "peak_at_us", "pass_low",
                                 "pass_high", "pass"], rows)


if __name__ == "__main__":
    main()
