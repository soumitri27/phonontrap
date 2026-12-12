"""V4: the Al traps' protection on Bargerbos's chip (design: Validation, V4).

The Al traps are the top design film: on the left half (x < 3 mm) outside the keep-out discs
around the qubits, at the coverage that gives the left half the figure's Al fraction
(trap_coverage). Steady doses at the four qubits from the injector, a source on the top face, at
the band energy 2 Delta_nw. The verdict uses the back face glued to copper: pass
if the NbTiN-side over Al-side dose is at least 2 for both the near and the far pair (Bargerbos:
"a factor of 2-5", called a lower bound). Reported beside it: a bare back face, and D_factor 0.93.
Writes validation/results/v4_bargerbos_ratio.csv. Run from the repository root."""
import dataclasses

import numpy as np

from common import source, top_release, write
from phonontrap.geometry import cell_centres, chip_from_preset
from phonontrap.phonon import chip_operator
from phonontrap.presets import load_preset

MIN = 2
PAIRS = (("near", 1, 0), ("far", 3, 2))  # name, NbTiN-side qubit, Al-side qubit (preset order)


def trap_map(p):
    """Al coverage (ny, nx): constant on the left half outside the keep-out, with the left half's
    mean equal to trap_coverage."""
    chip = chip_from_preset(p)
    left = (cell_centres(chip.nx, chip.ny, chip.h)[:, 0] < chip.Lx / 2).reshape(chip.ny, chip.nx)
    allowed = left & ~chip.keepout["top"]
    level = p["trap_coverage"] * left.sum() / allowed.sum()
    if level > 1:
        raise ValueError("the keep-out leaves too little of the left half for the stated Al fraction")
    return np.where(allowed, level, 0.0), level


def main():
    p = load_preset("bargerbos2023")
    phi, level = trap_map(p)
    base = chip_from_preset(p, design=phi)
    print(f"Al coverage outside the keep-out: {level:.3f}")
    rows = []
    for f in (p["D_factor"], 0.93):
        for back, films in (("copper block", base.back), ("bare", [])):
            chip = dataclasses.replace(base, D=f * base.cs * base.d, back=films)
            op, Gel, _ = chip_operator(chip)
            dose = Gel @ op.solve(source(chip, p["injector"], top_release(chip))) * chip.h**2
            role = "verdict" if f == p["D_factor"] and back == "copper block" else "reported"
            for name, nb, al in PAIRS:
                r = dose[nb] / dose[al]
                rows.append([f, role, back, name, np.hypot(*(chip.qubits[al] - p["injector"])) * 1e3, dose[al], dose[nb],
                             r, MIN, bool(r >= MIN)])
    write("v4_bargerbos_ratio.csv", ["D_factor", "role", "back", "pair", "distance_mm", "dose_Al_side",
                                     "dose_NbTiN_side", "ratio", "pass_min", "pass"], rows)
    print("V4", "PASS" if all(r[-1] for r in rows if r[1] == "verdict") else "FAIL")


if __name__ == "__main__":
    main()
