"""V1: copper's reduction of the pair-breaking phonon dose on Iaia's chip (design: Validation, V1).

Steady doses at Q_A, Q_B and Q_C from each of Iaia's two injectors (sources on the top face), with
the back face bare and with 10 um Cu at 64 % (homogenised islands). The verdict uses the ratio
bare / Cu on the same chip for both injectors and all three qubits (3.94 to 5.93 mm away; Iaia:
"4-6 mm"): pass if every one is at least 20 (Iaia: "more than a factor of 20"). Reported beside it:
the ratio as Iaia measured it (the non-Cu chip with its injector over the Cu chip with its own),
and everything again at D_factor 0.93, the largest effective D the Monte Carlo found.
Writes validation/results/v1_iaia_ratio.csv. Run from the repository root."""
import dataclasses

import numpy as np

from common import source, top_release, write
from phonontrap.geometry import chip_from_preset
from phonontrap.phonon import chip_operator
from phonontrap.presets import load_preset

MIN = 20
QUBITS = ("Q_A", "Q_B", "Q_C")


def doses(chip, xy):
    """Steady dose (n_q,) per unit phonon energy from a top-face source at xy."""
    op, Gel, _ = chip_operator(chip)
    return Gel @ op.solve(source(chip, xy, top_release(chip))) * chip.h**2


def main():
    p = load_preset("iaia2022")
    base = chip_from_preset(p)
    cu = chip_from_preset(p, design=np.full((base.ny, base.nx), p["phi_max"]))
    rows = []
    for f in (p["D_factor"], 0.93):
        chips = {k: dataclasses.replace(c, D=f * c.cs * c.d) for k, c in (("bare", base), ("cu", cu))}
        dose = {(inj, k): doses(c, p[inj]) for inj in ("injector", "injector_cu") for k, c in chips.items()}
        role = "verdict" if f == p["D_factor"] else "reported"
        for j, q in enumerate(QUBITS):
            for inj in ("injector", "injector_cu"):
                r = dose[(inj, "bare")][j] / dose[(inj, "cu")][j]
                dist = np.hypot(*(base.qubits[j] - p[inj])) * 1e3
                rows.append([f, role, "same chip", inj, q, dist, r, MIN, bool(r >= MIN)])
            r = dose[("injector", "bare")][j] / dose[("injector_cu", "cu")][j]
            rows.append([f, "reported", "as measured", "injector over injector_cu", q, "", r, MIN, bool(r >= MIN)])
    write("v1_iaia_ratio.csv", ["D_factor", "role", "comparison", "injector", "qubit", "distance_mm", "ratio",
                                "pass_min", "pass"], rows)
    print("V1", "PASS" if all(r[-1] for r in rows if r[1] == "verdict") else "FAIL")


if __name__ == "__main__":
    main()
