"""V0: phonon lifetime on Iaia's non-Cu chip (design: Validation, V0).

Phonon energy E leaves the non-Cu chip's injector at t = 0, as a source on the top face. At each
qubit, Delta Gamma1 = c x(t); its decay time is the slope of a straight-line fit to log Delta Gamma1
between the points where it has fallen to 1/e and to 1/e^3 of its peak. The slowest eigenvalue of
S / h^2 is reported beside it. E starts at 1 keV and is divided by 10 until r x_peak < 0.01 s, so
that recombination is negligible. Pass: every qubit's decay time lies in 30 to 120 us (Iaia: a
recovery of about 60 us). Writes validation/results/v0_iaia_lifetime.csv.
Run from the repository root: python validation/v0_iaia_lifetime.py"""
import numpy as np
from scipy.constants import e
from scipy.sparse.linalg import eigsh

from common import source, top_release, write, x_after
from phonontrap.geometry import chip_from_preset
from phonontrap.phonon import chip_operator
from phonontrap.presets import load_preset
from phonontrap.qp import qp_from_preset, t1_coefficient

LOW, HIGH = 30e-6, 120e-6


def decay_time(t, y):
    """1 / (minus the slope) of log y against t between the first points after the peak where y is
    at most peak / e and at most peak / e^3."""
    k = int(np.argmax(y))
    i1 = k + int(np.argmax(y[k:] <= y[k] / np.e))
    i3 = k + int(np.argmax(y[k:] <= y[k] / np.e**3))
    if not y[i3] <= y[k] / np.e**3:
        raise ValueError("the run ended before the signal fell to 1/e^3 of its peak")
    return -1 / np.polyfit(t[i1:i3 + 1], np.log(y[i1:i3 + 1]), 1)[0]


def main():
    p = load_preset("iaia2022")
    chip, qp = chip_from_preset(p), qp_from_preset(p)
    op, Gel, _ = chip_operator(chip)
    init = source(chip, p["injector"], top_release(chip))
    E = 1e3 * e
    while True:
        t, x = x_after(op, init, Gel, np.zeros(len(chip.qubits)), E, qp, 1e-3)
        if qp.r * x.max() < 0.01 * qp.s:
            break
        E /= 10
    tau_eig = chip.h**2 / eigsh(op.S, k=1, sigma=0, v0=np.ones(op.S.shape[0]), return_eigenvectors=False)[0]  # fixed start: same digits every run
    dist = np.hypot(*(chip.qubits - p["injector"]).T)
    rows = []
    for j, name in enumerate(("Q_A", "Q_B", "Q_C")):
        tau = decay_time(t, t1_coefficient(qp) * x[:, j])
        rows.append([name, dist[j] * 1e3, E / e, x[:, j].max(), tau * 1e6, tau_eig * 1e6, LOW * 1e6, HIGH * 1e6,
                     bool(LOW <= tau <= HIGH)])
    write("v0_iaia_lifetime.csv", ["qubit", "distance_mm", "energy_eV", "peak_x", "decay_us", "slowest_mode_us",
                                   "pass_low_us", "pass_high_us", "pass"], rows)


if __name__ == "__main__":
    main()
