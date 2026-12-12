"""Film properties (Yelton et al. 2024, arXiv:2402.15471, Table 1) and phonon absorption per hit."""
import math
from dataclasses import dataclass

from scipy.constants import e

UEV = 1e-6 * e


@dataclass(frozen=True)
class Material:
    p_abs: float | None   # probability that a phonon hitting the film enters it
    nu_s: float | None    # sound speed in the film, m/s
    gap: float | None     # superconducting gap Delta, J; None for a normal metal
    tau0: float | None    # characteristic pair-breaking time, s
    normal: bool = False


MATERIALS = {
    "Al": Material(0.795, 3580.0, 180 * UEV, 0.242e-9),
    "Nb": Material(0.745, 2440.0, 1538 * UEV, 0.00417e-9),
    "Ti": Material(0.792, 3600.0, 59 * UEV, 0.414e-9),
    "Cu": Material(0.736, 2610.0, None, None, normal=True),
    "NbTiN": Material(None, None, 1500 * UEV, None),  # gap from Bargerbos et al. 2023 (>= 1500 ueV)
}

# Yelton App. B.2, Eq. 13: copper downconverts a 2 Delta_Al phonon (Delta_Al = 180 ueV) in 1.2 ns,
# and the rate is proportional to phonon frequency. Cu is the only normal metal here.
CU_RATE_REF = 1 / 1.2e-9
CU_E_REF = 360 * UEV


def rate(material, E, gap=None):
    """Absorption rate (1/s) of a phonon of energy E (J) inside a film of `material`."""
    m = MATERIALS[material]
    if m.normal:
        return CU_RATE_REF * E / CU_E_REF
    g = m.gap if gap is None else gap
    if E < 2 * g:
        return 0.0
    if m.tau0 is None:
        raise ValueError(f"{material} absorbs at this energy but has no tau0")
    return (1 / m.tau0) * (1 + 0.29 * (E / g - 2))  # Yelton App. A.2


def absorption(material, thickness, E, gap=None):
    """Probability that a phonon hitting the film is absorbed there (Yelton Eqs. 6 and 8)."""
    G = rate(material, E, gap)
    if G == 0.0:
        return 0.0
    m = MATERIALS[material]
    return m.p_abs * (1 - math.exp(-4 * thickness * G / m.nu_s))
