"""Quasiparticles in each qubit's electrode (Yelton Eq. 1) and the Pauli errors they cause.

x is the excess quasiparticle density per Cooper pair: dx/dt = g(t) - s x - r x^2, from zero on a
quiet chip. Error rates follow Baity Eqs. 1 to 5; the frequency shift follows Kurilovich Eq. 1.
"""
import warnings
from dataclasses import dataclass

import numpy as np
from scipy.constants import h as planck, hbar
from scipy.special import lambertw


@dataclass(frozen=True)
class QPParams:
    eta: float          # fraction of absorbed phonon energy that breaks pairs
    f_ph: float         # fraction of the impact energy that becomes phonons
    gap: float          # qubit gap Delta, J
    n_cp: float         # Cooper-pair density, 1/m^3
    volume: float       # electrode volume, m^3
    s: float            # trapping rate, 1/s
    r: float            # recombination rate, 1/s
    f_q: float          # qubit frequency, Hz
    T1b: float          # baseline T1, s
    T2b: float          # baseline T2, s
    a_shift: float      # frequency shift per unit x (Kurilovich a)
    t1_coupling: bool
    ec: float | None    # charging energy E_C, J (Baity Eq. 2); None leaves that term out


def qp_from_preset(p):
    w, l = p["electrode_size"]
    qp = QPParams(p["eta"], p["f_ph"], p["electrode_gap"], p["n_cp"], w * l * p["electrode_thickness"],
                  p["s"], p["r"], p["f_q"], p["T1b"], p["T2b"], p["a_shift"], bool(p["t1_coupling"]),
                  planck * p["E_C_over_h"] if "E_C_over_h" in p else None)
    if not qp.r > 0:
        raise ValueError("the recombination rate r must be > 0")
    if qp.s < 0:
        raise ValueError("the trapping rate s must be >= 0")
    if qp.T2b > 2 * qp.T1b * (1 + 1e-12):
        raise ValueError("T2b cannot exceed 2 T1b")
    return qp


def injected_density(E, qp):
    """x added by phonon energy E (J) absorbed in the electrode; a power gives x per second."""
    return qp.eta * np.asarray(E, float) / (qp.gap * qp.n_cp * qp.volume)


def riccati_step(x0, g, dt, s, r):
    """Exact solution of dx/dt = g - s x - r x^2 over dt with constant g: (x(dt), integral of x).
    Shifting by the fixed point xp leaves the g = 0 equation with rate k = sqrt(s^2 + 4 r g)."""
    x0, g, dt = (np.asarray(v, float) for v in (x0, g, dt))
    k = np.sqrt(s * s + 4 * r * g)
    xp = np.where(k + s > 0, 2 * g / np.where(k + s > 0, k + s, 1.0), 0.0)  # (k - s) / 2r without cancellation
    y0 = x0 - xp
    phi = np.where(k > 0, -np.expm1(-k * dt) / np.where(k > 0, k, 1.0), dt)  # (1 - e^-k dt) / k
    return xp + y0 * np.exp(-k * dt) / (1 + r * y0 * phi), xp * dt + np.log1p(r * y0 * phi) / r


def x_closed(X, t, qp):
    """x(t) after an instant injection X with no further source; X / (1 + r X t) when s = 0."""
    return riccati_step(X, 0.0, t, qp.s, qp.r)[0]


def x_integral(X, t, qp):
    """Integral of x from 0 to t after an instant injection X; ln(1 + r X t) / r when s = 0."""
    return riccati_step(X, 0.0, t, qp.s, qp.r)[1]


def round_integrals(g, dt, x0, t_c, n_rounds, qp):
    """I (..., n_rounds): the integral of x over each round, for a source g (K, ...) held constant
    on each phonon step dt (K,), after an instant injection x0 (...); g is 0 after the last step."""
    g, dt = np.asarray(g, float), np.asarray(dt, float)
    t_ph = np.cumsum(dt)
    T = n_rounds * t_c
    edges = np.union1d(t_ph[t_ph < T], t_c * np.arange(1, n_rounds + 1))
    x = np.broadcast_to(np.asarray(x0, float), g.shape[1:]).copy()
    I = np.zeros(g.shape[1:] + (n_rounds,))
    t0 = 0.0
    for t1 in edges:
        mid = 0.5 * (t0 + t1)
        k = np.searchsorted(t_ph, mid)
        x, step = riccati_step(x, g[k] if k < len(g) else 0.0, t1 - t0, qp.s, qp.r)
        I[..., min(int(mid // t_c), n_rounds - 1)] += step
        t0 = t1
    return I


def t1_coefficient(qp):
    """c in 1/T1 = 1/T1b + c x (Baity Eq. 1): sqrt(2 omega01 Delta / hbar) / pi; 0 without coupling."""
    if not qp.t1_coupling:
        return 0.0
    return np.sqrt(2 * (2 * np.pi * qp.f_q) * qp.gap / hbar) / np.pi


def baity_dephasing(x, ec):
    """Quasiparticle dephasing rate (Baity Eq. 2), 1/s: E_C x^2 / (2 pi^2 hbar) exp(W0(4 pi / x^2) / 2)."""
    x = np.asarray(x, float)
    if ec is None:
        return np.zeros_like(x)
    on = x > 1e-100  # below this the rate is far under 1e-80 /s, and 4 pi / x^2 would overflow
    xs = np.where(on, x, 1.0)
    rate = ec * xs**2 / (2 * np.pi**2 * hbar) * np.exp(lambertw(4 * np.pi / xs**2).real / 2)
    return np.where(on, rate, 0.0)


def _inv_tphi(qp):
    return max(0.0, 1 / qp.T2b - 1 / (2 * qp.T1b))


def _twirled(lam1, lam2):
    """Pauli-twirled amplitude damping (Baity Eqs. 3 to 5) for exponents lam1 = t/T1, lam2 = t/T2."""
    px = -np.expm1(-lam1) / 4
    return px, px, np.maximum(-np.expm1(-lam2) / 2 - px, 0.0)


def with_phase_flip(px, py, pz, p):
    """Compose a Pauli channel with an independent Z flip of probability p."""
    pi = 1 - px - py - pz
    return px * (1 - p) + py * p, py * (1 - p) + px * p, pz * (1 - p) + pi * p


def warn_phase_wrap(I, qp):
    """sin^2(phase / 2) is periodic: past phase pi more quasiparticles give fewer phase errors. T1
    errors hide that; without T1 coupling (phase_limited) it can decide a ranking, so say so."""
    if not qp.t1_coupling and np.any(2 * qp.a_shift * qp.f_q * np.asarray(I) > 1):
        warnings.warn("frequency-shift phase above pi in one round: beyond it more quasiparticles give fewer "
                      "phase errors (docs/theory.md, Section 6)", stacklevel=3)


def round_pauli(I, qp, t_c):
    """Pauli rates for one round of length t_c with quasiparticle integral I (s): amplitude damping
    plus the frequency-shift phase 2 pi a f_q I, applied as a Z flip with probability sin^2(phase / 2)."""
    I = np.asarray(I, float)
    warn_phase_wrap(I, qp)
    lam1 = t_c / qp.T1b + t1_coefficient(qp) * I
    px, py, pz = _twirled(lam1, lam1 / 2 + t_c * _inv_tphi(qp))
    return with_phase_flip(px, py, pz, np.sin(np.pi * qp.a_shift * qp.f_q * I) ** 2)


def op_pauli(xbar, qp, t_g):
    """Baity's per-operation channel for an operation of length t_g at density xbar (used by V5)."""
    xbar = np.asarray(xbar, float)
    lam1 = t_g * (1 / qp.T1b + t1_coefficient(qp) * xbar)
    return _twirled(lam1, lam1 / 2 + t_g * (_inv_tphi(qp) + baity_dephasing(xbar, qp.ec)))
