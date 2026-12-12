"""Steady phonon transport in the die, as 2-D finite-volume diffusion.

N is the number of band-energy phonons per unit die area. A cell exchanges phonons with its
neighbours (lateral diffusivity D (1 - Q): D the Monte Carlo's effective value, Q the films' absorption
per round trip between the faces), loses them to the films and to the qubit electrodes (rate gamma per
unit area), and loses them through the side walls.
"""
import functools
import math
import warnings
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.signal import fftconvolve
from scipy.sparse.linalg import splu

from .geometry import cell_centres, cell_of
from .materials import MATERIALS, UEV, absorption


def kappa(chip):
    """Rate at which one phonon in the die hits a given face: cs / (4 d)."""
    return chip.cs / (4 * chip.d)


@dataclass(frozen=True)
class Operator:
    S: sp.csc_matrix
    lu: object
    h: float

    def solve(self, b):
        """S^-1 b for b of shape (ncell,) or (ncell, m)."""
        return self.lu.solve(np.asarray(b, float))


def operator(nx, ny, h, D, gamma, edge):
    """S = K + h^2 diag(gamma) + R on an (ny, nx) grid with flat index iy * nx + ix. D is a scalar or a
    per-cell map; the face between two cells conducts the mean of their D."""
    gamma = np.asarray(gamma, float).ravel()
    if not np.any(gamma > 0) and edge == 0:
        raise ValueError("no phonon sink: nothing on the chip absorbs phonons, so there is no steady state")
    D = np.broadcast_to(np.asarray(D, float), (ny, nx)).ravel()
    idx = np.arange(nx * ny).reshape(ny, nx)
    a, b = np.r_[idx[:, :-1].ravel(), idx[:-1, :].ravel()], np.r_[idx[:, 1:].ravel(), idx[1:, :].ravel()]
    c = (D[a] + D[b]) / 2
    K = sp.coo_matrix((np.r_[c, c, -c, -c], (np.r_[a, b, a, b], np.r_[a, b, b, a])), shape=(nx * ny,) * 2)
    fx = (np.arange(nx) == 0).astype(float) + (np.arange(nx) == nx - 1)
    fy = (np.arange(ny) == 0).astype(float) + (np.arange(ny) == ny - 1)
    faces = (fy[:, None] + fx[None, :]).ravel()  # boundary faces of each cell
    S = (K + sp.diags(h**2 * gamma + h * edge * faces)).tocsc()
    return Operator(S, splu(S), h)


def edge_coefficient(chip):
    """Wall loss per unit edge length: the half cell and the wall (cs p_wall / 4) in series."""
    if chip.p_wall == 0:
        return 0.0
    return 1 / (chip.h / (2 * chip.D) + 4 / (chip.cs * chip.p_wall))


def _bilinear(coord, h, n):
    """Lower index, upper index and weight of the upper one, interpolating between cell centres."""
    u = np.clip(coord / h - 0.5, 0, n - 1)
    i0 = np.minimum(np.floor(u).astype(int), max(n - 2, 0))
    return i0, np.minimum(i0 + 1, n - 1), u - i0


def electrode_matrix(chip):
    """Gel (n_q, ncell): row j spreads kappa P_el A_el over the four cells around qubit j with
    bilinear weights, so Gel @ N is each electrode's absorption rate with N interpolated to the
    qubit. Putting it all in the qubit's own cell makes doses depend on where in the cell the
    qubit sits, an error of order h that fails the spec's grid-convergence check."""
    el = chip.electrode
    a = kappa(chip) * absorption(el.material, el.thickness, chip.band_energy, gap=el.gap) * el.area
    x0, x1, tx = _bilinear(chip.qubits[:, 0], chip.h, chip.nx)
    y0, y1, ty = _bilinear(chip.qubits[:, 1], chip.h, chip.ny)
    n = len(chip.qubits)
    rows = np.tile(np.arange(n), 4)
    cols = np.concatenate([y0 * chip.nx + x0, y0 * chip.nx + x1, y1 * chip.nx + x0, y1 * chip.nx + x1])
    w = np.concatenate([(1 - tx) * (1 - ty), tx * (1 - ty), (1 - tx) * ty, tx * ty])
    return sp.csr_matrix((a * w, (rows, cols)), shape=(n, chip.ncell))


def _check_trap_film(chip, material, gap):
    """Design rule: a superconducting film is a sink only if its recombination phonons cannot
    break pairs in the qubits. A film of the qubits' own metal is allowed, with a warning."""
    if MATERIALS[material].normal or gap < chip.electrode.gap:
        return
    if material == chip.electrode.material:
        warnings.warn(f"the {material} film is counted as a phonon sink, but the qubits are {material} too, so "
                      "its recombination phonons can still break pairs in them; the result is optimistic", stacklevel=4)
        return
    raise ValueError(f"the {material} film (gap {gap / UEV:.0f} ueV) absorbs band phonons, but its recombination "
                     f"phonons are pair-breaking for the qubits (gap {chip.electrode.gap / UEV:.0f} ueV)")


def layer_absorption(chip, layer):
    """P for a band phonon hitting the layer's film, after checking that the film may be a sink."""
    gap = chip.gaps.get(layer.material, MATERIALS[layer.material].gap)
    P = absorption(layer.material, layer.thickness, chip.band_energy, gap=gap)
    if P > 0:
        _check_trap_film(chip, layer.material, gap)
    return P


def face_absorption(chip, include_design=True):
    """Per-hit absorption probability (ny, nx) of the top and the back face: each film's P times its
    coverage, summed over the face's films (and the design film on its face)."""
    x = {"top": np.zeros((chip.ny, chip.nx)), "back": np.zeros((chip.ny, chip.nx))}
    layers = [("top", lay) for lay in chip.top] + [("back", lay) for lay in chip.back]
    layers += [(chip.design_face, chip.design)] if include_design else []
    for face, layer in layers:
        if layer.coverage.any():
            x[face] = x[face] + layer_absorption(chip, layer) * layer.coverage
    for face, v in x.items():
        if v.max() >= 1:
            raise ValueError(f"the films on the {face} face would absorb {v.max():.2f} of the phonons hitting a cell: "
                             "their coverages overlap")
    return x["top"], x["back"]


@functools.lru_cache(maxsize=8)
def _landing(nx, ny, h, d):
    """One flight's landing kernel on cell offsets up to the die size, averaged over 4 x 4 points of the
    landing cell, and its sum over the die from each cell."""
    ox, oy = np.arange(1 - nx, nx) * h, np.arange(1 - ny, ny) * h
    f = np.zeros((len(oy), len(ox)))
    for a in (np.arange(4) - 1.5) / 4:
        for b in (np.arange(4) - 1.5) / 4:
            f += d**2 / (np.pi * ((ox[None, :] + a * h) ** 2 + (oy[:, None] + b * h) ** 2 + d**2) ** 2) * h**2 / 16
    return f, fftconvolve(np.ones((ny, nx)), f, mode="same")


def flight_average(chip, x, adjoint=False):
    """x (ny, nx) averaged over where a phonon leaving each cell lands after one flight across the die:
    the Lambertian kernel d^2 / pi (rho^2 + d^2)^2, renormalised over the die. The walk meets a film
    only where its flights land, so a patch narrower than a hop acts through this average; a
    cell-scale field would feel it at full strength (docs/theory.md). adjoint=True applies the transpose."""
    x = np.asarray(x, float)
    if not x.any():
        return np.zeros_like(x)  # exact zeros, which the FFT would blur by 1e-17
    f, norm = _landing(chip.nx, chip.ny, chip.h, chip.d)
    if adjoint:
        return fftconvolve(x / norm, f, mode="same")
    return fftconvolve(x, f, mode="same") / norm


def walk_coefficients(chip, xt=None, xb=None):
    """Lateral diffusivity D, sink rate gamma (1/s) and release strength s, each (ny, nx), for per-hit
    absorption xt on the top face and xb on the back (default face_absorption(chip)), both averaged
    over one flight. A phonon survives a round trip between the faces (time 1 / kappa) with
    probability 1 - Q = (1 - xt)(1 - xb): the films remove phonons at the kinetic rate kappa Q, and
    the survivors spread with D (1 - Q), since a phonon absorbed at a hit makes no further hop. The
    release s = (1 - xb)(2 - xt) / 2 counts the first hits (half the phonons go up first); with the
    first-flight term, a uniform film then gets the walk's exact mean number of top-face hits
    (docs/theory.md). The electrodes absorb under 1 % per hit and add their kinetic rate."""
    if xt is None:
        xt, xb = face_absorption(chip)
    st, sb = flight_average(chip, xt), flight_average(chip, xb)
    Q = 1 - (1 - st) * (1 - sb)
    el = np.asarray(electrode_matrix(chip).sum(0)).reshape(chip.ny, chip.nx) / chip.h**2
    return chip.D * (1 - Q), kappa(chip) * Q + el, (1 - sb) * (2 - st) / 2


def chip_operator(chip, coeffs=None):
    """The chip's operator, Gel and release strength per cell (ncell,); coeffs (D, gamma, s) defaults to
    walk_coefficients(chip). The wall loss keeps chip.D: the wall's 4 / (cs p_wall) is about 1000 times
    the half cell's h / 2D on baity2026, so the local D (1 - Q) would move it by under 0.2 %."""
    D, gamma, s = walk_coefficients(chip) if coeffs is None else coeffs
    return operator(chip.nx, chip.ny, chip.h, D, gamma, edge_coefficient(chip)), electrode_matrix(chip), np.ravel(s)


def dose_maps(op, Gel, s=1.0):
    """U (n_q, ncell): U[j, c] is the fraction of phonons released in cell c that electrode j absorbs
    from the diffusive field (the first-flight term is separate). s is the release strength per cell
    (chip_operator's third value; 1 gives the bare field). Row j is S^-1 gamma_j; this is the forward
    answer because S is symmetric (reciprocity)."""
    return op.solve(Gel.T.toarray()).T * np.ravel(s)


def time_steps(t_end, refine=1):
    """Backward-Euler step lengths (s): 0.01 us x 2^k for k = 0 to 6, four steps each, then 1 us
    steps, the last one cut to end at t_end. refine = 2 halves every step."""
    coarse = [1e-8 * 2 ** (k // 4) for k in range(28)]
    coarse += [1e-6] * max(0, math.ceil((t_end - sum(coarse)) / 1e-6))
    out, t = [], 0.0
    for s in coarse:
        s = min(s, t_end - t)
        if s <= 1e-12 * t_end:
            break
        out += [s / refine] * refine
        t += s
    return np.array(out)


def transient(op, init, probe, dt, rel_tol=1e-7):
    """Backward Euler (h^2 I + dt S) W_next = h^2 W from W = init, (ncell,) or (ncell, m).
    Returns the end time of each step and probe @ W after it, shape (K, n_probe, m). Stops once
    every column's remaining energy h^2 sum(W) is at most rel_tol of its start."""
    W = init.toarray() if sp.issparse(init) else np.array(init, float)
    W = W.reshape(len(W), -1)
    h2 = op.h**2
    start = h2 * W.sum(0)
    eye = sp.identity(W.shape[0], format="csc")
    lus, times, values, t = {}, [], [], 0.0
    for step in dt:
        if step not in lus:
            lus[step] = splu((h2 * eye + step * op.S).tocsc())
        W = lus[step].solve(h2 * W)
        t += step
        times.append(t)
        values.append(probe @ W)
        if np.all(h2 * W.sum(0) <= rel_tol * start):
            break
    return np.array(times), np.array(values)


def flight_kernel(rho, d, depth=None):
    """Probability per unit top-face area that an emitted phonon first lands at lateral distance
    rho: (1 / 4 pi d)(1/rho - 1/sqrt(rho^2 + d^2)) for a source spread uniformly over the depth,
    z0 / 4 pi R^3 for a point source at depth z0 below the top face (0 when z0 = 0)."""
    rho = np.asarray(rho, float)
    if depth is None:
        with np.errstate(divide="ignore"):
            return (1 / rho - 1 / np.hypot(rho, d)) / (4 * np.pi * d)
    R3 = (rho**2 + depth**2) ** 1.5
    return np.divide(depth, 4 * np.pi * R3, out=np.zeros_like(R3), where=R3 > 0)


def _F(a, b):
    """Integral of 1/rho over an a x b rectangle with rho measured from one corner."""
    out = np.zeros(np.broadcast(a, b).shape)
    a, b = np.broadcast_arrays(a, b)
    m = (a > 0) & (b > 0)
    out[m] = a[m] * np.arcsinh(b[m] / a[m]) + b[m] * np.arcsinh(a[m] / b[m])
    return out


def _cell_kernel(chip, q, rho, depth):
    """flight_kernel averaged over impacts spread uniformly over the cell that holds electrode q
    (spec: first flight within a shared cell). The electrode cuts the cell into four rectangles."""
    h = chip.h
    c = cell_of(chip, q)
    x0, y0 = (c % chip.nx) * h, (c // chip.nx) * h
    sides = [(np.clip(q[:, 0] - x0, 0, h), np.clip(q[:, 1] - y0, 0, h)),
             (np.clip(x0 + h - q[:, 0], 0, h), np.clip(y0 + h - q[:, 1], 0, h))]
    rects = [(a[0], b[1]) for a in sides for b in sides]
    if depth is None:
        inv_rho = sum(_F(a, b) for a, b in rects) / h**2
        return (inv_rho - 1 / np.hypot(rho, chip.d)) / (4 * np.pi * chip.d)
    # solid angle of an a x b rectangle seen from depth z0 above one corner
    omega = sum(np.arctan2(a * b, depth * np.sqrt(a**2 + b**2 + depth**2)) for a, b in rects)
    return omega / (4 * np.pi * h**2)


def first_flight(chip, xy, depth=None):
    """B (n_q, n): fraction of an impact's phonon energy that electrode j absorbs on the first
    flight, for impacts at xy (n, 2); depth None means spread uniformly over the depth."""
    xy = np.atleast_2d(np.asarray(xy, float))
    q = chip.qubits
    rho = np.hypot(q[:, None, 0] - xy[None, :, 0], q[:, None, 1] - xy[None, :, 1])
    k = flight_kernel(rho, chip.d, depth)
    jq, ji = np.nonzero(cell_of(chip, q)[:, None] == cell_of(chip, xy)[None, :])
    if len(jq):
        k[jq, ji] = _cell_kernel(chip, q[jq], rho[jq, ji], depth)
    el = chip.electrode
    return absorption(el.material, el.thickness, chip.band_energy, gap=el.gap) * el.area * k


def first_flight_cells(chip):
    """B (n_q, ncell) for depth-uniform impacts at every cell centre."""
    return first_flight(chip, cell_centres(chip.nx, chip.ny, chip.h))
