"""Ballistic phonons in the slab, the check on the diffusion model: straight flights at c_s,
absorption at each face and edge hit by the local films or the wall, otherwise diffuse
(Lambertian) re-emission, as Yelton simulate it."""
import dataclasses

import numpy as np
from scipy.spatial import cKDTree

from .materials import absorption
from .phonon import face_absorption, layer_absorption

CHUNK = 100_000


@dataclasses.dataclass
class MCResult:
    dose: np.ndarray  # (n_q,) fraction of the phonon energy each electrode absorbs
    absorbed: dict  # phonons absorbed on the top face, the back face and the edges
    arrivals: np.ndarray  # (n_q, n_bins) dose by the time it arrives, binned by t_edges
    mean_time: float  # mean time from release to absorption, s


def lambertian(axis, sign, rng):
    """Unit vectors (m, 3) leaving a face whose inward normal is sign * e_axis: cos theta = sqrt(U)."""
    m = len(axis)
    mu = np.sqrt(rng.random(m))
    s, ang = np.sqrt(1 - mu**2), 2 * np.pi * rng.random(m)
    u, i = np.empty((m, 3)), np.arange(m)
    u[i, axis] = sign * mu
    u[i, (axis + 1) % 3] = s * np.cos(ang)
    u[i, (axis + 2) % 3] = s * np.sin(ang)
    return u


def _inside(islands):
    """Exact point-in-union test for axis-aligned rectangles, by a table over their own edges."""
    if len(islands) == 0:
        return lambda x, y: np.zeros(len(x), bool)
    xs, ys = np.unique(islands[:, [0, 2]]), np.unique(islands[:, [1, 3]])
    table = np.zeros((len(xs) - 1, len(ys) - 1), bool)
    for x0, y0, x1, y1 in islands:
        table[np.searchsorted(xs, x0):np.searchsorted(xs, x1), np.searchsorted(ys, y0):np.searchsorted(ys, y1)] = True

    def inside(x, y):
        i, j = np.searchsorted(xs, x, "right") - 1, np.searchsorted(ys, y, "right") - 1
        ok = (i >= 0) & (i < len(xs) - 1) & (j >= 0) & (j < len(ys) - 1)
        out = np.zeros(len(x), bool)
        out[ok] = table[i[ok], j[ok]]
        return out

    return inside


def run(chip, source_xy, depth, n, seed, islands=None, tally_radius=100e-6, t_edges=None):
    """n phonons released isotropically at source_xy, at `depth` below the top face (None: uniform
    over the depth). Absorption per hit is the coverage-weighted sum of the face's films; with
    `islands` the design film counts only inside them. Dose j is the top-face hits within
    tally_radius of qubit j per phonon and unit area, times P_el A_el."""
    faces = dict(zip(("top", "back"), face_absorption(chip, include_design=islands is None)))
    isl = None if islands is None else np.asarray(islands, float).reshape(-1, 4)
    p_isl = layer_absorption(chip, chip.design) if isl is not None and len(isl) else 0.0
    if not (faces["top"].any() or faces["back"].any() or chip.p_wall > 0 or p_isl > 0):
        raise ValueError("no phonon sink: every face and edge reflects, so phonons are never absorbed")
    q = chip.qubits
    tree = cKDTree(q)
    if len(q) > 1 and tally_radius >= tree.query(q, k=2)[0][:, 1].min() / 2:
        raise ValueError("tally discs overlap: tally_radius must be below half the closest qubit spacing")
    inside = _inside(isl) if p_isl > 0 else None
    centres = np.stack(np.meshgrid((np.arange(chip.nx) + 0.5) * chip.h, (np.arange(chip.ny) + 0.5) * chip.h), -1)
    near_cell = tree.query(centres.reshape(-1, 2))[0].reshape(chip.ny, chip.nx) <= tally_radius + chip.h  # cheap pre-filter
    el = chip.electrode
    weight = absorption(el.material, el.thickness, chip.band_energy, gap=el.gap) * el.area / (n * np.pi * tally_radius**2)
    t_edges = np.asarray([] if t_edges is None else t_edges, float)
    nb = max(len(t_edges) - 1, 0)
    hits, arrivals = np.zeros(len(q)), np.zeros(len(q) * nb)
    absorbed, total_time = {"top": 0, "back": 0, "edge": 0}, 0.0
    L = np.array([chip.Lx, chip.Ly, chip.d])
    rng = np.random.default_rng(seed)
    for first in range(0, n, CHUNK):
        m = min(CHUNK, n - first)
        pos = np.empty((m, 3))
        pos[:, :2] = source_xy
        pos[:, 2] = chip.d * rng.random(m) if depth is None else depth
        mu, ang = 2 * rng.random(m) - 1, 2 * np.pi * rng.random(m)
        u = np.stack([np.sqrt(1 - mu**2) * np.cos(ang), np.sqrt(1 - mu**2) * np.sin(ang), mu], axis=1)
        t = np.zeros(m)
        while len(pos):
            with np.errstate(divide="ignore", invalid="ignore"):
                dist = np.where(u > 0, (L - pos) / u, np.where(u < 0, -pos / u, np.inf))
            axis = dist.argmin(1)
            i = np.arange(len(pos))
            step = dist[i, axis]
            far = u[i, axis] > 0  # the hit face is at L[axis], not at 0
            pos = np.clip(pos + step[:, None] * u, 0, L)
            pos[i, axis] = np.where(far, L[axis], 0.0)
            t += step / chip.cs
            top, back = (axis == 2) & ~far, (axis == 2) & far
            ix = np.minimum((pos[:, 0] / chip.h).astype(int), chip.nx - 1)
            iy = np.minimum((pos[:, 1] / chip.h).astype(int), chip.ny - 1)
            cand = np.flatnonzero(top & near_cell[iy, ix])
            if len(cand):
                dq, jq = tree.query(pos[cand, :2], distance_upper_bound=tally_radius)
                ok = np.isfinite(dq)
                hits += np.bincount(jq[ok], minlength=len(q))
                if nb:
                    b = np.searchsorted(t_edges, t[cand][ok], "right") - 1
                    keep = (b >= 0) & (b < nb)
                    arrivals += np.bincount(jq[ok][keep] * nb + b[keep], minlength=len(q) * nb)
            p_abs = np.full(len(pos), chip.p_wall)
            p_abs[top], p_abs[back] = faces["top"][iy[top], ix[top]], faces["back"][iy[back], ix[back]]
            if inside is not None:
                on = top if chip.design_face == "top" else back
                p_abs[on] += p_isl * inside(pos[on, 0], pos[on, 1])
            gone = rng.random(len(pos)) < p_abs
            absorbed["top"] += int((gone & top).sum())
            absorbed["back"] += int((gone & back).sum())
            absorbed["edge"] += int((gone & (axis < 2)).sum())
            total_time += t[gone].sum()
            stay = ~gone
            pos, t, axis, far = pos[stay], t[stay], axis[stay], far[stay]
            u = lambertian(axis, np.where(far, -1, 1), rng)
    return MCResult(hits * weight, absorbed, arrivals.reshape(len(q), nb) * weight, total_time / n)
