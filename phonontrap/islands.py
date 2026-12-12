"""From coverage map to hardware: square copper islands on a lattice, chosen by error diffusion."""
import numpy as np


def _overlap(a0, a1, n, h):
    """(len(a0), n): length that each interval [a0, a1] shares with each cell [c h, (c + 1) h]."""
    c = np.arange(n) * h
    return np.clip(np.minimum(np.asarray(a1, float)[:, None], c + h) - np.maximum(np.asarray(a0, float)[:, None], c), 0, None)


def dither(phi, chip, pitch=250e-6, side=200e-6, phi_max=0.64):
    """Islands (n, 4) of [x0, y0, x1, y1] in m: a side x side square at lattice site
    ((i + 0.5) pitch, (j + 0.5) pitch) wherever serpentine Floyd-Steinberg dithering of the
    site's mean phi / phi_max gives 1. Sites whose square touches a keep-out cell stay empty and
    pass their value on. At the lattice boundary the weights are renormalised over the neighbours
    that exist, so the island area matches the map to within half an island."""
    if not np.isclose(side**2, phi_max * pitch**2, rtol=1e-9):
        raise ValueError(f"a {side * 1e6:g} um island on a {pitch * 1e6:g} um lattice covers "
                         f"{side**2 / pitch**2:.4f} of its site, but phi_max is {phi_max}; the island area would not match the map")
    # a strip narrower than one pitch at the far die edges gets no sites; fine while the die is a multiple of the pitch
    nx, ny = int(chip.Lx / pitch + 1e-9), int(chip.Ly / pitch + 1e-9)
    sx, sy = np.arange(nx) * pitch, np.arange(ny) * pitch
    target = _overlap(sy, sy + pitch, chip.ny, chip.h) @ np.asarray(phi, float) @ _overlap(sx, sx + pitch, chip.nx, chip.h).T
    value = target / (pitch**2 * phi_max)
    cx, cy = sx + pitch / 2, sy + pitch / 2
    keep = chip.keepout[chip.design_face].astype(float)
    blocked = _overlap(cy - side / 2, cy + side / 2, chip.ny, chip.h) @ keep @ _overlap(cx - side / 2, cx + side / 2, chip.nx, chip.h).T > 0
    out = np.zeros((ny, nx), bool)
    for j in range(ny):
        step = 1 if j % 2 == 0 else -1
        for i in range(nx)[::step]:
            out[j, i] = not blocked[j, i] and value[j, i] >= 0.5
            spread = [(j, i + step, 7), (j + 1, i - step, 3), (j + 1, i, 5), (j + 1, i + step, 1)]
            spread = [(b, a, w) for b, a, w in spread if b < ny and 0 <= a < nx]
            total = sum(w for _, _, w in spread)
            for b, a, w in spread:
                value[b, a] += (value[j, i] - out[j, i]) * w / total
    jj, ii = np.nonzero(out)
    return np.stack([cx[ii] - side / 2, cy[jj] - side / 2, cx[ii] + side / 2, cy[jj] + side / 2], axis=1)


def rasterise(islands, chip):
    """Coverage (ny, nx): the fraction of each cell that the islands cover."""
    isl = np.asarray(islands, float).reshape(-1, 4)
    return _overlap(isl[:, 1], isl[:, 3], chip.ny, chip.h).T @ _overlap(isl[:, 0], isl[:, 2], chip.nx, chip.h) / chip.h**2


def write_islands_csv(path, islands):
    """One rectangle per row, x0, y0, x1, y1 in micrometres."""
    np.savetxt(path, np.asarray(islands, float).reshape(-1, 4) * 1e6, delimiter=",", fmt="%.3f",
               header="x0_um,y0_um,x1_um,y1_um", comments="")
