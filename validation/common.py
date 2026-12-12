"""Pieces shared by the validation scripts V0 to V5: sources, virtual electrodes, x_qp after a
release, and the results tables. The scripts run from the repository root."""
import csv
import dataclasses
from pathlib import Path

import numpy as np

from phonontrap.geometry import cell_of
from phonontrap.phonon import (chip_operator, electrode_matrix, face_absorption, first_flight, flight_average,
                               time_steps, transient)
from phonontrap.qp import injected_density, riccati_step

RESULTS = Path(__file__).resolve().parent / "results"


def at(chip, xy):
    """The chip with its electrodes moved to xy, for electrode_matrix and first_flight. The phonon
    operator stays the real chip's, so these virtual electrodes only probe the field."""
    xy = np.atleast_2d(np.asarray(xy, float))
    return dataclasses.replace(chip, qubits=xy, qubit_ids=list(range(len(xy))))


def top_release(chip):
    """Release strength (ncell,) of a source on the top face, such as an injector junction: its
    phonons travel down first, so the walk receives 1 - sb (walk_coefficients' s is for sources
    inside the substrate, whose upward half meets the top face first)."""
    return 1 - flight_average(chip, face_absorption(chip)[1]).ravel()


def source(chip, xy, s):
    """Initial density (ncell,) for unit phonon energy released at xy with release strength s (ncell,)."""
    c = cell_of(chip, [xy])[0]
    e = np.zeros(chip.ncell)
    e[c] = s[c] / chip.h**2
    return e


def x_after(op, init, probe, B, E, qp, t_end):
    """Times (K + 1,), from 0 and then the end of each backward-Euler step, and x (K + 1, n) at the
    probe electrodes after phonon energy E: the first flight E B (n,) arrives at t = 0, then the walk
    from init (ncell,) feeds each electrode a source g held constant on each step; g is 0 once the
    transient has stopped."""
    dt = time_steps(t_end)
    t, P = transient(op, init * E, probe, dt)
    g = np.zeros((len(dt), probe.shape[0]))
    g[: len(t)] = injected_density(P[:, :, 0], qp)
    x = injected_density(E * np.asarray(B, float), qp)
    out = [x]
    for k, step in enumerate(dt):
        x = riccati_step(x, g[k], step, qp.s, qp.r)[0]
        out.append(x)
    return np.r_[0.0, np.cumsum(dt)], np.array(out)


def impact_x(chip, qp, xy, depth, probe_xy, E, t_end):
    """Times and x at virtual electrodes probe_xy (n, 2) after phonon energy E released at xy,
    depth below the top face: the first flight from that point, then the walk (x_after)."""
    op, _, s = chip_operator(chip)
    v = at(chip, probe_xy)
    return x_after(op, source(chip, xy, s), electrode_matrix(v), first_flight(v, [xy], depth)[:, 0], E, qp, t_end)


def write(name, header, rows):
    """Write validation/results/<name> and print it."""
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(", ".join(header))
    for r in rows:
        print(", ".join(f"{v:.4g}" if isinstance(v, float) else str(v) for v in r))
