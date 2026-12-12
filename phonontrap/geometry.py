"""Die, grid, films, qubit layout and keep-out masks.

Coordinates start at the die's lower-left corner. Cell (iy, ix) has flat index iy * nx + ix
and centre ((ix + 0.5) h, (iy + 0.5) h). Maps are arrays of shape (ny, nx).
"""
import csv
from dataclasses import dataclass

import numpy as np
import stim


@dataclass(frozen=True)
class Layer:
    material: str
    thickness: float
    coverage: np.ndarray  # (ny, nx), fraction of each cell covered by the film


@dataclass(frozen=True)
class Electrode:
    material: str
    area: float
    thickness: float
    volume: float
    gap: float  # the qubit's own gap, J


@dataclass(frozen=True)
class Chip:
    Lx: float
    Ly: float
    d: float
    h: float
    cs: float
    p_wall: float
    D: float               # lateral diffusivity, m^2/s: the preset's D_factor times cs d
    top: list
    back: list
    design: Layer          # the film the optimiser places, on design_face
    design_face: str
    qubit_ids: list
    qubits: np.ndarray     # (n, 2), metres, in qubit_ids order (sorted)
    electrode: Electrode
    gaps: dict             # film gaps that replace Table 1 values, J; a film of the electrode's metal gets the qubits' gap
    band_energy: float     # energy of the single phonon band, J
    keepout: dict          # face -> (ny, nx) bool
    preset: dict

    @property
    def nx(self):
        return self.design.coverage.shape[1]

    @property
    def ny(self):
        return self.design.coverage.shape[0]

    @property
    def ncell(self):
        return self.nx * self.ny


def grid_shape(Lx, Ly, h):
    n = []
    for L in (Lx, Ly):
        k = L / h
        if abs(k - round(k)) > 1e-9 or round(k) < 1:
            raise ValueError(f"die side {L} m is not a whole number of {h} m cells")
        n.append(int(round(k)))
    return tuple(n)


def cell_centres(nx, ny, h):
    """(ncell, 2) array of cell centres in flat-index order."""
    X, Y = np.meshgrid((np.arange(nx) + 0.5) * h, (np.arange(ny) + 0.5) * h)
    return np.column_stack([X.ravel(), Y.ravel()])


def _check_inside(xy, Lx, Ly):
    if np.any(xy < 0) or np.any(xy[:, 0] > Lx) or np.any(xy[:, 1] > Ly):
        raise ValueError("a qubit lies outside the die")


def surface_code_layout(d_code, pitch, Lx, Ly):
    """Stim's rotated surface-code qubit coordinates, scaled to a nearest-neighbour pitch and
    centred on the die. Returns sorted Stim qubit ids and their (x, y) in metres."""
    c = stim.Circuit.generated("surface_code:rotated_memory_z", distance=d_code, rounds=1)
    coords = c.get_final_qubit_coordinates()
    ids = sorted(coords)
    xy = np.array([coords[i] for i in ids], float) * pitch / np.sqrt(2)
    xy += np.array([Lx, Ly]) / 2 - (xy.min(0) + xy.max(0)) / 2
    _check_inside(xy, Lx, Ly)
    return ids, xy


def read_qubits_csv(path, Lx, Ly):
    """Qubit positions from a CSV with columns stim_id, x_um, y_um, sorted by id."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = sorted((int(r["stim_id"]), float(r["x_um"]), float(r["y_um"])) for r in csv.DictReader(f))
    if not rows:
        raise ValueError(f"{path}: no qubits")
    xy = np.array([[x, y] for _, x, y in rows]) * 1e-6
    _check_inside(xy, Lx, Ly)
    return [i for i, _, _ in rows], xy


def _coverage(value, nx, ny):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise ValueError(f"film coverage must be a number in [0, 1], got {value!r}")
    return np.full((ny, nx), float(value))


def chip_from_preset(p, design=None, face=None, qubits_csv=None, keepout_csv=None):
    """Build a Chip from a loaded preset. `design` is the coverage map of the preset's design
    film on `face` (default: the preset's design_face). Qubits come from a CSV, else from the
    preset's `qubits` positions, else from the surface-code layout. A keep-out CSV (ny rows, nx
    columns of 0 and 1, row k is iy = k) replaces the mask of that face."""
    Lx, Ly = p["die_size"]
    h = p["grid"]
    nx, ny = grid_shape(Lx, Ly, h)
    face = face or p["design_face"]
    if face not in ("top", "back"):
        raise ValueError(f"face must be 'top' or 'back', got {face!r}")
    phi = np.zeros((ny, nx)) if design is None else np.array(design, float)
    if phi.shape != (ny, nx) or np.any(phi < 0) or np.any(phi > 1):
        raise ValueError(f"design map must be ({ny}, {nx}) with values in [0, 1]")
    if qubits_csv:
        ids, xy = read_qubits_csv(qubits_csv, Lx, Ly)
    elif "qubits" in p:
        xy = np.array(p["qubits"], float).reshape(-1, 2)
        _check_inside(xy, Lx, Ly)
        ids = list(range(len(xy)))
    else:
        ids, xy = surface_code_layout(p["d_code"], p["pitch"], Lx, Ly)
    # Default top mask (chosen here): every cell whose centre lies within half a pitch of a qubit,
    # or within the preset's keepout_radius (a paper's stated clearance) when it gives one.
    radius = p.get("keepout_radius", p["pitch"] / 2)
    centres = cell_centres(nx, ny, h)
    near = np.zeros(nx * ny, bool)
    for q in xy:
        near |= np.hypot(*(centres - q).T) <= radius
    keepout = {"back": np.zeros((ny, nx), bool), "top": near.reshape(ny, nx)}
    if keepout_csv:
        k = np.loadtxt(keepout_csv, delimiter=",", ndmin=2)
        if k.shape != (ny, nx) or not np.isin(k, (0, 1)).all():
            raise ValueError(f"{keepout_csv}: keep-out must be ({ny}, {nx}) zeros and ones")
        keepout[face] = k.astype(bool)
    if np.any(phi[keepout[face]] > 0):
        raise ValueError("the design map puts film in keep-out cells")
    w, l = p["electrode_size"]
    t = p["electrode_thickness"]
    electrode = Electrode(p["electrode_material"], w * l, t, w * l * t, p["electrode_gap"])
    films = {k: [Layer(f["material"], f["thickness"], _coverage(f["coverage"], nx, ny)) for f in p.get(k, [])]
             for k in ("top_films", "back_films")}
    return Chip(Lx, Ly, p["thickness"], h, p["c_s"], p["p_wall"], p["D_factor"] * p["c_s"] * p["thickness"], films["top_films"], films["back_films"],
                Layer(p["design_material"], p["design_thickness"], phi), face, list(ids), xy, electrode,
                {p["electrode_material"]: p["electrode_gap"], **p.get("film_gaps", {})}, p["band_energy"], keepout, p)


def cell_of(chip, xy):
    """Flat cell index of each point; points on or beyond the die edge go to the edge cell."""
    xy = np.atleast_2d(np.asarray(xy, float))
    ix = np.clip(np.floor(xy[:, 0] / chip.h).astype(int), 0, chip.nx - 1)
    iy = np.clip(np.floor(xy[:, 1] / chip.h).astype(int), 0, chip.ny - 1)
    return iy * chip.nx + ix
