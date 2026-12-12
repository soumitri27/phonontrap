"""Where the copper goes: adjoint gradients of a surrogate objective, optimality-criteria updates
under an area budget, and equal-area layout families as the baselines to beat."""
import dataclasses

import numpy as np
import scipy.sparse as sp
from scipy.constants import e

from .geometry import Layer, cell_centres
from .phonon import chip_operator, dose_maps, face_absorption, first_flight_cells, flight_average, kappa, layer_absorption, walk_coefficients
from .qp import injected_density
from .surrogate import default_bins, surrogate_pimp

KEV = 1e3 * e


def density_filter(chip, allowed, radius):
    """W (ncell, ncell), csr: each allowed cell averages rho over allowed cells within radius,
    with weights max(0, radius - distance) normalised per row; rows and columns of other cells are 0."""
    allowed = np.asarray(allowed, bool).ravel()
    iy, ix = np.divmod(np.arange(chip.ncell), chip.nx)
    k = int(radius // chip.h)
    rows, cols, vals = [], [], []
    for dy in range(-k, k + 1):
        for dx in range(-k, k + 1):
            w = radius - chip.h * np.hypot(dx, dy)
            if w <= 0:
                continue
            jx, jy = ix + dx, iy + dy
            ok = (jx >= 0) & (jx < chip.nx) & (jy >= 0) & (jy < chip.ny)
            src, dst = np.flatnonzero(ok), (jy * chip.nx + jx)[ok]
            keep = allowed[src] & allowed[dst]
            rows.append(src[keep])
            cols.append(dst[keep])
            vals.append(np.full(keep.sum(), w))
    W = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(chip.ncell,) * 2)
    s = np.asarray(W.sum(1)).ravel()
    return (sp.diags(np.divide(1.0, s, out=np.zeros_like(s), where=s > 0)) @ W).tocsr()


def check_budget(f, allowed, phi_max):
    """The area budget f (fraction of the die) must fit: 0 < f <= phi_max x allowed fraction."""
    cap = phi_max * np.mean(allowed)
    if not 0 < f <= cap * (1 + 1e-12):
        raise ValueError(f"budget f = {f} must lie in (0, {cap:.4f}], phi_max times the allowed fraction of the die")


class Objective:
    """J(phi) and dJ/dphi for a coverage map phi of the chip's design film. kind "logical": mean
    surrogate p_imp over impact cells (every stride-th cell in x and y) and energies; kind "energy":
    mean phonon energy absorbed by all qubits. rounds sets the surrogate's window."""

    # stride 4 and default_bins(300), checked on baity2026 with uniform copper and the distance-5 fit:
    # logical J at f = 0.1 is 0.7527907 against 0.7527969 at stride 1 with 300 one-round bins (-0.001 %),
    # within 0.01 % of stride 1 at f = 0.01 to 0.64; energy J +0.15 % against stride 1
    def __init__(self, chip, qp, kind, params=None, stride=4, bins=None, energies=None, rounds=300):
        if kind not in ("logical", "energy"):
            raise ValueError(f"kind must be 'logical' or 'energy', got {kind!r}")
        if kind == "logical" and params is None:
            raise ValueError("the logical objective needs surrogate params (see surrogate.load_or_fit)")
        self.chip, self.qp, self.kind, self.params = chip, qp, kind, params
        start = stride // 2  # one sample per stride x stride block, near its middle, so the set is centred
        iy, ix = np.meshgrid(np.arange(start, chip.ny, stride), np.arange(start, chip.nx, stride), indexing="ij")
        self.cells = (iy * chip.nx + ix).ravel()
        energies = chip.preset["impact_energy"] if energies is None else energies
        self.Q = qp.f_ph * np.atleast_1d(np.asarray(energies, float))
        self.bins = default_bins(rounds) if bins is None else np.asarray(bins)
        self.x0 = face_absorption(chip, include_design=False)  # (top, back) without the design film
        self.P_trap = layer_absorption(chip, chip.design)
        self.B = first_flight_cells(chip)[:, self.cells]
        self.X_per_J = float(injected_density(1.0, qp))

    def __call__(self, phi):
        c = self.chip
        x = self.P_trap * np.asarray(phi, float).reshape(c.ny, c.nx)
        top = c.design_face == "top"
        xt, xb = (self.x0[0] + x, self.x0[1]) if top else (self.x0[0], self.x0[1] + x)
        op, Gel, s = chip_operator(c, walk_coefficients(c, xt, xb))
        U = dose_maps(op, Gel)  # release 1 here; it enters per impact below
        s = s[self.cells]
        frac = s * U[:, self.cells] + self.B  # fraction of Q each electrode absorbs, per impact
        N = frac.shape[1] * len(self.Q)
        if self.kind == "energy":
            J = self.Q.sum() * frac.sum() / N
            Gf = np.full_like(frac, self.Q.sum() / N)  # dJ/dfrac
        else:
            J, Gf = 0.0, np.zeros_like(frac)
            for Q in self.Q:
                p, dp = self._pimp(Q * self.X_per_J * frac.T)
                J += p.sum() / N
                Gf += (Q * self.X_per_J / N) * dp.T
        G = np.zeros_like(U)  # dJ/du_j
        G[:, self.cells] = s * Gf
        lam = op.solve(G.T)  # lambda_j = S^-1 dJ/du_j (S is symmetric)
        # dJ/dQ per cell: Q raises the sink kappa Q and lowers the conductance of the cell's faces (the
        # mean of the two cells' D (1 - Q)) by D / 2 per unit Q
        L, V = lam.T.reshape(-1, c.ny, c.nx), U.reshape(-1, c.ny, c.nx)
        hx, hy = (np.diff(L, axis=2) * np.diff(V, axis=2)).sum(0), (np.diff(L, axis=1) * np.diff(V, axis=1)).sum(0)
        flow = np.zeros((c.ny, c.nx))
        flow[:, 1:] += hx
        flow[:, :-1] += hx
        flow[1:] += hy
        flow[:-1] += hy
        st, sb = flight_average(c, xt), flight_average(c, xb)
        g = ((-c.h**2 * kappa(c) * (L * V).sum(0) + c.D / 2 * flow) * (1 - (sb if top else st))).ravel()
        ds = -(1 - sb) / 2 if top else -(2 - st) / 2  # of the release (1 - sb)(2 - st) / 2 at each impact
        g[self.cells] += (Gf * U[:, self.cells]).sum(0) * ds.ravel()[self.cells]
        return J, self.P_trap * flight_average(c, g.reshape(c.ny, c.nx), adjoint=True)

    def _pimp(self, X):
        chunk = max(1, int(4e6 // (X.shape[1] * len(self.bins))))  # bounds memory for fine bins
        out = [surrogate_pimp(X[i:i + chunk], self.qp, self.params, int(self.bins.sum()), self.chip.preset["t_c"], self.bins)
               for i in range(0, len(X), chunk)]
        return np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out])


def oc_step(rho, dJ_drho, dV_drho, target, move=0.2, damping=0.5):
    """Optimality-criteria update rho (-g / (Lambda dV))^damping inside the move limit, with Lambda
    bisected in log space until the area dV . rho is within 1e-9 (relative) of target. Cells with
    dV = 0 (outside the allowed region) keep their value."""
    rho, new = np.asarray(rho, float), np.array(rho, float)
    act = np.asarray(dV_drho) > 0
    r, dV = rho[act], np.asarray(dV_drho)[act]
    ratio = np.log(np.maximum(-np.asarray(dJ_drho)[act], 1e-30) / dV)
    lo, hi = np.maximum(0.0, r - move), np.minimum(1.0, r + move)
    base = np.maximum(r, 1e-3)  # a cell at 0 must be able to grow back
    trial = lambda log_lam: np.clip(base * np.exp(damping * (ratio - log_lam)), lo, hi)
    a, b = ratio.min() - 100, ratio.max() + 100
    for _ in range(300):
        mid = 0.5 * (a + b)
        x = trial(mid)
        v = dV @ x
        if abs(v - target) <= 1e-9 * target:
            break
        a, b = (mid, b) if v > target else (a, mid)
    new[act] = x
    return new


@dataclasses.dataclass
class Result:
    phi: np.ndarray
    rho: np.ndarray
    history: list


def _start(start, allowed, dV, target):
    if start == "uniform":
        return allowed * (target / dV.sum())
    rho = np.random.default_rng(start).uniform(0, 1, len(allowed)) * allowed
    a, b = 0.0, 1 / rho[allowed].min()  # at b every allowed cell is full: the largest area there is
    for _ in range(200):
        s = 0.5 * (a + b)
        v = dV @ np.minimum(s * rho, 1)
        if abs(v - target) <= 1e-12 * target:
            break
        a, b = (s, b) if v < target else (a, s)
    return np.minimum(s * rho, 1)


def optimise(chip, qp, f, face="back", kind="logical", starts=("uniform", 1, 2, 3), max_iter=300, tol=1e-3,
             params=None, **options):
    """Copper maps for budget f on one face, one Result per start; phi = phi_max W rho and the
    copper area sum(phi) h^2 equals f times the die area. options go to Objective."""
    phi_max = chip.preset["phi_max"]
    allowed = ~chip.keepout[face]
    check_budget(f, allowed, phi_max)
    chip = dataclasses.replace(chip, design_face=face,
                               design=Layer(chip.design.material, chip.design.thickness, np.zeros((chip.ny, chip.nx))))
    W = density_filter(chip, allowed, chip.preset["filter_radius"])
    dV = phi_max * chip.h**2 * np.asarray(W.sum(0)).ravel()
    target = f * chip.Lx * chip.Ly
    obj = Objective(chip, qp, kind, params=params, **options)
    results = []
    for start in starts:
        rho, history = _start(start, allowed.ravel(), dV, target), []
        for _ in range(max_iter):
            J, dJ = obj(phi_max * (W @ rho))
            history.append(J)
            new = oc_step(rho, phi_max * (W.T @ dJ.ravel()), dV, target)
            done = np.abs(new - rho).max() < tol
            rho = new
            if done:
                break
        phi = phi_max * (W @ rho)
        history.append(obj(phi)[0])
        results.append(Result(phi.reshape(chip.ny, chip.nx), rho, history))
    return results


def families(chip, f, phi_max):
    """Equal-area baselines on the chip's design face: [(name, params, phi)]. Each shape is a set
    {field <= size}; coverage is phi_in times the fraction of 8 x 8 sub-samples inside it, for
    phi_in = phi_max x (1/4, 1/2, 3/4, 1). The size is the smallest at which the area reaches the
    budget (found exactly by sorting the field), then the map is scaled to the exact area."""
    allowed = ~chip.keepout[chip.design_face].ravel()
    target, h, sub = f * chip.Lx * chip.Ly, chip.h, 8
    o = (np.arange(sub) + 0.5) / sub * h
    ox, oy = np.meshgrid(o, o)
    pts = (cell_centres(chip.nx, chip.ny, h) - h / 2)[:, None, :] + np.stack([ox.ravel(), oy.ravel()], -1)[None]
    x, y = pts[..., 0], pts[..., 1]
    q = chip.qubits
    dmin = np.full(x.shape, np.inf)
    for qx, qy in q:
        dmin = np.minimum(dmin, np.hypot(x - qx, y - qy))
    cx, cy = (q.min(0) + q.max(0)) / 2
    rows = np.unique(np.round(q[:, 1], 12))
    mids = (rows[1:] + rows[:-1]) / 2
    fields = {"square": 2 * np.maximum(np.abs(x - cx), np.abs(y - cy)), "disc": dmin,
              "band": np.minimum(np.minimum(x, chip.Lx - x), np.minimum(y, chip.Ly - y)),
              "stripes": 2 * np.min(np.abs(y[..., None] - mids), axis=-1)}
    shapes = [(n, {}, fld) for n, fld in fields.items()]
    shapes += [("ring", {"r_in": r_in}, np.where(dmin >= r_in, dmin, np.inf)) for r_in in np.linspace(0, 2e-3, 8)]
    out = []
    for name, extra, field in shapes:
        flat = field.ravel()
        order = np.argsort(flat, kind="stable")
        for phi_in in phi_max * np.array([0.25, 0.5, 0.75, 1.0]):
            w = np.repeat(allowed, sub * sub) * phi_in * h**2 / sub**2
            cum = np.cumsum(w[order])
            finite = np.isfinite(flat[order])
            reach = np.flatnonzero((cum >= target) & finite)
            size = flat[order][reach[0]] if len(reach) else flat[order][finite][-1]
            frac = (field <= size).mean(axis=1) * allowed
            phi = phi_in * frac * (target / (phi_in * frac.sum() * h**2))
            if phi.max() <= phi_max * (1 + 1e-12):
                out.append((name, {**extra, "phi_in": float(phi_in), "size": float(size)}, phi.reshape(chip.ny, chip.nx)))
    return out
