"""Command line: phonontrap forward | optimise | compare | mc | validate (or python -m phonontrap.cli)."""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import plots
from .evaluate import _optimise, compare, evaluate, impact_maps, surrogate_at, uniform_map
from .geometry import cell_centres, cell_of, chip_from_preset
from .islands import dither, write_islands_csv
from .optimise import check_budget
from .presets import load_preset
from .qp import qp_from_preset
from .surrogate import load_or_fit

REPO = Path(__file__).resolve().parent.parent
STARTS = ("uniform", 1, 2, 3)


def _setup(args):
    p = load_preset(args.preset)
    p["design_face"] = args.face
    chip = chip_from_preset(p)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    return p, chip, qp_from_preset(p), out


def _fit(chip, qp, d, out, workers):
    """The surrogate fit from out, else from the repository's examples/, else trained and saved in out."""
    name = f"surrogate_d{d}.json"
    path = next((f for f in (out / name, REPO / "examples" / name) if f.exists()), out / name)
    if not path.exists():
        print(f"no surrogate fit for distance {d}: training one on Protocol II runs, saved to {path}", flush=True)
    return load_or_fit(chip, qp, d, path, workers=workers)


def forward(args):
    p, chip, qp, out = _setup(args)
    if args.map:
        phi, name = np.loadtxt(args.map, delimiter=",", ndmin=2), f"the map {args.map}"
    else:
        check_budget(args.budget, ~chip.keepout[args.face], p["phi_max"])
        phi, name = uniform_map(chip, args.budget), f"uniform copper over {args.budget * 100:g} % of the die"
    if args.at:
        xy = np.array(args.at, float) * 1e-3
        if not (0 < xy[0] < chip.Lx and 0 < xy[1] < chip.Ly):
            raise ValueError(f"--at must lie inside the {chip.Lx * 1e3:g} x {chip.Ly * 1e3:g} mm die")
    else:  # the centre of the cell that holds the die centre (the die centre is a cell corner)
        xy = cell_centres(chip.nx, chip.ny, chip.h)[cell_of(chip, [[chip.Lx / 2, chip.Ly / 2]])[0]]
    params = _fit(chip, qp, p["d_code"], out, args.workers)
    where = f"impact at ({xy[0] * 1e3:.2f}, {xy[1] * 1e3:.2f}) mm, {args.rounds} rounds"
    print(f"p_imp {surrogate_at(chip, qp, phi, [xy], params, args.rounds)[0]:.4f} (surrogate; {name}; {where})", flush=True)
    if args.shots:
        r = next(r for r in evaluate(p, {name: phi}, [xy], args.shots, args.workers, window=(args.rounds, False))
                 if r["kind"] == "impact")
        print(f"p_imp {r['p_imp']:.4f} (Protocol I, {args.shots} shots per basis; 95 % interval "
              f"{r['p_imp_low']:.4f} to {r['p_imp_high']:.4f})")
    m = impact_maps(chip, qp, phi, xy, args.rounds * p["t_c"])
    for key in m:
        np.savetxt(out / f"{key}.csv", m[key], delimiter=",", fmt="%.6g")
    plots.save(lambda th: plots.maps_figure([("", m["dose"])], chip, "Fraction of the phonon energy", th,
                                            "Phonon dose an electrode in each cell would absorb", log=True, mark=xy, ncols=1),
               out, "dose")
    plots.save(lambda th: plots.maps_figure([("", m["peak_x"])], chip, "Peak x_qp", th,
                                            "Peak quasiparticle density", log=True, mark=xy, ncols=1), out, "peak_x")
    plots.save(lambda th: plots.maps_figure([("", m["poisoned"] * 1e6)], chip, "Time with T1 below 10 us (us)", th,
                                            "Poisoned footprint", mark=xy, ncols=1), out, "footprint")
    print(f"wrote dose, peak_x and poisoned (s) maps as CSV and PNG to {out}")


def optimise_cmd(args):
    p, chip, qp, out = _setup(args)
    check_budget(args.budget, ~chip.keepout[args.face], p["phi_max"])
    params = _fit(chip, qp, p["d_code"], out, args.workers) if args.objective == "logical" else None
    n = len(STARTS)
    with ProcessPoolExecutor(max_workers=min(n, args.workers or os.cpu_count())) as pool:
        res = list(pool.map(_optimise, [chip] * n, [qp] * n, [args.budget] * n, [args.objective] * n, STARTS,
                            [params] * n, [args.rounds] * n, [300] * n))
    J = [history[-1] for _, history in res]
    phi = res[int(np.argmin(J))][0]
    for start, (_, history) in zip(STARTS, res):
        print(f"start {start}: J {history[0]:.6g} -> {history[-1]:.6g} after {len(history) - 1} iterations")
    stem = f"{args.objective}_{args.budget:g}"
    np.savetxt(out / f"coverage_{stem}.csv", phi, delimiter=",", fmt="%.6g")
    islands = dither(phi, chip, p["island_pitch"], p["island_side"], p["phi_max"])
    write_islands_csv(out / f"islands_{stem}.csv", islands)
    title = f"Copper map optimised for {args.objective} failure" if args.objective == "logical" else "Copper map optimised for absorbed energy"
    plots.save(lambda th: plots.maps_figure([(f"{args.budget * 100:g} % of the die", phi)], chip, "Copper coverage", th,
                                            title, vmax=p["phi_max"], ncols=1), out, f"coverage_{stem}")
    print(f"best J {min(J):.6g}, spread over the {n} starts {max(J) - min(J):.3g}; wrote coverage_{stem}.csv and .png "
          f"and islands_{stem}.csv ({len(islands)} islands) to {out}")


def compare_cmd(args):
    s = compare(args.preset, budgets=tuple(args.budget), out=args.out, shots=args.shots, side_shots=args.side_shots,
                n_impacts=args.impacts, workers=args.workers, face=args.face)
    print(json.dumps({k: s[k] for k in ("window", "acceptance", "best")}, indent=1, default=float))
    print(f"runtime {s['runtime_s'] / 60:.1f} min; tables and figures in {args.out}")


def _scripts(names):
    folder = REPO / "validation"
    if not folder.is_dir():
        raise ValueError(f"{folder} not found: mc and validate run from a checkout of the repository")
    for name in names:
        print(f"running validation/{name}", flush=True)
        subprocess.run([sys.executable, str(folder / name)], cwd=REPO, check=True)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="phonontrap", description="Copper phonon-trap layouts scored by surface-code logical failure.")
    sub = ap.add_subparsers(dest="command", required=True)

    def command(name, help_text, out="out"):
        c = sub.add_parser(name, help=help_text)
        c.add_argument("--preset", default="baity2026", help="preset name or JSON path (default baity2026)")
        c.add_argument("--face", choices=("back", "top"), default="back", help="face that carries the copper")
        c.add_argument("--workers", type=int, help="processes for Stim and the optimiser (default: all cores)")
        c.add_argument("--out", default=out, help=f"output folder (default {out})")
        return c

    c = command("forward", "dose, x_qp and footprint maps and p_imp for one layout and impact")
    c.add_argument("--budget", type=float, default=0.1, help="uniform copper area as a share of the die (default 0.1)")
    c.add_argument("--map", help="coverage map CSV (ny rows, nx columns) instead of uniform copper")
    c.add_argument("--at", type=float, nargs=2, metavar=("X_MM", "Y_MM"), help="impact position (default: die centre)")
    c.add_argument("--rounds", type=int, default=300, help="rounds in the window (default 300)")
    c.add_argument("--shots", type=int, default=0, help="also decode with Stim, this many shots per basis")
    c.set_defaults(run=forward)
    c = command("optimise", "copper map for one budget: coverage CSV and PNG, island CSV")
    c.add_argument("--budget", type=float, default=0.1, help="copper area as a share of the die (default 0.1)")
    c.add_argument("--objective", choices=("logical", "energy"), default="logical")
    c.add_argument("--rounds", type=int, default=300, help="rounds in the surrogate's window (default 300)")
    c.set_defaults(run=optimise_cmd)
    c = command("compare", "the layout comparison behind the README's tables and figures", out="examples")
    c.add_argument("--budget", type=float, nargs="+", default=[0.05, 0.10, 0.20, 0.32])
    c.add_argument("--impacts", type=int, default=64, help="Sobol impact points (default 64)")
    c.add_argument("--shots", type=int, default=1000, help="shots per basis and impact, main study (default 1000)")
    c.add_argument("--side-shots", type=int, default=500, help="shots per basis and impact, side studies (default 500)")
    c.set_defaults(run=compare_cmd)
    sub.add_parser("mc", help="the Monte Carlo check of the phonon model (validation/mc_check.py)").set_defaults(
        run=lambda args: _scripts(["mc_check.py"]))
    sub.add_parser("validate", help="the published-data checks V0 to V5").set_defaults(
        run=lambda args: _scripts(sorted(f.name for f in (REPO / "validation").glob("v[0-9]_*.py"))))
    args = ap.parse_args(argv)
    try:
        args.run(args)
    except (ValueError, OSError, subprocess.CalledProcessError) as err:
        sys.exit(f"phonontrap {args.command}: {err}")


if __name__ == "__main__":
    main()
