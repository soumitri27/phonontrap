import matplotlib.pyplot as plt

from phonontrap import plots


def test_pareto_figure_two_panels():
    # the surrogate's sweep and the decoded means go on separate panels that share one p_imp scale
    pareto_rows = [{"f": f, "J_uniform": 0.7 - f, "J_family": 0.6 - f, "J_optimised": 0.5 - f} for f in (0.05, 0.1, 0.2)]
    names = ["none", "full 0.64"] + [f"{s} {b:g}" for s in ("uniform", "family", "logical") for b in (0.1, 0.2)]
    rows = [{"study": "main", "kind": "mean", "layout": n, "p_imp": 0.5, "p_imp_low": 0.4, "p_imp_high": 0.6} for n in names]
    th = plots.THEMES["light"]
    with plt.rc_context(plots._rc(th)):
        fig = plots.pareto_figure(pareto_rows, rows, [0.1, 0.2], th, "title", "decoded")
    assert len(fig.axes) == 2
    left, right = fig.axes
    assert left.get_shared_y_axes().joined(left, right)
    assert len(left.get_lines()) == 3 and right.get_title("left") == "decoded"
    plt.close(fig)
