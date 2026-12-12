import numpy as np
import pytest

from phonontrap.geometry import cell_of, chip_from_preset, grid_shape, surface_code_layout
from phonontrap.presets import load_preset

MM = 1e-3


def test_grid_shape_rejects_fraction():
    assert grid_shape(10 * MM, 8 * MM, 100e-6) == (100, 80)
    with pytest.raises(ValueError):
        grid_shape(10 * MM, 10 * MM, 300e-6)


def test_layout_d3():
    p = 1 * MM
    ids, xy = surface_code_layout(3, p, 10 * MM, 10 * MM)
    assert len(ids) == 17 and ids == sorted(ids)
    dist = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
    assert dist[~np.eye(17, dtype=bool)].min() == pytest.approx(p, rel=1e-12)
    centre = (xy.min(0) + xy.max(0)) / 2
    assert centre == pytest.approx([5 * MM, 5 * MM], rel=1e-12)
    assert xy[ids.index(1)] == pytest.approx([5 * MM - 2 * p / np.sqrt(2)] * 2, rel=1e-12)


def test_layout_d5_count():
    ids, xy = surface_code_layout(5, 1 * MM, 10 * MM, 10 * MM)
    assert len(ids) == 49 and xy.shape == (49, 2)


def test_layout_outside_die_raises():
    with pytest.raises(ValueError):
        surface_code_layout(5, 1 * MM, 5 * MM, 5 * MM)


def test_qubits_csv_replaces_layout(tmp_path):
    f = tmp_path / "q.csv"
    f.write_text("stim_id,x_um,y_um\n5,3000,4000\n1,1000,2000\n3,2000,2500\n")
    chip = chip_from_preset(load_preset("baity2026"), qubits_csv=str(f))
    assert chip.qubit_ids == [1, 3, 5]
    assert chip.qubits == pytest.approx(np.array([[1, 2], [2, 2.5], [3, 4]]) * MM, rel=1e-12)


def test_chip_from_preset_baity():
    chip = chip_from_preset(load_preset("baity2026"))
    assert (chip.nx, chip.ny, chip.ncell) == (100, 100, 10000)
    assert chip.top[0].material == "Nb" and np.all(chip.top[0].coverage == 1.0)
    assert chip.back == [] and chip.design_face == "back"
    assert chip.design.material == "Cu" and not chip.design.coverage.any()
    assert chip.electrode.volume == pytest.approx(1e-17, rel=1e-12)
    assert chip.electrode.gap == pytest.approx(191e-6 * 1.602176634e-19, rel=1e-12)
    assert chip.gaps == {"Al": chip.electrode.gap}  # Al films on this chip share the qubits' gap
    assert len(chip.qubit_ids) == 49
    cells = cell_of(chip, chip.qubits)
    assert chip.keepout["top"].ravel()[cells].all() and not chip.keepout["back"].any()
    assert cell_of(chip, [[0.0, 0.0], [10 * MM, 10 * MM], [0.25 * MM, 0.15 * MM]]).tolist() == [0, 9999, 102]


def test_design_in_keepout_rejected(tmp_path):
    p = load_preset("baity2026")
    k = np.zeros((100, 100), int)
    k[0, 0] = 1
    f = tmp_path / "k.csv"
    np.savetxt(f, k, fmt="%d", delimiter=",")
    phi = np.full((100, 100), 0.1)
    with pytest.raises(ValueError):
        chip_from_preset(p, design=phi, keepout_csv=str(f))
