import json

import numpy as np
import pytest
from scipy.constants import e

from phonontrap.geometry import cell_centres, chip_from_preset
from phonontrap.materials import absorption
from phonontrap.presets import META, load_preset
from phonontrap.qp import qp_from_preset

PRESETS = ["baity2026", "yelton2024", "iaia2022", "bargerbos2023", "phase_limited"]
# Distances (mm) as the papers state them, between points named by qubit index, "centre",
# "injector" or "injector_cu", and the tolerance (mm) the presets' position sources give.
PAPER = {
    "yelton2024": (1e-9, [("centre", 0, np.hypot(0.4, 0.2)), ("centre", 1, np.hypot(3.8, 0.2))]),
    "iaia2022": (0.01, [("injector", 0, 5.934), ("injector", 1, 4.824), ("injector", 2, 3.937),
                        ("injector_cu", 0, 3.976), ("injector_cu", 1, 4.001), ("injector_cu", 2, 4.942),
                        (0, 1, 5.263), (1, 2, 4.512), (0, 2, 2.020)]),
    "bargerbos2023": (0.05, [("injector", 0, 1.8), ("injector", 1, 1.8), ("injector", 2, 4.4), ("injector", 3, 4.4)]),
}


def test_load_preset_si():
    p = load_preset("baity2026")
    assert p["thickness"] == pytest.approx(5.25e-4, rel=1e-12)
    assert p["T1b"] == pytest.approx(1e-4, rel=1e-12)
    assert p["electrode_gap"] == pytest.approx(191e-6 * e, rel=1e-12)
    assert p["r"] == pytest.approx(1e8, rel=1e-12)
    assert p["top_films"][0]["thickness"] == pytest.approx(75e-9, rel=1e-12)
    assert p["d_code"] == 5 and isinstance(p["d_code"], int)
    assert len(p["sources"]) > 30
    assert all(s.strip() for s in p["sources"].values())


def test_extends_overrides_parent(tmp_path):
    child = tmp_path / "child.json"
    child.write_text(json.dumps({"name": "child", "extends": "baity2026",
                                 "s": {"value": 0, "unit": "1/us", "source": "test"}}))
    p = load_preset(str(child))
    assert p["s"] == 0 and p["sources"]["s"] == "test"
    assert p["T1b"] == pytest.approx(1e-4, rel=1e-12)


@pytest.mark.parametrize("entry", [{"value": 1, "unit": "furlong", "source": "x"},
                                   {"value": 1, "unit": "m", "source": " "},
                                   {"value": 1, "unit": "m"}])
def test_bad_entry_rejected(tmp_path, entry):
    f = tmp_path / "bad.json"
    f.write_text(json.dumps({"name": "bad", "x": entry}))
    with pytest.raises(ValueError):
        load_preset(str(f))


@pytest.mark.parametrize("name", PRESETS)
def test_presets_load_all(name):
    p = load_preset(name)
    for k in p:
        if k not in META and k != "sources" and not (isinstance(p[k], list) and not p[k]):  # [] holds no entry
            assert any(s == k or s.startswith(k + ".") for s in p["sources"]), f"{k} has no source"
    chip = chip_from_preset(p)
    qp_from_preset(p)
    el = chip.electrode
    assert absorption(el.material, el.thickness, chip.band_energy, gap=el.gap) > 0  # else every dose is 0
    if "qubits" in p:
        assert chip.qubits == pytest.approx(np.array(p["qubits"]), abs=1e-15)
    if "keepout_radius" in p:
        c = cell_centres(chip.nx, chip.ny, chip.h)
        near = np.min(np.hypot(*(c[:, None] - chip.qubits[None]).transpose(2, 0, 1)), axis=1)
        assert np.array_equal(chip.keepout["top"].ravel(), near <= p["keepout_radius"])
    pts = {"centre": np.array([chip.Lx, chip.Ly]) / 2, **dict(enumerate(chip.qubits))}
    for k in ("injector", "injector_cu"):
        if k in p:
            pts[k] = np.array(p[k])
            assert 0 < pts[k][0] < chip.Lx and 0 < pts[k][1] < chip.Ly
    tol, pairs = PAPER.get(name, (0, []))
    for a, b, dist in pairs:
        assert np.hypot(*(pts[a] - pts[b])) == pytest.approx(dist * 1e-3, abs=tol * 1e-3), (a, b)
