import numpy as np
import pytest

from phonontrap.geometry import chip_from_preset
from phonontrap.islands import dither, rasterise, write_islands_csv
from phonontrap.optimise import families
from phonontrap.presets import load_preset

P = load_preset("baity2026")
BACK = chip_from_preset(P)
TOP = chip_from_preset(P, face="top")
SIDE, PITCH = 200e-6, 250e-6


def cases():
    yield BACK, np.full((BACK.ny, BACK.nx), 0.1)
    yield BACK, np.full((BACK.ny, BACK.nx), 0.64)  # every site an island
    yield BACK, next(phi for name, prm, phi in families(BACK, 0.1, 0.64) if name == "disc")
    yield TOP, next(phi for name, prm, phi in families(TOP, 0.05, 0.64) if name == "band")


CASES = list(cases())


@pytest.mark.parametrize("k", range(4))
def test_dither_area(k):
    chip, phi = CASES[k]
    islands = dither(phi, chip)
    target = phi.sum() * chip.h**2
    assert abs(len(islands) * SIDE**2 - target) <= max(0.01 * target, SIDE**2)
    assert rasterise(islands, chip).sum() * chip.h**2 == pytest.approx(len(islands) * SIDE**2, rel=1e-12)


def test_dither_lattice(tmp_path):
    chip, phi = CASES[3]
    islands = dither(phi, chip)
    centre = (islands[:, :2] + islands[:, 2:]) / 2
    assert np.allclose(centre / PITCH - 0.5, np.round(centre / PITCH - 0.5), atol=1e-9)
    assert np.allclose(islands[:, 2:] - islands[:, :2], SIDE, rtol=1e-9)
    assert not rasterise(islands, chip)[chip.keepout["top"]].any()
    write_islands_csv(tmp_path / "islands.csv", islands)
    back = np.loadtxt(tmp_path / "islands.csv", delimiter=",", skiprows=1)
    assert np.allclose(back, islands * 1e6, atol=1e-3)  # micrometres


def test_dither_rejects_mismatched_islands():
    with pytest.raises(ValueError):
        dither(np.full((BACK.ny, BACK.nx), 0.1), BACK, side=150e-6)  # (150 / 250)^2 is not phi_max
