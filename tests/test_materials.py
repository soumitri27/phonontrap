import pytest
from scipy.constants import e

from phonontrap.materials import absorption, rate

UEV = 1e-6 * e


def test_absorption_values():
    assert absorption("Cu", 200e-9, 360 * UEV) == pytest.approx(0.165905, abs=1e-6)
    assert absorption("Cu", 500e-9, 360 * UEV) == pytest.approx(0.347357, abs=1e-6)
    assert absorption("Al", 100e-9, 2 * 180 * UEV) == pytest.approx(0.293983, abs=1e-6)
    assert absorption("Al", 200e-9, 540 * UEV) == pytest.approx(0.553432, abs=1e-6)
    assert absorption("Nb", 75e-9, 382 * UEV) == 0.0
    assert absorption("Cu", 1.0, 360 * UEV) == pytest.approx(0.736, abs=1e-12)


def test_cu_rate_scales_with_energy():
    assert rate("Cu", 360 * UEV) == pytest.approx(1 / 1.2e-9, rel=1e-12)
    assert rate("Cu", 720 * UEV) == pytest.approx(2 * rate("Cu", 360 * UEV), rel=1e-12)


def test_pair_breaking_threshold():
    assert rate("Al", 359 * UEV) == 0.0
    assert rate("Al", 540 * UEV) == pytest.approx(1.29 / 0.242e-9, rel=1e-12)


def test_gap_override():
    assert rate("Al", 382 * UEV, gap=191 * UEV) == pytest.approx(1 / 0.242e-9, rel=1e-12)
    assert rate("Al", 381 * UEV, gap=191 * UEV) == 0.0


def test_missing_tau0_raises():
    with pytest.raises(ValueError):
        rate("NbTiN", 3001 * UEV)
