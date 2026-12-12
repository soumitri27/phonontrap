import subprocess
import sys


def cli(tmp_path, *args):
    return subprocess.run([sys.executable, "-m", "phonontrap.cli", *args], cwd=tmp_path, capture_output=True, text=True,
                          timeout=600)


def test_cli_forward_runs(tmp_path):
    r = cli(tmp_path, "forward", "--preset", "baity2026", "--budget", "0.1")
    assert r.returncode == 0, r.stderr
    assert "p_imp" in r.stdout
    for name in ("dose.csv", "peak_x.csv", "poisoned.csv", "dose_light.png", "peak_x_dark.png", "footprint_light.png"):
        assert (tmp_path / "out" / name).exists(), name


def test_cli_rejects_bad_input(tmp_path):
    r = cli(tmp_path, "forward", "--budget", "0.9")  # more than phi_max x the allowed area
    assert r.returncode != 0 and "budget" in r.stderr and "Traceback" not in r.stderr
    r = cli(tmp_path, "forward", "--at", "12", "3")
    assert r.returncode != 0 and "inside" in r.stderr
