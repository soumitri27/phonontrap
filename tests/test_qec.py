import numpy as np
import pymatching
import pytest
import stim

from phonontrap import qec
from phonontrap.presets import load_preset
from phonontrap.qec import (bootstrap_ci, compose_eq6, failures, noisy_circuit, p_imp, paired_ratio_ci,
                            protocol1, protocol2_eps, qubit_types, wilson, zeta_c)
from phonontrap.qp import qp_from_preset, round_pauli

SENTINELS = (0.0123, 0.0345, 0.0234)
GATE_KEYS = ("H", "CX", "M")


def zero_rates(d, R, keys=("round",)):
    return {k: np.zeros((R, len(qubit_types(d)), 3)) for k in keys}


def pos(d, q):
    return sorted(qubit_types(d)).index(q)


def fired(circuit):
    dets, obs = circuit.compile_detector_sampler(seed=0).sample(1, separate_observables=True)
    coords = circuit.get_detector_coordinates()
    return {tuple(round(v) for v in coords[i]) for i in np.flatnonzero(dets[0])}, bool(obs[0, 0])


def no_sentinels(circuit):
    return not any(abs(a - s) < 1e-12 for inst in circuit for a in inst.gate_args_copy() for s in SENTINELS)


def test_qubit_types_d3():
    t = qubit_types(3)
    assert len(t) == 17 and sorted(q for q, k in t.items() if k == "X") == [2, 11, 16, 25]
    assert sum(k == "data" for k in t.values()) == 9 and sum(k == "Z" for k in t.values()) == 4


@pytest.mark.parametrize("basis", ["z", "x"])
def test_noiseless_no_events(basis):
    c = noisy_circuit(3, basis, zero_rates(3, 3))
    assert no_sentinels(c)
    dets, obs = c.compile_detector_sampler(seed=1).sample(1000, separate_observables=True)
    assert not dets.any() and not obs.any()
    assert failures(c, 100, seed=1) == 0  # no error mechanisms at all


def test_forced_data_flip():
    r = zero_rates(3, 3)
    r["round"][1, pos(3, 1)] = (1, 0, 0)
    assert fired(noisy_circuit(3, "z", r)) == ({(2, 2, 1)}, True)


def test_forced_measure_flip():
    r = zero_rates(3, 3)
    r["round"][1, pos(3, 9)] = (1, 0, 0)
    assert fired(noisy_circuit(3, "z", r)) == ({(2, 2, 1), (2, 2, 2)}, False)


def test_x_type_flip_uses_pz():
    r = zero_rates(3, 3)
    r["round"][1, pos(3, 2)] = (0, 0, 1)
    assert fired(noisy_circuit(3, "x", r)) == ({(2, 0, 1), (2, 0, 2)}, False)
    r["round"][1, pos(3, 2)] = (1, 0, 0)  # X alone does not flip an X-type ancilla's result
    assert fired(noisy_circuit(3, "x", r)) == (set(), False)


@pytest.mark.parametrize("basis", ["z", "x"])
def test_gate_mode_no_sentinels(basis):
    c = noisy_circuit(3, basis, zero_rates(3, 3, GATE_KEYS), mode="gate")
    assert no_sentinels(c)
    dets, obs = c.compile_detector_sampler(seed=2).sample(200, separate_observables=True)
    assert not dets.any() and not obs.any()
    r = zero_rates(3, 3, GATE_KEYS)
    for k in GATE_KEYS:
        r[k][:] = 1e-3
    names = [inst.name for inst in noisy_circuit(3, basis, r, mode="gate")]
    assert "PAULI_CHANNEL_1" in names and "DEPOLARIZE1" not in names and "DEPOLARIZE2" not in names


def test_rates_shape_checked():
    r = zero_rates(3, 3)
    r["round"] = r["round"][:, :5]
    with pytest.raises(ValueError):
        noisy_circuit(3, "z", r)


def test_eq6():
    assert compose_eq6(np.array([0.1, 0.2])) == pytest.approx([0.1, 0.26], rel=1e-12)


def test_p_imp():
    assert p_imp(0.3, 0.1) == pytest.approx(0.25, rel=1e-12)
    assert zeta_c(np.array([0.2, 0.3]), 0.1) == pytest.approx(0.15, rel=1e-12)


def test_wilson_zero():
    p, lo, hi = wilson(0, 100)
    assert (p, lo) == (0.0, 0.0) and hi == pytest.approx(0.036994, abs=1e-6)


def test_strong_burst_circuit_builds():
    qp = qp_from_preset(load_preset("baity2026"))
    n = len(qubit_types(3))
    rates = np.stack(round_pauli(np.full((3, n), 1e-2 * 1e-6), qp, 1e-6), axis=-1)
    c = noisy_circuit(3, "z", {"round": rates})
    dem = c.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True)
    assert dem.num_detectors == c.num_detectors
    assert 0 <= failures(c, 500, seed=3) <= 500


def test_protocols_run():
    n = len(qubit_types(3))
    base = np.full((n, 3), 1e-3)
    eps, k = protocol2_eps(3, "z", base, 2000, seed=4)
    assert eps == k / 2000 and 0 <= eps < 0.1
    res = protocol1(3, {"round": np.tile(base, (5, 1, 1))}, 2000, seed=5)
    assert res["pl"] == pytest.approx(1 - (1 - res["pl_z"]) * (1 - res["pl_x"]), rel=1e-12)
    assert res["k_z"] == round(res["pl_z"] * 2000)


def test_bootstrap():
    v = np.random.default_rng(0).normal(1.0, 0.1, 200)
    m, lo, hi = bootstrap_ci(v)
    assert lo < m < hi and m == pytest.approx(v.mean(), rel=1e-12)
    r, lo, hi = paired_ratio_ci(2 * v, v)
    assert (r, lo, hi) == pytest.approx((2.0, 2.0, 2.0), rel=1e-12)


def append_reference(d, basis, rates, mode):
    """The first noisy_circuit, which appended one instruction at a time (slow past a few hundred rounds)."""
    def pauli(out, q, p):
        if p[0] + p[1] + p[2] > 0:
            out.append("PAULI_CHANNEL_1", [q], [float(v) for v in p])

    def flip(out, name, q, p):
        if p > 0:
            out.append(name, [q], [min(float(p), 1.0)])

    keys = {"round": ("round",), "gate": ("H", "CX", "M")}[mode]
    types = qubit_types(d)
    pos_ = {q: i for i, q in enumerate(types)}
    insts = list(qec._template(d, basis, rates[keys[0]].shape[0]))
    out, k, R = stim.Circuit(), 0, rates[keys[0]].shape[0]
    for i, inst in enumerate(insts):
        tag = qec._sentinel(inst.gate_args_copy())
        if tag is None:
            out.append(inst)
            k += inst.name == "MR"
            continue
        qs = [t.value for t in inst.targets_copy()]
        r = min(k, R - 1)
        before_mr = i + 1 < len(insts) and insts[i + 1].name == "MR"
        if mode == "round":
            if tag == qec.A:
                for q in qs:
                    pauli(out, q, rates["round"][r, pos_[q]])
            elif tag == qec.C and before_mr:
                for q in qs:
                    px, py, pz = rates["round"][r, pos_[q]]
                    flip(out, "X_ERROR", q, (pz if types[q] == "X" else px) + py)
        elif tag == qec.B:
            key = "H" if inst.name == "DEPOLARIZE1" else "CX"
            for q in qs:
                pauli(out, q, rates[key][r, pos_[q]])
        elif tag == qec.C:
            for q in qs:
                px, py, pz = rates["M"][r, pos_[q]]
                flip(out, inst.name, q, (pz if inst.name == "Z_ERROR" else px) + py)
    return out


@pytest.mark.parametrize("mode", ["round", "gate"])
@pytest.mark.parametrize("basis", ["z", "x"])
def test_text_builder_matches_append(basis, mode):
    keys = ("round",) if mode == "round" else GATE_KEYS
    rng = np.random.default_rng(7)
    rates = {k: rng.uniform(0, 0.01, (4, len(qubit_types(3)), 3)) for k in keys}
    rates[keys[0]][1, :3] = 0  # zero channels are left out
    rates[keys[0]][2] = rates[keys[0]][2, 0]  # equal channels on neighbours fuse into one instruction
    assert noisy_circuit(3, basis, rates, mode) == append_reference(3, basis, rates, mode)


def test_failures_in_chunks(monkeypatch):
    monkeypatch.setattr(qec, "SAMPLE_CHUNK", 100)
    n = len(qubit_types(3))
    assert failures(noisy_circuit(3, "z", zero_rates(3, 3)), 250, seed=1) == 0
    c = noisy_circuit(3, "z", {"round": np.full((5, n, 3), 0.01)})
    sampler = c.compile_detector_sampler(seed=9)
    m = pymatching.Matching.from_detector_error_model(c.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True))
    expected = 0
    for size in (100, 100, 50):
        dets, obs = sampler.sample(size, separate_observables=True)
        expected += int(np.any(m.decode_batch(dets) != obs, axis=1).sum())
    assert failures(c, 250, seed=9) == expected
