"""Rotated surface-code memory circuits with per-qubit Pauli noise, decoded by PyMatching.

Stim's generated circuits are built with three sentinel noise strengths, which mark where each
kind of noise sits; noisy_circuit swaps them for the per-qubit, per-round channels.
"""
from functools import lru_cache

import numpy as np
import pymatching
import stim

A, B, C = 0.0123, 0.0345, 0.0234  # round-start data noise, after-Clifford noise, before-measurement flip
SAMPLE_CHUNK = 4096  # shots per sampling call: the detector array is shots x detectors bytes


@lru_cache(maxsize=None)
def _template(d, basis, rounds):
    return stim.Circuit.generated(f"surface_code:rotated_memory_{basis}", distance=d, rounds=rounds,
                                  before_round_data_depolarization=A, after_clifford_depolarization=B,
                                  before_measure_flip_probability=C).flattened()


def qubit_types(d):
    """Stim qubit id -> "data", "X" or "Z" (measure-qubit type), in sorted id order."""
    c = _template(d, "z", 1)
    xs = {t.value for inst in c if inst.name == "H" for t in inst.targets_copy()}
    return {q: "data" if x % 2 == 1 and y % 2 == 1 else ("X" if q in xs else "Z")
            for q, (x, y) in sorted(c.get_final_qubit_coordinates().items())}


def _sentinel(args):
    for s in (A, B, C):
        if len(args) == 1 and abs(args[0] - s) < 1e-12:
            return s
    return None


def _pauli(lines, q, p):
    if p[0] + p[1] + p[2] > 0:
        lines.append(f"PAULI_CHANNEL_1({float(p[0])!r}, {float(p[1])!r}, {float(p[2])!r}) {q}")


def _flip(lines, name, q, p):
    if p > 0:
        lines.append(f"{name}({min(float(p), 1.0)!r}) {q}")


def noisy_circuit(d, basis, rates, mode="round"):
    """Memory circuit in basis "z" or "x" with R = rates' first dimension rounds. Mode "round" reads
    rates["round"] (R, n_qubits, 3) of (P_X, P_Y, P_Z) per round and qubit (docs/theory.md Section 7); mode
    "gate" reads rates["H"], ["CX"], ["M"] as channels for those operations (Section 6, used by V5). The
    circuit is written as text and parsed once, because Stim's append slows down as a circuit grows."""
    keys = {"round": ("round",), "gate": ("H", "CX", "M")}[mode]
    types = qubit_types(d)
    R = rates[keys[0]].shape[0]
    for k in keys:
        if rates[k].shape != (R, len(types), 3):
            raise ValueError(f"rates[{k!r}] must have shape ({R}, {len(types)}, 3)")
    pos = {q: i for i, q in enumerate(types)}
    insts = list(_template(d, basis, R))
    out, k = [], 0  # text lines; k: the current round, counted by measure-qubit readouts
    for i, inst in enumerate(insts):
        tag = _sentinel(inst.gate_args_copy())
        if tag is None:
            out.append(str(inst))
            k += inst.name == "MR"
            continue
        qs = [t.value for t in inst.targets_copy()]
        r = min(k, R - 1)
        before_mr = i + 1 < len(insts) and insts[i + 1].name == "MR"
        if mode == "round":
            if tag == A:
                for q in qs:
                    _pauli(out, q, rates["round"][r, pos[q]])
            elif tag == C and before_mr:  # an X-type ancilla's final H swaps X and Z
                for q in qs:
                    px, py, pz = rates["round"][r, pos[q]]
                    _flip(out, "X_ERROR", q, (pz if types[q] == "X" else px) + py)
            # the after-Clifford noise and the final data measurement get nothing in this mode
        elif tag == B:
            key = "H" if inst.name == "DEPOLARIZE1" else "CX"
            for q in qs:
                _pauli(out, q, rates[key][r, pos[q]])
        elif tag == C:
            for q in qs:
                px, py, pz = rates["M"][r, pos[q]]
                _flip(out, inst.name, q, (pz if inst.name == "Z_ERROR" else px) + py)
        # gate mode has no idle noise, so the round-start sentinel A is dropped
    return stim.Circuit("\n".join(out))


def failures(circuit, shots, seed):
    """Shots whose decoded logical observable is wrong, sampled SAMPLE_CHUNK shots at a time."""
    sampler = circuit.compile_detector_sampler(seed=seed)
    dem = circuit.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True)
    matching = pymatching.Matching.from_detector_error_model(dem) if dem.num_errors else None
    k = 0
    for start in range(0, shots, SAMPLE_CHUNK):
        dets, obs = sampler.sample(min(SAMPLE_CHUNK, shots - start), separate_observables=True)
        wrong = obs if matching is None else matching.decode_batch(dets) != obs
        k += int(np.any(wrong, axis=1).sum())
    return k


def wilson(k, n, z=1.959964):
    """Failure fraction and its Wilson score interval."""
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, centre - half), min(1.0, centre + half)


def protocol1(d, rates, shots, seed, mode="round"):
    """Linked memory experiment in both bases with the same rates; P_L = 1 - (1 - P_Z)(1 - P_X).
    The Z memory samples with seed, the X memory with seed + 1."""
    k = {b: failures(noisy_circuit(d, b, rates, mode), shots, seed + i) for i, b in enumerate("zx")}
    pz, px = k["z"] / shots, k["x"] / shots
    return {"shots": shots, "k_z": k["z"], "k_x": k["x"], "pl_z": pz, "pl_x": px, "pl": 1 - (1 - pz) * (1 - px)}


def protocol2_eps(d, basis, round_rates, shots, seed, mode="round"):
    """Error rate of one noisy round between two noiseless ones (Protocol II, docs/theory.md Section 7)."""
    src = {"round": round_rates} if mode == "round" else round_rates
    n = len(qubit_types(d))
    rates = {}
    for key, r in src.items():
        rates[key] = np.zeros((3, n, 3))
        rates[key][1] = r
    k = failures(noisy_circuit(d, basis, rates, mode), shots, seed)
    return k / shots, k


def compose_eq6(eps):
    """Logical failure after each round from independent per-round rates (Baity Eq. 6)."""
    return 0.5 * (1 - np.cumprod(1 - 2 * np.asarray(eps, float)))


def p_imp(pl_burst, pl_base):
    """Probability that the impact itself flips the logical qubit."""
    return (pl_burst - pl_base) / (1 - 2 * pl_base)


def zeta_c(pl_mu, pl_base):
    """Mean excess logical failure over impacts (Baity Eq. 7)."""
    return np.mean(np.asarray(pl_mu, float) - pl_base)


def bootstrap_ci(values, n=2000, seed=0):
    """Mean and its 95 % percentile bootstrap interval."""
    v = np.asarray(values, float)
    means = v[np.random.default_rng(seed).integers(len(v), size=(n, len(v)))].mean(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return v.mean(), lo, hi


def paired_ratio_ci(a, b, n=2000, seed=0):
    """mean(a) / mean(b) and its 95 % interval, resampling impact indices for both together."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    idx = np.random.default_rng(seed).integers(len(a), size=(n, len(a)))
    lo, hi = np.percentile(a[idx].mean(1) / b[idx].mean(1), [2.5, 97.5])
    return a.mean() / b.mean(), lo, hi
