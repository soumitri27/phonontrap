# phonontrap design

Date: 8 December 2026, written before the code. Choices that no source and no goal fixes are marked "chosen here"; arithmetic or reasoning that no source states is marked "derived".

Sources: the papers named below. The numbers in the parameter table were checked against each paper's arXiv HTML text, equations included. Short names: Iaia is arXiv:2203.06586, Yelton arXiv:2402.15471, Baity arXiv:2602.06202v2, Martinis arXiv:2012.06137, Bargerbos arXiv:2207.12754 and Kurilovich arXiv:2506.18228.

## Intent

A gamma ray or a cosmic-ray muon that hits a qubit chip deposits of order 100 keV in the silicon (Iaia; Yelton). The energy spreads through the substrate as phonons. Phonons with more than twice the aluminium gap break Cooper pairs in the qubits' junction electrodes, and the resulting quasiparticles shorten T1 on many qubits at once. A surface code cannot correct a burst that covers a whole patch. Copper films on the chip absorb those phonons and turn them into heat. With 10 µm copper islands on the back side, the pair-breaking phonon flux at the qubits drops "more than a factor of 20" (Iaia). In Yelton's G4CMP model with that copper, the largest poisoned region is 3 mm, about 14 % of the chip area. On a 40 mm chip, Baity finds 500 nm of copper only 2 % less effective than 13 µm.

Published chip-scale studies compare a few fixed layouts: a full film, a regular island grid, or half of the ground plane (Bargerbos). Hosseinkhani et al. optimised trap positions inside a single transmon (arXiv:1706.09336), not across a chip. No public tool decides where copper should go across a chip when its area is limited, judged by the surface code's logical failure. Baity's conclusion suggests machine-learning optimisation of their metric as a way to search the design space. radchain sweeps grid configurations but does not optimise placement. A June 2026 conference abstract says it studies trap placement but shows no method or code.

phonontrap takes a chip (die, substrate, qubit positions, films) and a copper area budget. It returns the copper coverage map that minimises the expected probability that one impact flips the logical qubit, using exact gradients of a fast surrogate of that probability. The result is checked by a ballistic phonon Monte Carlo, against published numbers, and by full surface-code decoding with Stim and PyMatching.

Phonon transport is solved as diffusion with absorption by finite volumes, and the layout is found by density-based topology optimisation, the method mechanical engineers use for structural layouts; the score is a quantum error-correction metric. The intended users are chip designers comparing trap layouts before tape-out, and students who want to see how a phonon model turns into a logical error rate.

## Goals

1. Phonon model: a 2D, depth-averaged finite-volume model of pair-breaking phonon energy in the substrate. Films on the top and back faces absorb phonons according to coverage maps, the die edges leak a little, and impacts are point sources. It has a steady form (integrated over time) and a time-resolved form.
2. Chain to errors: phonon energy absorbed at each qubit's junction electrode, then quasiparticle density x_qp(t), then T1 decay and frequency-shift phase errors per QEC round, then Pauli error rates per qubit per round.
3. Logical failure: rotated surface-code memory experiments in Stim with those error rates, decoded by PyMatching. The headline metric is the probability that an impact flips the logical qubit, corrected for flips the baseline noise would cause anyway (defined below).
4. Optimiser: a coverage map on one face, an area budget, a density filter, and optimality-criteria updates driven by adjoint gradients of a smooth surrogate of that metric. The gradient is checked against finite differences.
5. Fair comparison at equal copper area: the optimised map against uniform coverage and against the best member of several simple layout families, each family grid-searched. Results come with confidence intervals and a Pareto curve over the budget.
6. Checks: a ballistic Monte Carlo of phonons in the slab, analytic and conservation tests, and the published numbers in the validation table, with pass criteria fixed in this document before anything runs.
7. A command line, presets that name the source of every value, light and dark figures, a README, `docs/theory.md`, and validation scripts that write CSV.

The README answers four questions, whatever the answers turn out to be:

- Q1. With a fixed copper area, how much lower is the impact flip probability for the optimised map than for uniform coverage or the best simple family?
- Q2. Does optimising for logical failure put copper in different places from optimising for the phonon energy that reaches the qubits, and does that difference survive full decoding?
- Q3. How do the answers change with copper thickness, die size and code distance?
- Q4. How much of what remains comes from phonons that reach a qubit on their first flight from the impact? Back-side copper cannot intercept those.

If the optimised map barely beats uniform coverage, the README says so.

## Non-goals

- 3D or anisotropic phonon transport (phonon focusing in silicon), phonon energy spectra, and downconversion cascades inside the silicon. The model carries one phonon band at a chosen energy. The default is 2Δ_Al, the energy that copper downconverts most slowly, because the copper rate grows with phonon frequency.
- Charge transport, Neganov-Trofimov-Luke phonons, and changes in two-level-system defects.
- Quasiparticle diffusion inside the films. Quasiparticles are a lumped ODE per qubit, as in Yelton Eq. 1.
- Decoders that adapt to a burst. The decoder is given the true noise model, which is optimistic, and the README says so.
- GDS export, a GUI, GPU code, machine-learning surrogates and Bayesian search.
- Absolute logical error rates for any named real device.

## Anti-goals

- A README number that the repository's code or a cited source does not produce, or a number taken from a source without checking it against the source's text.
- Tuning any parameter to hit a published number without saying so.
- An optimised map whose advantage comes from model artefacts: checkerboard patterns, features smaller than the island lattice, copper in keep-out regions, or a gain that disappears under the time-resolved model or under full decoding.
- Copying code from radchain (Apache-2.0) or G4CMP (GPL-3.0). Reading their documentation is fine.
- Any result that needs a cluster. Everything runs on a laptop.

## Constraints

- Python 3.11 or later, NumPy, SciPy and Matplotlib. Stim and PyMatching for decoding: the latest PyPI releases on 8 Dec 2026 were Stim 1.16.0 and PyMatching 2.4.0. Exact versions are pinned, and every Stim and PyMatching call is confirmed against the installed packages. pytest for tests. No PyTorch or JAX: the adjoints are written by hand and checked by finite differences.
- MIT licence.
- The name phonontrap was free on PyPI on 8 Dec 2026, and the one GitHub repository with that name is an unrelated music project.
- Laptop runtimes: one optimisation in minutes, the full comparison in about an hour.

## Approaches considered

- A. Own phonon model with adjoint gradients over a coverage map (chosen). It is the only option that decides where the copper goes. It costs the most code, and absolute failure rates inherit the uncertainty of the absorption inputs; comparisons at equal area are less sensitive to those inputs.
- B. The same model searched only over a few layout families, by grid or Bayesian search. Less code, but close to the sweeps Baity and radchain already ran. The families come back here as the baseline the optimiser must beat (Goal 5).
- C. A surrogate fitted to radchain's published runs. It can only tune radchain's grid settings (spacing, coverage, thickness) and never places a trap. It also needs their data download, and most of the result would be theirs.

## The model

### Geometry

- Die: an L_x by L_y rectangle with substrate thickness d. The grid is uniform square cells of side h (default 100 µm; chosen here, to be confirmed by the convergence check).
- Each face (top is the device layer, back is the other side) has a coverage fraction per cell for each film material. Default top: a Nb ground plane plus Al junction electrodes at the qubits. Default back: bare silicon plus the design map.
- Qubits sit at the coordinates of Stim's rotated surface-code layout for code distance d_code, scaled to a nearest-neighbour pitch p (default 1 mm, as Baity) and centred on the die. A CSV of positions can replace them.
- A keep-out mask forces the design map to zero where copper is not allowed. On the back side the default mask is empty; on the top side it holds the circuitry.

### Phonon transport

n(x, y, t) is the pair-breaking phonon energy per unit die area:

```
dn/dt = div(D grad n) - Gamma(x, y) n,      n(x, y, 0) = Q delta(x - x0, y - y0)
die edges:  -D dn/d(normal) = (c_s p_wall / 4) n
```

- D = c_s d (Iaia: boundary-limited diffusion, c_s = 6×10³ m/s, d = 0.525 mm, so D = 3.15 mm²/µs).
- Γ(x, y) = (c_s / 4d) Σ over faces and materials of P_m φ_m(x, y), where φ_m is the coverage fraction and P_m is the probability that a phonon hitting film m is absorbed there. The factor c_s/4d comes from kinetic theory: a phonon gas with volume density n_v and speed c_s strikes unit area of a face at the rate n_v c_s / 4, and the areal density is n_v d (derived). The edge condition uses the same flux with wall loss p_wall (derived).
- Absorption per hit follows Yelton Eqs. 6 and 8: P = p_abs [1 − exp(−4t/λ)] with λ = ν_s / Γ_film(E). Yelton's escape probability is exp(−2l/λ), where l, "the distance the phonon will travel", is twice the film thickness t; the factor 2 in the exponent comes from averaging over incidence angles.
  - Copper: 1/Γ = 1.2 ns for a phonon of energy 2Δ_Al, and the rate is proportional to phonon frequency (Yelton App. B.2, Eq. 13).
  - Superconductors: Γ(E) = (1/τ0)[1 + 0.29(E/Δ − 2)] for E ≥ 2Δ (Yelton App. A.2), and no pair breaking below 2Δ. So a Nb ground plane (2Δ_Nb ≈ 3.1 meV) neither absorbs nor harms a 2Δ_Al phonon; it reflects it.
  - A superconducting trap film counts as a sink only if its own recombination phonons cannot break pairs in the qubits (2Δ_film < 2Δ_qubit; Ti on an Al-junction chip is one example). An Al film that is not part of a qubit counts as a harmless sink, which is optimistic when the qubits' own pads are Al. The default preset avoids that case because its ground plane is Nb.
- Die edges lose p_wall = 2.5 % per hit. This is Yelton's fitted value for wirebonds, GE varnish and diced edges on their devices, so it is device-specific.
- The model needs at least one sink. With no sinks the dose never converges, and the code refuses that input.
- Diffuse flights between two plates include long grazing paths. For Lambertian directions the mean square sideways step per flight diverges logarithmically (derived), so a single D is an approximation whose value depends on the die size and on absorption. The Monte Carlo check measures an effective D for each geometry.

Discretisation: cell-centred finite volumes on a 5-point stencil with Robin edges, giving M dn/dt = −S n + source. M is the diagonal of cell areas, and S = K + M·diag(Γ) + R is symmetric positive definite (K is diffusion, R is the edge loss).

### Impacts

- An impact at (x0, y0) deposits E_dep. The default is 100 keV: Yelton uses 100 keV as "the average characteristic energy deposited from a γ impact", and Iaia says "of order 100 keV". Evaluation sweeps 30 keV to 1 MeV.
- Phonon energy Q = f_ph E_dep with f_ph = 0.9 (Martinis: "greater than 90%" of the energy goes into phonons).
- Impacts are uniform over the die and in depth. Uniform depth is the average over many events: a muon leaves energy along its whole track through the chip, and a gamma ray scatters at a random depth (chosen here). The optimiser uses every cell; evaluation uses 64 points from a 2D Sobol sequence, as Baity did.

### First flight (Q4)

Phonons emitted upward reach the top face before they touch the back face, so back-side copper cannot stop them. For a source spread uniformly over depth and emitting isotropically, the energy per unit top-face area that arrives on the first flight at lateral distance ρ is (Q / 4πd)(1/ρ − 1/√(ρ² + d²)) (derived, by averaging Qz / 4πR³ over the depth z). For a source at one depth z0 below the top face the term is Q z0 / 4πR³ with R² = ρ² + z0²; V3 uses that form. The electrode absorbs it with probability P_Al. No trap map changes this term, so it sets a floor that back-side copper cannot lower. When the impact and the electrode share a cell, the term is averaged over that cell. The Monte Carlo check decides whether diffusion plus this term matches the near field (rule under Validation).

### Quasiparticles

- Qubit j's electrode is Al of thickness t_Al. The presets use Baity's 10 × 10 × 0.1 µm³ patch, or Yelton's 5 × 1 × 0.12 µm³ electrode (Yelton simulates a 10 × 10 µm² patch and scales the quasiparticle count down by the factor of 20). To first order the quasiparticle density does not depend on electrode area, because absorption and volume both grow with area (derived).
- The energy absorbed by electrode j from an impact at x0 is E_j = Q[u_j(x0) + b_j(x0)], where u_j is the diffusive part and b_j the first-flight part.
- Quasiparticles: N_j = η E_j / Δ_Al with η = 0.57 (Martinis: "57% of the phonon energy then breaks Cooper pairs"). The density injected is X_j = N_j / (n_cp V_j).
- Dynamics follow Yelton Eq. 1: dx/dt = −r x² − s x + g(t), with s = 0.05 µs⁻¹ (Baity's nominal value; Yelton's typical fitted value is 5×10⁻² µs⁻¹) and r = 1/(10 ns) (Yelton's fixed value). The sweep goes down to r = 1/(100 ns), the other end of Yelton's quoted range. Baity prints r = 25×10⁻⁶ "µs⁻²" for the equation written in n_qp; multiplied by Baity's n_cp that is about 1/(9 ns) in x_qp units, so the two agree (derived).
- The baseline x_qp is zero: the model computes the excess over a quiet chip.

### Errors per round

- Round time t_c = 1 µs (Baity; Kurilovich).
- T1: 1/T1 = 1/T1^b + (x_qp/π)·√(2ω01Δ_Al/ħ) (Baity Eq. 1; Iaia uses the same relation).
- Frequency shift: δf/f = −a x_qp with a = 0.77 (Kurilovich Eq. 1). Kurilovich computed that value for gap-engineered qubits, so for ordinary qubits it is an order-of-magnitude input. The phase per round is φ = 2π δf t_c, applied as a Z flip with probability sin²(φ/2). For an Al transmon at 5 GHz the T1 term gives at least 10 times more flips than this term while x_qp stays below 10⁻⁵ (derived), so this term matters mainly in the phase-limited preset below.
- Pauli rates use the Pauli-twirled amplitude-damping channel of Baity Eqs. 3 to 5. For an exposure time t: P_X = P_Y = (1 − e^(−t/T1))/4 and P_Z = (1 − e^(−t/T2))/2 − (1 − e^(−t/T1))/4, with 1/T2 = 1/(2T1) + 1/T_φ. T_φ comes from the baseline T1^b = 100 µs and T2^b = 200 µs (Baity Table 1, which makes T_φ infinite). The frequency-shift flip is then combined with P_Z.
- Baseline noise is this decoherence and nothing else. Baity also leaves out noise sources other than radiation, such as electrical noise and TLS. Gate infidelity and readout assignment error are left out as well: their values would have to be invented for a generic chip, and the tool compares layouts on the same chip (chosen here). The README says the baseline is optimistic.
- The channel is applied to every qubit once per round with t = t_c, as if the qubit idled for the whole round, because decoherence acts during idle time as well as during gates (chosen here). Baity instead applies it after each operation for that operation's duration (Table 1: CX 40 ns, H 30 ns, readout 140 ns) and updates T1 and T2 once per 1 µs cycle. The code builds that model too, and V5 uses it, so V5 compares like with like.
- Phase-limited preset: T1 coupling off. In Kurilovich's gap-engineered qubits quasiparticles cannot tunnel, and the preset drops the T1 bursts of about 10 µs that they still see. Settings: s = 0, decay by recombination only (Kurilovich Eq. 2), r = 1/(88 ns), a = 0.77, f_q = 6.2 GHz (inside their 5.9 to 6.5 GHz; chosen here). The objective has to cover phase errors as well as T1 bursts. The frequency-shift term covers that everywhere, and this preset is the case where phase errors dominate.

### Logical failure

- Code: rotated surface-code memory experiments in both bases, from Stim's built-in generator, without noise. Error rates are then inserted per qubit and per round. The logical failure combines the bases as P_L = 1 − (1 − P_Z-memory)(1 − P_X-memory), which treats them as independent (chosen here).
- Main results use code distance 5 (49 qubits) on Baity's 10 mm die at 1 mm pitch. Distance 3 (17 qubits) is used for the Baity comparison. The impact lands after the first round, as in Baity. The window R covers the burst: the default is 300 rounds, extended until the excess error per round drops below 1 % of baseline.
- Decoding: PyMatching on the detector error model of the noisy circuit.
- Impact flip probability: p_imp(x0) = [P_L(burst) − P_L(baseline)] / [1 − 2 P_L(baseline)]. This is the chance the impact flips the logical qubit, after removing flips the baseline would have caused, assuming the two are independent. The window is chosen so that P_L(baseline) stays at or below 0.25, which keeps the correction well conditioned (chosen here). If covering a burst at distance 5 needs more rounds than that allows, the distance stays and the README reports the wider interval. Each estimate gets a Wilson 95 % interval; the mean over impacts gets a bootstrap interval.
- Two decoding protocols, following Baity Sec. III. Protocol I is the full linked memory experiment, and the headline numbers use it. Protocol II gives each round an error rate ε_i measured from an isolated single round (noiseless start, one noisy round, one noiseless round) and composes them by Baity Eq. 6: P_L = ½[1 − Π(1 − 2ε_i)]. Protocol II is cheap, and the surrogate is built on it.

### Fast surrogate for the optimiser

The optimiser does not run Stim. It uses two simplifications, and both are tested against the full chain later.

1. Instant injection. All quasiparticles from an impact arrive at t = 0, so X_j(x0) comes from the steady solve and the time course follows in closed form: x(t) = sX e^(−st) / [s + rX(1 − e^(−st))] (derived; it solves the ODE with g = 0). The total quasiparticle number is exact; only the spread of arrival times is lost. This holds when the phonon lifetime is much shorter than 1/s = 20 µs. With 10 µm copper at 64 % back coverage the lifetime is about 0.74 µs (derived); with little copper it is longer.
2. Per-round logical error from a fitted function. ε_k = F(per-qubit flip probabilities in round k), composed over rounds by Baity Eq. 6, once per basis. The starting form of F is A(M_m(q)/p_th)^((d_code+1)/2), smoothly capped at ½, where M_m is the power mean of exponent m. A, p_th and m are fitted to Protocol II Stim runs on burst-shaped error maps: Gaussian bumps with random centre, width and height. The form of F may change if the acceptance test below fails.

Acceptance test for the surrogate: across the evaluated layouts and impacts, the Spearman rank correlation between the surrogate's p_imp and the Protocol I p_imp is at least 0.9, and at every budget the surrogate and Stim pick the same best layout. If either fails, F is improved first. If that is not enough, instant injection inside the optimiser is replaced with the time-resolved model, using a backward-Euler adjoint. Either change is reported.

Reciprocity: because S is symmetric, the dose at qubit j from an impact in any cell is u_j = S⁻¹ γ_j, where γ_j holds qubit j's absorption. So one solve per qubit covers every impact position (derived). The same holds in time: the backward-Euler step (M + Δt S)⁻¹M is self-adjoint in the M-weighted inner product, so one time-stepped run per qubit gives the time-resolved dose for every impact position (derived).

### Optimisation

- Design variable: ρ per cell on the chosen face (back by default), inside the allowed region. The headline results use the back face, where Iaia, Yelton and Baity put their copper. A top-face map can be run with a keep-out mask for the circuitry, but it is not part of the headline, so the README states Q4 as a limit of back-side copper (chosen here). The coverage is φ = φ_max · filter(ρ). The filter is a linear density filter of radius 250 µm, one island pitch (chosen here). φ_max = 0.64 by default: Iaia's islands are (200 µm)², cut apart "to suppress damping from coupling to the transmission line mode formed by a continuous metal layer on the back side", and Yelton's 50 µm spacing gives their stated ~64 % coverage.
- Objective J(ρ): the surrogate p_imp averaged over impact cells (area-weighted) and over the energy list (default 100 keV only). Impacts may be subsampled and rounds binned, provided J changes by less than 1 % against the full sum, checked once. For Q2 a second objective J_E is the mean phonon energy absorbed by all qubits, which is linear in the doses.
- Constraint: the copper area equals f times the die area, Σ φ_c A_c = f A_die over the allowed cells, so a budget means the same on any face and mask; with the default empty back-side mask it is the mean coverage. f can be at most φ_max times the allowed fraction of the die (chosen here). The budget is a user input. Iaia give a reason for cutting the copper into islands but none for using less of it, so the main output is the Pareto curve: how much copper, and where, buys how much protection.
- Gradient, by the adjoint method: λ_j = S⁻¹(∂J/∂u_j), and ∂J/∂φ_c = −(c_s/4d) P_trap M_c Σ_j λ_j[c] u_j[c], then chained through the filter (derived). Each iteration costs one sparse LU factorisation and two solves per qubit.
- Update: optimality criteria with bisection on the multiplier of the area constraint, move limit 0.2 and damping 0.5 (chosen here). Adding absorbing film anywhere lowers every entry of S⁻¹, because S is an M-matrix, so the dose objective falls monotonically as copper is added; the surrogate F is monotone by construction (derived). The optimality-criteria update is built for this monotone, single-constraint case. It stops when the largest change is below 1e-3, or after 300 iterations.
- Starts: uniform coverage f, plus three random starts. The spread of their results is reported.
- From map to hardware: the coverage map becomes islands on the 250 µm lattice (each island present or absent) by error-diffusion dithering of φ/φ_max. The output is a CSV of rectangles and an image (chosen here). The Monte Carlo check confirms the dithered islands act like their coverage map.

### Baselines at equal area

- Uniform coverage f.
- Simple families with one or two parameters each: a centred square under the code patch; a disc around each qubit; a ring around each qubit (inner and outer radius); a band along the die edge; stripes between qubit rows. Each family is grid-searched with the surrogate. The best member at each budget is evaluated with Stim, and the optimised map must beat it.

### Evaluation (independent of the surrogate)

- Time-resolved phonons by backward Euler, with geometric time steps from 0.01 µs to 1 µs (chosen here, settled by the convergence check). One run per qubit gives the dose rate for every impact. The quasiparticle ODE is then integrated for each qubit and impact with that generation rate, followed by error rates per round and Protocol I decoding at the 64 Sobol impacts.
- Layouts compared: no copper; uniform; the best family member; optimised for logical failure; optimised for energy. Budgets of 5, 10, 20 and 32 % of the die area plus the full islands at 64 % (chosen here), with a Pareto sweep from the surrogate. On the default back face every layout at 64 % is the same full island grid, so that budget is the reference point, not a comparison. Q1 is answered at each of the four budgets in one table, and the README quotes the range across them, never the best budget alone (chosen here).
- Reported: p_imp per layout with intervals, the paired ratio of optimised to best family with a bootstrap interval, and maps of footprint and peak x_qp.

## Validation

### Internal checks (tests)

| Check | Pass |
|---|---|
| Uniform Γ on a large die against (Q/2πD)·K0(r/L), L = √(D/Γ) | within 1 % for 3h < r < 0.3 × die size |
| Energy balance, steady | absorbed in all sinks plus edge loss equals Q to 1e-9 relative |
| Reciprocity | dose at qubit j from an impact at i equals the reverse, to 1e-10 |
| Grid convergence at h, h/2, h/4 | qubit doses change by less than 1 % between the two finest |
| Time-resolved against steady | time integral of each qubit's dose rate equals the steady dose to 1e-6 |
| Quasiparticle ODE | closed form against a numerical solution |
| Adjoint gradient | matches central finite differences on 20 random cells to 1e-6 relative |
| Stim noise insertion | a noiseless circuit gives no detection events; one inserted flip lights up the expected detectors |

### Ballistic Monte Carlo of the slab (validation script)

Phonons fly straight at c_s between the faces. At every face and edge they are re-emitted in a Lambertian direction (Yelton: "we simulate only diffuse reflection at all boundaries"). Each hit is absorbed with probability P_m, using either explicit islands or the coverage fraction. Edges lose 2.5 % per hit, and the source is isotropic at a random depth. The Monte Carlo is compared with the diffusion model on time-integrated qubit dose and arrival times in four cases: no copper; uniform 64 % (homogenised, and as explicit 200 µm islands on a 250 µm lattice); one dithered island layout; and one optimised map. The script reports the fitted effective D, the dose error against distance, and whether the islands match their homogenised coverage.

Decision rule, fixed now: if the diffusion model's dose at qubits more than 1 mm from the impact differs from the Monte Carlo by more than 20 %, the model switches to the Monte Carlo's effective D. If the near-field dose (within 1 mm) is off by more than a factor of 2 with the first-flight term included, a near-field kernel tabulated from the Monte Carlo is used. The README reports any gap that remains.

### Published numbers (pass criteria fixed before running)

| # | Check | Source and published value | Pass |
|---|---|---|---|
| V0 | Phonon lifetime with no copper on Iaia's chip (8 mm, 525 µm), edge loss only | Iaia: a recovery of "~60 µs" that the paper ties to phonons leaving the substrate. A uniform fill gives 1/(c_s p_wall / L) ≈ 53 µs (derived) | model lifetime within a factor 2 of 60 µs |
| V1 | Pair-breaking phonon dose at qubits 4 to 6 mm from an injector, no copper against 10 µm copper islands (64 %), Iaia geometry | Iaia: "more than a factor of 20" | model ratio at least 20 |
| V2 | Poisoned footprint along y = 0 after a 100 keV gamma at chip centre, with T1^qp below 10 µs at ω01/2π = 5 GHz | Yelton: with 10 µm copper or 2 µm Ti, at most 3 mm (about 14 % of the chip), gone within 100 µs; with no back-side metal it fills the chip and recovers after ~150 µs | 10 µm copper: largest footprint 1.5 to 6 mm, gone between 50 and 200 µs. No metal: covers at least 90 % of the line, recovers between 75 and 300 µs |
| V3 | Peak x_qp directly above a 100 keV gamma impact, no back-side metal | Yelton: 6×10⁻⁴ | within a factor 3 |
| V4 | Added loss on the NbTiN side over the Al side at equal distance from the injector, Bargerbos geometry (6 mm die, 200 nm Al on half the ground plane), band energy 2Δ_nw with Δ_nw = 270 µeV | Bargerbos: "a factor of 2-5", called a lower bound | ratio at least 2 for both the near and the far pair |
| V5 | Fraction of the burst penalty removed by full back-side copper of 200 nm, 500 nm and 13 µm: 40 mm die, 4 mm pitch, distance 3, 64 Sobol impacts, Baity's ζ_c by Protocol II | Baity: 0.90, 0.96, 0.98 | order 13 µm ≥ 500 nm ≥ 200 nm, each within ±0.10 |

Notes on the table:

- V2 may fail. A rough estimate from the model's own equations puts the 10 µm copper footprint near 7 mm (derived). The criteria stay as written; if V2 fails, the README reports it, with the single phonon band and the diffusion approximation as candidate causes.
- How V0 and V2 are measured (chosen here). V0 is the decay time of the model's ΔΓ1 at Iaia's qubits after the arrival peak, from a straight-line fit to log ΔΓ1 between the points where it has fallen to 1/e and 1/e³ of its peak. Iaia attribute their ~60 µs to phonons leaving the chip. While recombination is negligible, x_qp decays at the slower of its own rate s (1/s = 20 µs) and the phonon decay rate, so at late times it follows the phonons (derived). The slowest eigenvalue of the phonon operator is reported beside the fit. V2 uses one forward solve from the impact, which gives the field everywhere: a virtual electrode of the preset's geometry at each cell centre on y = 0 gives x_qp(x, t), and a cell counts as poisoned while T1^qp = π / [x_qp √(2ω01Δ/ħ)] is below 10 µs. The footprint at time t is the longest run of poisoned cells. The largest footprint is its maximum over time, and the footprint is gone after the last time any cell on the line is poisoned.
- V3 is in the near field, where the diffusion model is weakest, so it tests the first-flight term. Yelton's text puts the impact at the centre of the chip but gives no depth, so V3 uses a point source at mid-depth and reports how the peak moves with the source at a quarter and three quarters of the depth.
- V5: Baity prints Eq. 13 as [ζ_c(t) − ζ_c(0)]/ζ_c(0), which is negative when copper helps, yet the reported values are positive. The comparison uses magnitudes. Baity does not state the muon's deposited energy. The script assumes 200 keV, roughly what a minimum-ionising muon leaves in 525 µm of silicon (to be checked against the PDG table during the build), and also reports 100 and 400 keV. V5 runs Baity's per-operation noise model and leaves out the frequency-shift term, which Baity does not have, so only the phonon and quasiparticle parts differ.
- Positions that the papers show only in figures (Iaia's injector and qubits; Bargerbos' injector, qubits and the Al region) are read from the figures with an uncertainty recorded in the preset.
- If a check fails, the README reports the gap and its likely cause. Nothing is tuned silently.

## Parameters

| Parameter | Default | Source |
|---|---|---|
| Substrate thickness | 0.525 mm | Iaia, Yelton, Baity and Bargerbos all use 525 µm |
| Phonon speed in Si, c_s | 6×10³ m/s | Iaia |
| Lateral diffusivity | D = c_s d | Iaia; may be replaced by the Monte Carlo's effective D (rule above) |
| Edge loss per hit | 2.5 % | Yelton App. D.1, a fit to their devices |
| Film entry probability p_abs | Al 0.795, Nb 0.745, Ti 0.792, Cu 0.736 | Yelton Table 1 |
| Film sound speed ν_s | Al 3.58, Nb 2.44, Ti 3.60, Cu 2.61 µm/ns | Yelton Table 1 |
| Gap Δ | Al 180 µeV (Yelton) or 191 µeV (Baity); Nb 1538; Ti 59 | Yelton Table 1; Baity App. A |
| τ0 | Al 0.242, Nb 0.00417, Ti 0.414 ns | Yelton Table 1 |
| Pair-breaking rate | (1/τ0)[1 + 0.29(E/Δ − 2)] | Yelton App. A.2 |
| Cu downconversion | 1/Γ = 1.2 ns at 2Δ_Al, rate proportional to frequency | Yelton App. B.2, Eq. 13 |
| Absorption per hit | p_abs[1 − exp(−4t/λ)], λ = ν_s/Γ | Yelton Eq. 6 |
| Back-side islands | (200 µm)², 50 µm spacing, 10 µm Cu, ~64 % coverage | Iaia Methods; Yelton Sec. II |
| Impact energy | 100 keV | Yelton Sec. IV; Iaia |
| Energy into phonons | 0.9 | Martinis |
| Quasiparticle yield | 0.57 of absorbed phonon energy | Martinis |
| n_cp | 4×10⁶ µm⁻³ (Yelton) or 4.38×10⁶ µm⁻³ (Baity) | as named |
| s | 0.05 µs⁻¹ | Baity App. A; Yelton Sec. III |
| r | 1/(10 ns), swept to 1/(100 ns) | Yelton Sec. II |
| T1 coupling | (x_qp/π)·√(2ω01Δ_Al/ħ) | Baity Eq. 1; Iaia Methods |
| T1^b, T2^b, ω01/2π | 100 µs, 200 µs, 5 GHz | Baity Table 1 |
| Frequency-shift coefficient a | 0.77 | Kurilovich Eq. 1 and App. G (gap-engineered device) |
| Round time | 1 µs | Baity; Kurilovich |
| Electrode | 10 × 10 × 0.1 µm³ Al (Baity) or 5 × 1 × 0.12 µm³ (Yelton) | as named |
| Ground plane | Nb; 75 nm (Baity), ~99 % of the top surface (Yelton) | as named |

Presets: `baity2026` (the main reference chip), `yelton2024`, `iaia2022` and `bargerbos2023`. Each value in a preset file names its source, or is marked as read from a figure or as chosen here.

## Interface and outputs

- Command line: `forward` (dose, x_qp and footprint maps for one layout and impact), `optimise` (budget, face, objective; writes the map, island CSV and figures), `compare` (layouts to a results table with intervals), `mc` (the slab Monte Carlo) and `validate` (V0 to V5). Presets are JSON.
- Files: the coverage map (CSV, plus PNG in light and dark), the island list (CSV of rectangles), and result tables (CSV).

## Architecture

```
phonontrap/
  geometry.py    die, grid, faces, film coverage maps, qubit layout, keep-out masks
  materials.py   Yelton Table 1 values; absorption per hit for any film, thickness and phonon energy
  phonon.py      finite-volume operator, steady and backward-Euler solves, reciprocity, first-flight term
  qp.py          injection, quasiparticle ODE (closed form and numerical), T1 and phase errors, Pauli channel
  code.py        Stim circuits with per-qubit, per-round noise; PyMatching; Protocols I and II; p_imp and zeta_c
  surrogate.py   fit and evaluation of F, with derivatives
  optimise.py    filter, adjoint gradient, optimality-criteria update, layout families
  islands.py     coverage map to an island list by dithering
  mc.py          ballistic slab Monte Carlo
  plots.py, cli.py
  presets/       baity2026.json, yelton2024.json, iaia2022.json, bargerbos2023.json
validation/      V0 to V5 and the Monte Carlo check, each writing CSV
examples/        the comparison shown in the README
tests/
```

## Left open for the build

Grid size and time steps (from the convergence checks); the details of F; family parameter ranges; shot counts and early stopping within the runtime goal; the impact subsample and round binning (within the 1 % rule); command-line argument names; figure styling; the near-field treatment (by the rule above); and where in each round the lumped errors are inserted.

## What the build changed

The design above was written before the code. Building it changed the points below. [theory.md](theory.md) gives the equations as built.

**Phonon model**

- The films enter through Q, the absorption per round trip between the faces: a sink κQ, a lateral diffusivity D(1 − Q) and a release (1 − x̄_b)(2 − x̄_t)/2 at the impact, with each face's map averaged over one Lambertian flight. The sink (c_s/4d) Σ P_m φ_m with one D, as designed, was off by up to 157 % against the Monte Carlo under 64 % copper. For uniform films the new closure gives the walk's mean number of top-face hits exactly.
- D = 0.65 c_s d, the Monte Carlo's effective value, replaces Iaia's c_s d, as the design's rule requires when the far field is off by more than 20 %. Five Monte Carlo cases still exceed 20 % at their worst qubit ([validation/README.md](../validation/README.md)).
- Each electrode's sink is spread bilinearly over the four cells around its qubit. With the sink in the qubit's own cell, 6 of 49 doses failed the 1 % grid-convergence check.
- The first flight is averaged over a shared cell for point sources as well as for depth-uniform impacts, in closed form. The bare kernel gave an electrode 2.3 million times the impact's phonon energy from a point 1 nm under it.
- With the default backward-Euler steps the quasiparticle integrals carry about 1.6 % error per round under 10 % copper and 2 % under the full grid.

**Logical failure and the surrogate**

- `code.py` is `qec.py`, because `code` shadows a standard-library module.
- The circuits are written as text and parsed once, and shots are sampled 4,096 at a time. Stim's append had slowed down as circuits grew (8 s to build 700 rounds at distance 5); the circuits are identical.
- A and p_th are one fitted constant, and F's power-mean exponent may go down to 0.01. The distance-5 fit gives m = 0.46 in the Z basis and 0.51 in the X basis. The surrogate's baseline comes from the same arithmetic as the impacts.
- The window's "flip rate" is each qubit's total flip probability per round, P_X + P_Y + P_Z, checked for every evaluated impact and searched up to 100,000 rounds.
- F is fitted to Protocol II, one noisy round between noiseless ones, and at baseline noise it gives 8 to 9 times less logical error per round than the long decoded run implies. The surrogate's p_imp is therefore far from the decoded one, and it is used only to rank layouts.
- The window's cap on the baseline uses each basis's per-round rate from the baseline decoded over 300 rounds, not Protocol II's. With Protocol II's rate the distance-3 window would run to 607 rounds, over which the decoded baseline fails 46 % of the time (`validation/window_cap.py`); the design keeps it at or below 0.25.

**Optimiser, families and islands**

- The optimality-criteria update multiplies max(ρ, 10⁻³), so a cell at zero can regain copper.
- The objective samples one impact cell per 4 × 4 block, near its middle, and bins the rounds. On baity2026 at 300 rounds this moves J by under 0.01 % against every cell with one-round bins.
- The ring family keeps the points whose nearest qubit is at least r_in away, so no ring puts copper inside a neighbour's inner radius. Family sizes come from sorting the field, not from bisection.
- Dithering renormalises the error-diffusion weights at the lattice edge, leaves empty any site that touches a keep-out cell (its value passes on), and requires side² = φ_max × pitch².

**Evaluation and checks**

- The comparison decodes 1,000 shots per basis and impact in the main study and 500 in the side studies, with 200,000 per basis for the baseline. Even so the full comparison takes about 2 hours on 12 cores, against the design's goal of about an hour; at the 766-round window the main study's decoding alone takes about 20 minutes.
- Q3 runs at 32 % as well as at 10 %, because at 100 keV the surrogate is saturated at 10 %.
- The surrogate failed its acceptance test: Spearman 0.811 against the 0.9 required, and at 5 and 32 % its best layout differs from the decoder's, where the decoder cannot tell the two picks apart. The fallbacks were scored on the decoded values without new decoding (`validation/acceptance.py`), and none passed: a refit on 1,600 maps gave 0.811, a free exponent 0.802 and the time-resolved model 0.807, each with the surrogate's picks. The time-resolved model was checked forward only and its adjoint was not built, because eight of the 18 layouts saturate and an exact ranking would score about 0.84 against these shots. The optimiser keeps the 400-map fit, and every result in the README comes from decoding.
- V5's muon deposits 203.5 keV, the PDG minimum-ionising loss in 525 µm of silicon, and its strikes use the comparison's scrambled Sobol points (seed 0).
- A preset may give explicit qubit positions and a keep-out radius, for the published chips that are not surface-code layouts.
