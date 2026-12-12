# Theory

This note lists every equation phonontrap uses, in the order a calculation runs, and says what the code computes for each. Every equation names its source: a paper, "derived" for a step worked out for this project, "chosen here" for a modelling choice that no paper makes, or "design" where [design.md](design.md) sets it and gives the reason. Units are SI unless a line says otherwise.

Papers by short name: Iaia (arXiv:2203.06586), Yelton (arXiv:2402.15471), Baity (arXiv:2602.06202v2), Martinis (arXiv:2012.06137), Bargerbos (arXiv:2207.12754) and Kurilovich (arXiv:2506.18228).

## 1. Chip and grid

The die is L_x by L_y with substrate thickness d, cut into square cells of side h (100 µm by default; the grid-convergence test checks that choice). The qubits sit at Stim's rotated surface-code coordinates for distance d_code, scaled by p/√2 so that nearest neighbours are one pitch p apart, and centred on the die. Each face carries films, each with a coverage fraction per cell. The design film is the copper map φ on the chosen face.

## 2. Film absorption per hit

Every phonon carries one energy, the band energy E_b = 2Δ of the qubit electrodes (one band: design). A phonon that hits a film of thickness t is absorbed there with probability

```math
P = p_\mathrm{abs}\left[1 - \exp\left(-\frac{4t\,\Gamma(E_b)}{\nu_s}\right)\right]
```

from Yelton Eqs. 6 and 8: the escape probability is exp(−2l/λ) with λ = ν_s/Γ and path l = 2t. Yelton's Table 1 supplies p_abs and the film's sound speed ν_s. The absorption rate inside the film is:

- copper: Γ = (1/1.2 ns) · E/(360 µeV), proportional to phonon energy (Yelton App. B.2, Eq. 13);
- a superconductor with gap Δ_f: Γ = (1/τ_0)[1 + 0.29(E/Δ_f − 2)] for E ≥ 2Δ_f, and 0 below (Yelton App. A.2).

A face's per-hit absorption in a cell is the sum over its films, x = Σ P_m φ_m, and the code refuses a cell where that reaches 1 (overlapping films). A superconducting film counts as a sink only if its gap is below the qubits' gap, so that its recombination phonons cannot break pairs in the qubits. A film of the qubits' own metal is accepted with a warning that the result is optimistic. Any other absorbing film is refused (design).

On baity2026, 10 µm of copper absorbs P = 0.736 of the phonons that hit it, and the full island grid (64 % coverage) gives x = 0.47 per hit. The Nb ground plane absorbs nothing at E_b, because 2Δ_Nb is far above it.

## 3. Phonons in the die

### 3.1 The walk

Phonons fly straight across the slab at the sound speed c_s. At each face hit a phonon is absorbed with that cell's x; otherwise it is re-emitted in a Lambertian direction (Yelton: "we simulate only diffuse reflection at all boundaries"). The Monte Carlo (`phonontrap/mc.py`) runs this walk directly, and the diffusion model below is a closure of it.

Each phonon hits a given face at the rate

```math
\kappa = \frac{c_s}{4d}
```

(derived: kinetic theory gives a flux n_v c_s / 4 per unit area for a volume density n_v, and the areal density is n_v d). A phonon leaving one face lands on the other at lateral distance ρ with probability density

```math
K(\rho) = \frac{d^2}{\pi\,(\rho^2 + d^2)^2}
```

(derived: Lambertian emission puts cos θ / π into each unit of solid angle, a landing area dA subtends cos θ dA / R², and cos θ = d / R). K integrates to 1 over the plane, and its 2-D Fourier transform is kd K₁(kd) (derived).

### 3.2 Flight-averaged absorption

A film patch narrower than one hop acts only where flights land, so each face's map is averaged over one landing before it enters the model (derived; one flight rather than two is chosen here, from the Monte Carlo):

```math
\bar x_c = \frac{\sum_{c'} K_{cc'}\,x_{c'}}{\sum_{c'} K_{cc'}}
```

K_cc' is the probability of landing in cell c' after leaving cell c, evaluated on 4 × 4 points per cell, and both sums run over the die, so a uniform map is unchanged. Without it, the closure absorbed too much under patchy maps when checked against the Monte Carlo.

### 3.3 The diffusion closure

With the averaged maps x̄_t (top face) and x̄_b (back face), a phonon survives a round trip between the faces with probability

```math
1 - Q = (1 - \bar x_t)(1 - \bar x_b)
```

The areal density n of band phonons then obeys

```math
\frac{\partial n}{\partial t} = \nabla\cdot\big[D\,(1-Q)\,\nabla n\big] - (\kappa Q + \gamma_\mathrm{el})\,n,
\qquad n(\mathbf r, 0) = \alpha(\mathbf r_0)\,\delta(\mathbf r - \mathbf r_0)
```

with the release strength

```math
\alpha = \frac{(1 - \bar x_b)(2 - \bar x_t)}{2}
```

(`s` in `walk_coefficients`). All three pieces are derived. The plain kinetic law, a sink κ(x_t + x_b) with one D and α = 1, counts one top-face hit too many per phonon against the walk (1/x + ½ against the walk's 1/x − ½ for back copper). The closure's reasons, for uniform films:

- The films remove phonons at the kinetic rate κQ, so a phonon's mean lifetime is 1/(κQ), as in the walk (Wald's identity).
- A phonon absorbed at a hit makes no further hop, so the survivors spread with D(1 − Q).
- Half the phonons fly up first. In Fourier space the walk's mean number of top-face hits is

  ```math
  T(k) = \frac{1}{2}\,\frac{A\,\big[1 + (1-\bar x_b)\,K\big]}{1 - (1-Q)\,K^2}
  ```

  where A is the first flight's kernel and K = kd K₁(kd). Once the first flight's ½A is taken out (Section 4 counts it), the rest is α/Q at k = 0. The model's total, ½ + α/Q, therefore equals the walk's exact (2 − x̄_b)/(2Q) (`tests/test_phonon.py::test_uniform_films_match_the_walk`).
- For small kd, 1 − K² ≈ (kd)²[ln(2/kd) − γ_E + ½]. Round trips come at the rate κ, so this is diffusion with D_w = (c_s d / 4)[ln(2/kd) − 0.077], which depends on the length scale through the logarithm (derived). A single D is an approximation, and its value is fitted.

The lateral diffusivity is

```math
D = D_\mathrm{factor}\;c_s d,\qquad D_\mathrm{factor} = 0.65
```

0.65 is the Monte Carlo's effective value, one fit over its six cases on baity2026 (`validation/mc_check.py`). Iaia's boundary-limited estimate D = c_s d is D_factor = 1. The per-case values run from 0.63 to 0.93; [validation/README.md](../validation/README.md) gives the dose errors that remain.

### 3.4 Electrodes and walls

Electrode j absorbs at the rate κ P_el A_el n(q_j). P_el is its per-hit absorption (Section 2) and A_el its area, and n is interpolated bilinearly from the four cell centres around qubit j. With bilinear weights the largest of the 49 doses moves by 0.05 % between 50 µm and 25 µm cells (the setup of `tests/test_phonon.py::test_grid_convergence`). With the whole sink in the qubit's own cell, a dose depends on where in its cell the qubit sits, and 6 of the 49 moved by more than 1 % (chosen here).

The die edges lose c_s p_wall / 4 per unit edge length times n (derived from the same kinetic flux), with p_wall = 2.5 % per hit (Yelton App. D.1, fitted to their devices). In the discrete model half a cell of diffusion and the wall act in series, giving the edge coefficient

```math
e = \left[\frac{h}{2D} + \frac{4}{c_s\,p_\mathrm{wall}}\right]^{-1}
```

(derived). The wall term keeps D rather than D(1 − Q): on baity2026 the wall's 4/(c_s p_wall) is about 1,000 times h/2D, so the difference is under 0.2 %.

### 3.5 Finite volumes and steady doses

Cell-centred finite volumes on a 5-point stencil give

```math
h^2\,\frac{d\mathbf n}{dt} = -S\,\mathbf n + \text{source},\qquad S = K_D + h^2\,\mathrm{diag}(\kappa Q + \gamma_\mathrm{el}) + R
```

K_D is the diffusion matrix, in which each face conducts the mean of its two cells' D(1 − Q), and R adds h e for each boundary face of a cell. S is symmetric positive definite whenever something absorbs; with no sink at all there is no steady state, and the code refuses the chip.

U_jc, the fraction of the phonons released in cell c that electrode j absorbs from the diffusive field, is

```math
U_{jc} = \alpha_c\,\big[S^{-1} G_\mathrm{el}^{\mathsf T}\big]_{cj}
```

where row j of G_el holds electrode j's absorption weights. Because S is symmetric, one solve per qubit gives the dose from every impact position (reciprocity, design; `test_reciprocity` checks it to 1e-10).

### 3.6 Time stepping

The time-resolved model steps by backward Euler,

```math
(h^2 I + \Delta t\,S)\,\mathbf n_{k+1} = h^2\,\mathbf n_k
```

with steps of 0.01 µs × 2^m for m = 0 to 6, four of each, then 1 µs steps, the last one cut to end on time (chosen here). A run stops once the phonon energy left is 1e-7 of the start. For a 100 keV impact 0.5 mm from the centre qubit, halving every step changes a round's quasiparticle integral by at most 0.82 % under 10 % copper and 1.01 % under the full 64 % grid, and halving again moves it half as far. The scheme is first order, so the default steps carry about 1.6 % error per round under 10 % copper and 2 % under the full grid (`tests/test_qp.py::test_time_step_convergence` holds the 10 % case). (h²I + ΔtS)⁻¹h² is symmetric, so one run from the electrodes gives every impact position's absorption rate in time as well (derived).

## 4. Impacts and the first flight

An impact deposits E_dep, and E_ph = f_ph E_dep of it becomes phonons, with f_ph = 0.9 (Martinis: "greater than 90%" of the energy goes into phonons). Impacts are uniform over the die and in depth (design).

Phonons that start upward reach the top face before they touch the back face, so back-side copper cannot stop them. For a point source at depth z_0 below the top face, the probability per unit top-face area of first landing at lateral distance ρ is

```math
b(\rho) = \frac{z_0}{4\pi R^3},\qquad R^2 = \rho^2 + z_0^2
```

(derived: isotropic emission over 4π, and a top-face area dA subtends z_0 dA / R³). Averaged over a depth uniform on [0, d] it becomes

```math
b(\rho) = \frac{1}{4\pi d}\left(\frac{1}{\rho} - \frac{1}{\sqrt{\rho^2 + d^2}}\right)
```

(derived). Electrode j takes B_j = P_el A_el b(ρ_j) of the impact's phonons this way. When the impact and the electrode share a cell, b is averaged over impacts spread uniformly over that cell, in closed form (derived). The electrode splits the cell into four rectangles, and over an a × b rectangle measured from one corner

```math
\iint \frac{dA}{\rho} = a\,\operatorname{arsinh}\frac{b}{a} + b\,\operatorname{arsinh}\frac{a}{b},
\qquad
\iint \frac{z_0\,dA}{R^3} = \arctan\frac{ab}{z_0\sqrt{a^2 + b^2 + z_0^2}}
```

The second is the solid angle of the rectangle seen from height z_0 above its corner. Without the average, a point source 1 nm under an electrode gave B = 2.3 × 10⁶, against a physical cap of P_el / 2.

The other phonons enter the diffusive field at the impact's cell c with release α_c, so electrode j absorbs the fraction

```math
f_j = \alpha_c\,U_{jc} + B_j
```

of the impact's phonon energy (design: E_j = E_ph [u_j + b_j]).

## 5. Quasiparticles

Phonon energy E absorbed by an electrode breaks pairs into an excess density per Cooper pair

```math
X = \frac{\eta\,E}{\Delta\,n_{cp}\,V}
```

with η = 0.57 (Martinis: "57% of the phonon energy then breaks Cooper pairs"), Δ the electrode's gap, n_cp its Cooper-pair density and V its volume. An absorbed power gives the injection rate g the same way. The density follows Yelton Eq. 1,

```math
\frac{dx}{dt} = g(t) - s\,x - r\,x^2,\qquad x(0) = 0
```

with the trapping rate s and the recombination rate r, and x counted above a quiet chip (design). The code steps it exactly over intervals of constant g (derived). With k = √(s² + 4rg), the fixed point x_p = 2g/(k + s), y_0 = x_0 − x_p and φ = (1 − e^(−kΔt))/k,

```math
x(\Delta t) = x_p + \frac{y_0\,e^{-k\Delta t}}{1 + r\,y_0\,\varphi},\qquad
\int_0^{\Delta t} x\,dt = x_p\,\Delta t + \frac{\ln(1 + r\,y_0\,\varphi)}{r}
```

After an instant injection X with no further source this is x(t) = X e^(−st) / [1 + rX(1 − e^(−st))/s], the design's closed form, and X/(1 + rXt) when s = 0.

The time-resolved evaluation holds g constant on each phonon step and integrates x over each round of length t_c (`round_integrals`), which gives I_k, the integral of x over round k, for every qubit.

## 6. Pauli errors per round

The quasiparticle T1 follows Baity Eq. 1 (Iaia uses the same relation):

```math
\frac{1}{T_1} = \frac{1}{T_1^b} + c\,x,\qquad c = \frac{1}{\pi}\sqrt{\frac{2\,\omega_{01}\,\Delta}{\hbar}},\quad \omega_{01} = 2\pi f_q
```

For a round of length t_c with quasiparticle integral I, the exposures are

```math
\lambda_1 = \frac{t_c}{T_1^b} + c\,I,\qquad
\lambda_2 = \frac{\lambda_1}{2} + \frac{t_c}{T_\varphi},\qquad
\frac{1}{T_\varphi} = \max\!\left(0,\ \frac{1}{T_2^b} - \frac{1}{2T_1^b}\right)
```

(λ_1 is t/T1 with T1 changing inside the round: derived). The Pauli-twirled amplitude-damping channel (Baity Eqs. 3 to 5) gives

```math
P_X = P_Y = \frac{1 - e^{-\lambda_1}}{4},\qquad
P_Z = \frac{1 - e^{-\lambda_2}}{2} - \frac{1 - e^{-\lambda_1}}{4}
```

The quasiparticles also shift the qubit frequency by δf = −a x f_q with a = 0.77 (Kurilovich Eq. 1, computed for gap-engineered qubits, so an order-of-magnitude input for ordinary ones). Over a round that is a phase φ = 2π a f_q I, applied as a Z flip with probability p = sin²(φ/2) (design). p is periodic: past φ = π (a f_q I > ½), more quasiparticles give fewer phase flips. That is right for a shift that holds still through the round; a shift that fluctuates would smear large phases towards p = ½ (derived). With T1 coupling on, T1 errors saturate first and the periodicity barely shows; in phase_limited it can decide a ranking, so the code warns when a round passes φ = π (chosen here). An independent Z flip composes with the channel as (derived)

```math
P_X' = P_X(1-p) + P_Y\,p,\qquad P_Y' = P_Y(1-p) + P_X\,p,\qquad P_Z' = P_Z(1-p) + (1 - P_X - P_Y - P_Z)\,p
```

The channel acts on every qubit once per round, as if the qubit idled for the whole round (chosen here, design). Baseline noise is this decoherence alone, with T1^b = 100 µs and T2^b = 200 µs (Baity Table 1); gate and readout errors are left out, so the baseline is optimistic.

V5 uses Baity's per-operation model instead. After an operation of length t_g (CX 40 ns, H 30 ns, readout 140 ns; Baity Table 1), λ_1 = t_g (1/T1^b + c x̄) and λ_2 = λ_1/2 + t_g (1/T_φ + Γ_φ(x̄)), where x̄ is the round's mean density and Γ_φ is Baity Eq. 2,

```math
\Gamma_\varphi = \frac{E_C\,x^2}{2\pi^2\hbar}\,\exp\!\left[\frac{1}{2}\,W_0\!\left(\frac{4\pi}{x^2}\right)\right]
```

with W_0 the principal branch of the Lambert W function.

## 7. Logical failure

The circuits are Stim's generated rotated surface-code memory experiments (`surface_code:rotated_memory_z` and `rotated_memory_x`), with the noise replaced per qubit and per round (`qec.noisy_circuit`). In the default mode, each round puts PAULI_CHANNEL_1(P_X, P_Y, P_Z) on every data qubit at the start of the round. Before each measure qubit's readout it adds an X_ERROR with the flip that readout sees: P_X + P_Y for a Z-type measure qubit, and P_Z + P_Y for an X-type one, whose final H swaps X and Z (chosen here). PyMatching decodes on the circuit's own detector error model, decomposed and with approximate disjoint errors, which PAULI_CHANNEL_1 needs.

Protocol I (Baity Sec. III) runs the whole memory experiment in each basis with the same rates and combines the two failure fractions as independent (chosen here, design):

```math
P_L = 1 - (1 - P_L^z)(1 - P_L^x)
```

Protocol II (Baity Sec. III) measures a per-round error ε_i from one noisy round between two noiseless ones and composes rounds by Baity Eq. 6:

```math
P_L(n) = \frac{1}{2}\left[1 - \prod_{i=1}^{n}(1 - 2\varepsilon_i)\right]
```

If the impact flips the logical qubit with probability p_imp, independently of the baseline failure P_b, then P_L = P_b(1 − p_imp) + (1 − P_b)p_imp, so

```math
p_\mathrm{imp} = \frac{P_L - P_b}{1 - 2P_b}
```

(design; the inversion is derived). The combined P_L cannot pass 0.75, both bases at a coin flip, so p_imp cannot pass (0.75 − P_b)/(1 − 2P_b): 0.82 at the comparison's P_b of 0.113, and exactly 1 at P_b = 0.25. Above that baseline the formula can exceed 1 while each basis still decodes better than a coin flip, which is one reason the window keeps P_b at or below 0.25 (Section 8). V5 reports Baity's ζ_c instead, the mean excess P_L(μ) − P_b over strikes (Baity Eq. 7).

## 8. The window

The impact lands after round 1, and the window runs R rounds (as in Baity). R is the smallest number of rounds, at least 300, after which every qubit's total flip probability per round, P_X + P_Y + P_Z, stays within 1 % of its baseline for every evaluated impact on the chip without copper. The design asks for the excess error per round to fall below 1 % of baseline; measuring it by the total flip probability is chosen here. If the baseline P_b would pass 0.25 before the burst has decayed, R is capped at the largest window that keeps P_b ≤ 0.25, and every row computed at that window is marked `truncated` (design). P_b(R) is Eq. 6 with a constant ε per basis, the bases combined. Each ε comes from inverting Eq. 6 on the baseline memory experiment decoded over 300 rounds (Protocol I, 200,000 shots per basis); while either basis fails 40 % of the time or more, that run is cut tenfold (chosen here). Protocol II's ε, from one noisy round between noiseless ones, would understate the long-run rate (Section 10): at distance 3 it allows a 607-round window, over which the decoded baseline P_L is 0.457, while the rule above allows 235 rounds, over which it is 0.248 (0.246 to 0.251; `validation/window_cap.py`). On the reference chip the rates predict P_b = 0.114 over the 766-round window, and decoding gives 0.113 (0.111 to 0.114). The comparison's distance-3 study decodes its own baseline run, with other seeds, and caps its window at 237 rounds, over which the decoded baseline P_L is 0.250 (0.248 to 0.253). The optimiser and the surrogate use the same R as the decoding.

## 9. Statistics

- Each failure fraction k/n gets a Wilson 95 % score interval (z = 1.96). For a single impact, the interval on p_imp combines the two bases' lower bounds, and their upper bounds, through Section 7's formulas, against the point estimate of P_b (chosen here).
- The mean p_imp over impacts gets a 95 % percentile bootstrap interval from 2,000 resamples with seed 0.
- The paired ratio of two layouts, mean(a)/mean(b), resamples the same impacts for both.
- Impacts are the first 64 points of the 2-D Sobol sequence, scrambled with seed 0 and scaled by the die (Baity strikes at 64 Sobol points; the scrambling and the seed are chosen here).
- Stim seeds are 1,000,000 × layout + 1,000 × impact + basis (chosen here).

## 10. The surrogate

The optimiser cannot afford Stim, so it uses a closed-form stand-in with two simplifications (design).

**Instant injection.** All of an impact's quasiparticles arrive at once, X_j = η E_ph f_j / (Δ n_cp V), and decay by the closed form of Section 5. The integral up to a time t after the impact is then exact:

```math
\int_0^t x\,dt' = \frac{1}{r}\ln\!\left(1 + rX\,\frac{1 - e^{-st}}{s}\right)
```

**A fitted per-round error.** In the Z-basis memory the flip probability that matters is q = P_X + P_Y, and in the X basis q = P_Z + P_Y, over the data qubits and that basis's measure qubits. The per-round error is

```math
F(\mathbf q) = \frac{1}{2}\left[1 - \exp\!\left(-2A\,M_m(\mathbf q)^{(d+1)/2}\right)\right],\qquad
M_m(\mathbf q) = \left(\frac{1}{n}\sum_i q_i^{\,m}\right)^{1/m}
```

M_m is the power mean. This is the design's starting form A(M_m / p_th)^((d+1)/2), with A and p_th merged into one fitted constant and capped smoothly at ½ (chosen here). The exponent (d + 1)/2 is the smallest number of flips that defeats a distance-d code (derived). In this form Eq. 6's product over rounds is exact: Π(1 − 2F_k) = exp(−2A Σ_k M_k^((d+1)/2)) (derived).

A and m are fitted per basis by least squares on ln ε, weighted by the square root of each map's failure count. The training set is 400 Gaussian bumps of x_qp (centre uniform over the die, width log-uniform from 0.5 to 5 mm, peak log-uniform from 10⁻⁷ to 10⁻³), each run through Protocol II with 100,000 shots per basis. For distance 5 (`examples/surrogate_d5.json`) the fit gives A = 141.8 and m = 0.458 in the Z basis, and A = 136.2 and m = 0.507 in the X basis. The fit is loose: the weighted rms of ln(F/ε) is 0.29 (Z) and 0.34 (X), and the worst map is off by a factor of 11 to 16. It also puts the baseline too low. At baseline noise F gives 1.7 × 10⁻⁵ per round in the Z basis, while the decoded baseline of the comparison's 766-round window implies 1.5 × 10⁻⁴, so the surrogate's P_b over that window is 0.015 where the decoder's is 0.113 (`validation/results/acceptance_checks.csv`). Protocol II measures one noisy round between noiseless ones; a likely reason for the gap is that in a long run, error chains can also span rounds. The surrogate's p_imp is far from the decoded one too: 0.20 against 0.53 for the map optimised at 32 %, and 0.05 against 0.22 for the full grid. The surrogate is meant only for ranking layouts. Section 16's acceptance test checks whether it ranks them as Stim does, and it falls short.

**Rounds in bins.** Rounds are grouped into bins of 1, 1, 1, 1, 2, 2, 4, 4, 8, 8, ... rounds, the last bin cut so they sum to R. Each bin uses its mean I in F, and the bins compose exactly as exp(−2A Σ w M^((d+1)/2)). Together with impact cells sampled every fourth cell in x and y, this changes the objective by under 0.01 % against every cell and 300 one-round bins (checked on baity2026 with uniform copper at 300 rounds, for f = 0.01 to 0.64). The same impact sampling moves the energy objective by 0.15 %.

The surrogate's baseline comes from the same arithmetic with X = 0, and its gradient ∂p_imp/∂X is exact (`tests/test_surrogate.py::test_surrogate_grad_fd`).

## 11. Optimisation

The design variable is ρ ∈ [0, 1] on each allowed cell of the design face, and the coverage is

```math
\varphi = \varphi_\mathrm{max}\,W\rho,\qquad \varphi_\mathrm{max} = 0.64
```

W is a linear density filter of radius 250 µm, one island pitch (weights max(0, r_f − distance) over allowed cells, normalised per row). The method is density-based topology optimisation (design); the radius is chosen here. φ_max is the island coverage, (200 µm)² islands on a 250 µm lattice (Iaia Methods; Yelton Sec. II). The budget fixes the copper area:

```math
h^2\sum_c \varphi_c = f\,L_x L_y,\qquad 0 < f \le \varphi_\mathrm{max} \times (\text{allowed fraction of the die})
```

The logical objective J is the surrogate p_imp averaged over impact cells (every fourth cell in x and y, centred in its block) and over the energy list. The energy objective is the mean phonon energy that all qubits absorb, which is linear in the doses.

**Adjoint gradient (derived).** With u_j qubit j's dose row and λ_j = S⁻¹ ∂J/∂u_j (one more solve per qubit, S being symmetric), the derivative with respect to a cell's round-trip absorption Q_c is

```math
\frac{\partial J}{\partial Q_c} = -h^2\kappa\sum_j \lambda_j[c]\,u_j[c]
+ \frac{D}{2}\sum_{c' \sim c}\ \sum_j \big(\lambda_j[c] - \lambda_j[c']\big)\big(u_j[c] - u_j[c']\big)
```

where c' runs over the neighbours of c. The first term comes from the sink κQ_c, the second from the face conductances D(1 − Q_c)/2 + D(1 − Q_c')/2. For back-side copper ∂Q/∂x̄_b = 1 − x̄_t, and the release adds its own term at the impact cells, ∂α/∂x̄_b = −(2 − x̄_t)/2. The flight average passes the gradient back through its transpose, then x = P_Cu φ, then the filter through W^T. `tests/test_optimise.py::test_adjoint_gradient_fd` checks the result against central differences on 20 cells to 1e-6 (relative), on both faces and for both objectives.

**Update.** Optimality criteria (design), with move limit 0.2 and damping ½ (chosen here):

```math
\rho^\text{new} = \operatorname{clip}\!\left(\max(\rho, 10^{-3})\left[\frac{-\partial J/\partial\rho}{\Lambda\,\partial V/\partial\rho}\right]^{1/2}\!,\ \ \rho - 0.2 \ldots \rho + 0.2,\ \ 0 \ldots 1\right)
```

The multiplier Λ is bisected until the area is met to 1e-9 (relative). The floor of 10⁻³ lets a cell at zero regain copper (chosen here). A run stops when no cell changes by more than 10⁻³, or after 300 iterations. Each budget starts from uniform coverage and from three random maps (seeds 1, 2 and 3), keeps the best, and reports the spread of their final J.

## 12. Baselines at equal area

Each family is a set {field ≤ size} on the design face (design; the fields are chosen here):

- square: twice the Chebyshev distance from the centre of the code patch (a centred square);
- disc: the distance to the nearest qubit (a disc around every qubit);
- ring: the same distance, kept only above an inner radius r_in from 0 to 2 mm in 8 steps;
- band: the distance to the nearest die edge;
- stripes: twice the distance to the nearest line midway between two qubit rows.

Each shape is filled at φ_in = φ_max × (¼, ½, ¾, 1). A cell's coverage is φ_in times the share of its 8 × 8 sub-points that lie inside the set, the size is the smallest that reaches the budget (found by sorting the field), and the map is then scaled to the exact area. The best member at a budget is the one with the lowest surrogate J.

## 13. Islands

A coverage map becomes square islands (200 µm on a 250 µm lattice by default) by serpentine Floyd-Steinberg error diffusion of each lattice site's mean φ/φ_max, with weights 7, 3, 5 and 1 out of 16, renormalised over the neighbours that exist at the lattice edge (chosen here). A site holds an island when its value reaches ½; a site whose island would touch a keep-out cell stays empty and passes its value on. The island area then matches the map to within half an island. The code requires side² = φ_max × pitch², so that a full site covers φ_max.

## 14. Monte Carlo

`mc.py` runs the walk of Section 3.1 one phonon at a time: isotropic release at a uniform random depth, straight flights, absorption at each face hit with the local per-hit probability (explicit islands, or the coverage), a loss of p_wall at each edge hit, and Lambertian re-emission with cos θ = √U for U uniform on [0, 1] (derived: the inverse of the cosine-weighted distribution). Electrodes are tallied as discs and do not absorb, which shifts doses by about 0.3 % on a bare chip.

## 15. Maps for one impact

`phonontrap forward` and the comparison's map figures place a virtual electrode of the chip's kind at every cell centre, as V2 does along its line. The virtual electrodes probe the field without absorbing from it. One forward transient from the impact gives each one's absorption rate, the exact step of Section 5 gives x_qp(t), and each cell reports its dose fraction f, its peak x_qp, and how long T1^qp = 1/(c x) stays below 10 µs (Yelton's footprint threshold, used in V2).

## 16. Acceptance test for the surrogate

Over the main comparison's layouts and its 64 impacts, the surrogate's p_imp at each impact (`surrogate_at`: the Objective's arithmetic at that impact's cell, plus the first flight from the point itself) and the Protocol I p_imp must have a Spearman rank correlation of at least 0.9. At every budget both must also pick the same best layout among uniform, best family, optimised for logical failure and optimised for energy (design). If the test fails, the design's fallbacks apply in order: refit F on 1,600 maps, then add a free exponent β, then put the time-resolved model inside the optimiser. The README reports which happened.

`validation/acceptance.py` scores the fallbacks on the main study's decoded values without new decoding: each form's p_imp at the 1,152 (layout, impact) pairs against the decoded ones. The last fallback is checked forward only: the saved F applied round by round to `burst_integrals`, the per-round integrals the decoder's noise comes from, in place of instant injection. The script also checks shot noise. A layout is saturated when both bases fail half the time on average, within three standard errors. An exact ranking is scored by taking the truth to be an increasing function of the surrogate (isotonic regression of each basis's failure fraction), redrawing the shots 200 times, and scoring the surrogate against each draw (chosen here).
