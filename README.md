# phonontrap

phonontrap decides where to put copper on the back of a superconducting quantum chip so that a radiation impact, such as a gamma ray or a cosmic-ray muon, is less likely to flip a surface-code logical qubit. It follows the pair-breaking phonons from the impact through the silicon, turns the energy each qubit's electrode absorbs into quasiparticles and those into Pauli errors per error-correction round, and optimises a copper coverage map with adjoint gradients. Every design it reports is then decoded: the noisy surface-code memory experiment runs in Stim, PyMatching decodes it, and the tool measures how often the impact flips the logical qubit.

## What it found

The reference chip follows Baity et al. (arXiv:2602.06202) for the 10 mm silicon die, the 1 mm qubit pitch and the 1 µs rounds. It runs a distance-5 surface code, and each impact deposits 100 keV (the scale Yelton and Iaia use) anywhere on the die. The number compared is p_imp, the probability that one impact flips the logical qubit, with the failures the baseline noise would cause anyway taken out.

- At 5 % copper nothing changes. Without copper, and with every 5 % layout, an impact leaves the logical qubit fully random (decoded p_imp 0.82, the value for a random qubit given this baseline). At 10 % only the optimised map moves.
- From 10 % to 32 % of the die, the optimised map's p_imp is 3 to 8 % lower than uniform copper of the same area. Against the best simple family (a centred square, discs around the qubits, rings, an edge band or stripes between qubit rows, each at four fill levels; the member the surrogate scores best) it is 1 to 3 % lower, and only the 10 % gain is larger than the noise. On this chip the optimiser barely beats a good simple pattern.
- On a 20 mm die, placement matters much more: the optimised map's p_imp is 37 % below uniform copper at 10 % and 63 % below at 32 %. The best family does about as well, so on the larger die a simple pattern captures most of the gain.
- Optimising for logical failure and for the phonon energy the qubit electrodes absorb puts the copper in different places (73 % of it at 10 %), but after decoding the two maps differ by 3 % at 10 % and not measurably at the other budgets.
- Phonons that reach an electrode on their first flight from the impact, which back-side copper cannot stop, account for 2.9 % of the optimised map's p_imp at 32 % copper and for nothing measurable at lower budgets.
- The surrogate model that steers the optimiser failed its acceptance test. Its ranking of the decoded layouts and impacts reached a rank correlation of 0.811 where the design asked for 0.9. Most of the shortfall is shot noise in layouts that leave the logical qubit random after almost every impact; among the other layouts the correlation is 0.947. [The acceptance test](#the-surrogates-acceptance-test) has the details.

## Install

Python 3.11 or later. From a clone of the repository:

```
python -m venv .venv
.venv\Scripts\activate            # Windows; on Linux or macOS: source .venv/bin/activate
pip install -e ".[test]"
python -m pytest -q
```

The dependencies are NumPy, SciPy, Matplotlib, Stim 1.16.0 and PyMatching 2.4.0. The last two are pinned: the committed results come from these versions, and the noise insertion reads Stim's generated circuits instruction by instruction.

## Use

`forward`, `optimise` and `compare` take `--preset` (default `baity2026`, or a path to a JSON preset), `--face back|top` for the copper, `--workers` and `--out` (default `out`, and `examples` for `compare`).

```
phonontrap forward --budget 0.1 --at 5 5          # maps after one impact, uniform copper on 10 % of the die
phonontrap forward --map out/coverage_logical_0.1.csv --shots 2000
phonontrap optimise --budget 0.1                   # copper map for a 10 % budget (CSV, PNG, island list)
phonontrap optimise --budget 0.1 --objective energy
phonontrap compare --out examples                  # the comparison in Results (about 2 hours on 12 cores)
phonontrap mc                                      # the Monte Carlo check of the phonon model
phonontrap validate                                # the published-data checks V0 to V5
python validation/acceptance.py                    # the surrogate's acceptance test, after compare
```

`forward` prints the surrogate's p_imp for one impact and writes the dose, peak x_qp and footprint maps as CSV and PNG; with `--shots` it also decodes with Stim. `optimise` runs four starts (uniform and three random) and keeps the best. Its CSV has one row per grid row, and its island list has one 200 µm square per row, in micrometres. `forward` and `optimise` use a 300-round window unless `--rounds` says otherwise; `compare` chooses its window by the rule in [docs/theory.md](docs/theory.md#8-the-window).

A preset is a JSON file in which every value carries a unit and a source. `phonontrap/presets/` holds baity2026 (the reference chip), the three published chips used by the checks, and phase_limited (gap-engineered qubits that see phase errors but no T1 bursts).

## How it works

[docs/theory.md](docs/theory.md) gives every equation with its source; this is the outline.

1. Phonons. A two-dimensional finite-volume model carries the pair-breaking phonon energy (one band at twice aluminium's gap) through the die. Films on both faces absorb it according to their coverage, the die edges leak a little, and the lateral diffusivity comes from a ballistic Monte Carlo of the same walk. A first-flight term adds the phonons that reach an electrode straight from the impact.
2. Quasiparticles. The energy an electrode absorbs becomes a quasiparticle density that decays by recombination and trapping (Yelton Eq. 1), solved in closed form between the phonon model's time steps and summed over each round.
3. Errors per round. The density sets each qubit's T1 and the dephasing from its frequency shift, which give the Pauli X, Y and Z rates per round (Baity Eqs. 1 and 3 to 5; Kurilovich).
4. Logical failure. Stim's rotated surface-code memory circuit runs with these rates inserted per qubit and round, and PyMatching decodes it. Comparing the burst with the baseline gives p_imp.
5. Optimisation. The design variable is the copper coverage of each 100 µm cell, smoothed by a 250 µm filter and capped at 64 %, the fill of 200 µm islands on a 250 µm lattice. A surrogate fitted to Stim runs turns per-round flip probabilities into logical failure, so the gradient of the mean p_imp over impacts costs one extra solve per qubit (an adjoint). Four starts run per budget and agree to within 0.002 in the surrogate's p_imp; the best map is dithered into islands.

## Results

Everything here is in [examples/](examples): every decoded layout and impact, with each study's baseline, means and ratios, in `compare_rows.csv`; the summary in `summary.json`; the surrogate sweep in `pareto.csv`; and the maps as CSV. Means are over 64 impacts (the first 64 points of a scrambled 2-D Sobol sequence over the die), each decoded in both bases. Intervals are 95 %: bootstrap over impacts for means, and a paired bootstrap for ratios. The window is 766 rounds, where the burst has decayed to within 1 % of the baseline error, and the baseline alone fails 11.3 % of the time over it. The full run took 2.1 hours on 12 cores.

### Q1. How much lower is p_imp at a fixed copper area?

Mean p_imp, 1,000 shots per impact and basis:

| Copper | Uniform | Best family | Optimised | Optimised / uniform | Optimised / best family |
|---|---|---|---|---|---|
| 5 % | 0.820 (0.817 to 0.823) | 0.819 (0.816 to 0.823) | 0.823 (0.820 to 0.827) | 1.005 (0.999 to 1.010) | 1.005 (0.999 to 1.011) |
| 10 % | 0.823 (0.820 to 0.826) | 0.822 (0.819 to 0.826) | 0.800 (0.773 to 0.820) | 0.972 (0.939 to 0.997) | 0.973 (0.938 to 0.998) |
| 20 % | 0.770 (0.756 to 0.785) | 0.755 (0.741 to 0.769) | 0.728 (0.696 to 0.759) | 0.946 (0.903 to 0.987) | 0.965 (0.919 to 1.009) |
| 32 % | 0.576 (0.534 to 0.620) | 0.534 (0.513 to 0.555) | 0.531 (0.514 to 0.549) | 0.922 (0.868 to 0.983) | 0.994 (0.971 to 1.018) |

Across the four budgets the optimised map's p_imp is 0.922 to 1.005 times that of uniform copper and 0.965 to 1.005 times that of the best family. No copper gives 0.824 (0.820 to 0.827), and the full island grid at 64 % gives 0.217 (0.170 to 0.268). "Best family" is the member the surrogate scores best at that budget, then decoded like the other layouts: a centred square at 5 and 10 % and discs around the qubits at 20 and 32 %.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="examples/pareto_dark.png">
  <img src="examples/pareto_light.png" alt="Two panels of mean p_imp against copper area on one scale. Left: the surrogate's estimate for uniform copper, the best family and the optimised map from 1 to 64 % of the die, near 0.76 at low coverage and falling to 0.05 at 64 %, with the optimised map below the other two from 5 to 50 %. Right: the decoded means with 95 % intervals at 5, 10, 20 and 32 %, from about 0.82 down to 0.53, under a dashed no-copper line at 0.82, and the full island grid at 64 % at 0.22.">
</picture>

The surrogate (left) is what the optimiser sees. At 10, 20 and 32 % it orders the three layouts as decoding does (right), but its values are far lower at high coverage, so only the decoded values are results.

### Q2. Logical failure against absorbed energy

The energy objective is the mean phonon energy that the qubit electrodes absorb. It weighs every qubit alike and knows nothing about the code.

| Copper | Share of the copper in a different place | p_imp, energy map / logical map |
|---|---|---|
| 5 % | 80 % | 1.000 (0.995 to 1.007) |
| 10 % | 73 % | 1.027 (1.001 to 1.062) |
| 20 % | 47 % | 1.033 (0.989 to 1.081) |
| 32 % | 19 % | 0.996 (0.959 to 1.031) |

The share is the part of the copper area that would have to move to turn one map into the other. The maps differ most at low budgets, where the energy map spreads copper thinly near every qubit and the logical map gathers it in one block; after decoding, only the 10 % difference is larger than the noise.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="examples/coverage_dark.png">
  <img src="examples/coverage_light.png" alt="Eight copper coverage maps of the 10 mm die with the 49 qubits marked. Top row, optimised for logical failure: at 5 and 10 % the copper fills one corner, at 20 % a band over the upper half of the qubit array, and at 32 % most of the array. Bottom row, optimised for absorbed energy: a thin layer near every qubit at 5 and 10 %, and at 20 and 32 % thick copper around the outer qubits with thinner copper between the inner ones.">
</picture>

### Q3. How do the answers change with copper thickness, die size and code distance?

One change at a time from the reference chip, plus recombination ten times slower (r = 1/(100 ns) against 1/(10 ns)), at 10 and 32 % copper. Each variant gets its own window and optimised maps, and at distance 3 its own surrogate fit; each is decoded with 500 shots per impact and basis, and the reference rows repeat the main study (1,000 shots).

| Variant | Window, rounds | Baseline P_L | Copper | Uniform | Best family | Optimised | Optimised / uniform | Optimised / best family |
|---|---|---|---|---|---|---|---|---|
| Reference | 766 | 0.113 | 10 % | 0.823 (0.820 to 0.826) | 0.822 (0.819 to 0.826) | 0.800 (0.773 to 0.820) | 0.972 (0.939 to 0.997) | 0.973 (0.938 to 0.998) |
| Reference | 766 | 0.113 | 32 % | 0.576 (0.534 to 0.620) | 0.534 (0.513 to 0.555) | 0.531 (0.514 to 0.549) | 0.922 (0.868 to 0.983) | 0.994 (0.971 to 1.018) |
| Copper 0.5 µm thick, not 10 µm | 766 | 0.114 | 10 % | 0.824 (0.820 to 0.830) | 0.827 (0.822 to 0.832) | 0.822 (0.817 to 0.828) | 0.998 (0.989 to 1.006) | 0.995 (0.986 to 1.003) |
| Copper 0.5 µm thick, not 10 µm | 766 | 0.114 | 32 % | 0.808 (0.801 to 0.814) | 0.807 (0.801 to 0.813) | 0.786 (0.767 to 0.803) | 0.973 (0.951 to 0.993) | 0.974 (0.949 to 0.995) |
| 20 mm die | 1,358 | 0.185 | 10 % | 0.553 (0.489 to 0.619) | 0.363 (0.335 to 0.392) | 0.347 (0.312 to 0.382) | 0.628 (0.581 to 0.681) | 0.957 (0.905 to 1.016) |
| 20 mm die | 1,358 | 0.185 | 32 % | 0.146 (0.084 to 0.215) | 0.056 (0.023 to 0.096) | 0.053 (0.021 to 0.091) | 0.365 (0.207 to 0.499) | 0.947 (0.714 to 1.185) |
| Distance 3 | 237 (capped) | 0.250 | 10 % | 0.995 (0.987 to 1.003) | 1.001 (0.993 to 1.009) | 0.971 (0.942 to 0.992) | 0.975 (0.945 to 0.998) | 0.970 (0.940 to 0.993) |
| Distance 3 | 237 (capped) | 0.250 | 32 % | 0.783 (0.737 to 0.831) | 0.652 (0.611 to 0.694) | 0.643 (0.604 to 0.683) | 0.821 (0.782 to 0.859) | 0.986 (0.958 to 1.015) |
| Recombination r = 1/(100 ns), not 1/(10 ns) | 766 | 0.112 | 10 % | 0.823 (0.818 to 0.829) | 0.821 (0.815 to 0.827) | 0.799 (0.771 to 0.819) | 0.970 (0.935 to 0.997) | 0.973 (0.940 to 0.999) |
| Recombination r = 1/(100 ns), not 1/(10 ns) | 766 | 0.112 | 32 % | 0.582 (0.540 to 0.625) | 0.536 (0.515 to 0.556) | 0.537 (0.519 to 0.556) | 0.924 (0.872 to 0.986) | 1.003 (0.977 to 1.029) |

- Thinner copper: 0.5 µm absorbs 0.362 of the phonons that hit it, against 0.736 for 10 µm, so 32 % of thin copper absorbs about as much per hit as 16 % of thick copper. At 10 % every layout stays at the saturated value, and at 32 % the optimised map is 3 % below uniform copper (0.973, 0.951 to 0.993), against 8 % with 10 µm.
- A 20 mm die: the window grows to 1,358 rounds and the baseline P_L to 0.185. The optimised map is 37 % below uniform copper at 10 % and 63 % below at 32 %, and within the noise of the best family at both budgets.
- Distance 3: the baseline reaches the 0.25 cap at 237 rounds, before the burst has decayed, so the window stops there, and a fully random qubit gives p_imp 1 rather than 0.82. Compare the ratios with distance 5, not p_imp. The optimised map is 18 % below uniform copper at 32 % (0.821, 0.782 to 0.859), against 8 % at distance 5, and within the noise of the best family; at 10 % it is 2 % below uniform copper and 3 % below the best family.
- Ten times slower recombination barely moves the results: at 32 % the optimised map is 8 % below uniform copper (0.924, 0.872 to 0.986), as on the reference chip (0.922).

### Q4. Phonons on their first flight

Back-side copper cannot catch a phonon that flies straight from the impact to an electrode. Decoding the optimised maps again without the first-flight term (500 shots) gives its share of p_imp:

| Copper | First-flight share of the optimised map's p_imp |
|---|---|
| 5 % | 0.6 % (−0.1 to 1.4 %) |
| 10 % | 0.5 % (−0.2 to 1.2 %) |
| 20 % | 0.3 % (−0.6 to 1.2 %) |
| 32 % | 2.9 % (1.4 to 4.5 %) |

The rest comes from phonons that reach the electrodes after bouncing between the faces, which copper can catch.

### Impact energy

The 10 % map optimised at 100 keV, against uniform 10 % copper (500 shots at the other energies):

| Impact | Uniform | Optimised | Optimised / uniform |
|---|---|---|---|
| 30 keV | 0.755 (0.740 to 0.770) | 0.753 (0.703 to 0.795) | 0.997 (0.934 to 1.050) |
| 100 keV | 0.823 (0.820 to 0.826) | 0.800 (0.773 to 0.820) | 0.972 (0.939 to 0.997) |
| 300 keV | 0.823 (0.818 to 0.827) | 0.821 (0.814 to 0.826) | 0.998 (0.988 to 1.006) |
| 1,000 keV | 0.826 (0.821 to 0.832) | 0.820 (0.816 to 0.825) | 0.993 (0.984 to 1.002) |

The gain shows only at the energy the map was optimised for. Above it both layouts leave the qubit random, and at 30 keV the optimised map does no better than uniform copper.

### The surrogate's acceptance test

The optimiser does not decode. It uses a surrogate F, fitted to Stim runs of one noisy round between noiseless ones, that maps each qubit's flip probability to logical failure per round. The design required the surrogate's p_imp to rank the 1,152 decoded (layout, impact) pairs with a Spearman correlation of at least 0.9 and to pick the decoder's best layout at every budget, and named three fallbacks in order: refit F on 1,600 maps, free its exponent, and replace instant injection inside the optimiser with the time-resolved model. [validation/acceptance.py](validation/acceptance.py) scores all of them on the same decoded values:

| Surrogate | Spearman, 18 layouts | Spearman, 10 unsaturated layouts | Same best layout as the decoder |
|---|---|---|---|
| Fit on 400 maps (used by the optimiser) | 0.811 | 0.947 | at 10 and 20 %, not at 5 or 32 % |
| Refit on 1,600 maps | 0.811 | 0.948 | the same |
| Free exponent, 1,600 maps | 0.802 | 0.951 | the same |
| Time-resolved model | 0.807 | 0.946 | the same |

None passed, so the optimiser keeps the 400-map fit. The time-resolved model was checked forward only. It ranks the decoded layouts no better than the surrogate (0.807 against 0.811), so its adjoint was not built.

The test could not have passed at these shot counts. Eight of the 18 layouts (no copper, all four 5 % layouts, and the uniform, family and energy maps at 10 %) leave the logical qubit random on almost every impact: their mean P_L is 0.750 against 0.75 for a random qubit, and the spread of their p_imp is what binomial shot noise predicts (variance ratio 0.982). Ranks inside that block are noise; the surrogate's correlation with them is 0.025. If the true p_imp were exactly an increasing function of the surrogate's, redrawing the shots would give a Spearman of 0.84 (0.83 to 0.86) over all layouts and 0.98 over the unsaturated ones. So among the unsaturated layouts the surrogate falls a little short of an exact ranking, and over all layouts no model could be expected to reach 0.9. The design fixed that threshold before the runs showed that nearly half the layouts would saturate. Both picks the surrogate misses are ties. The four 5 % layouts and no copper lie within the noise of each other, and at 32 % the decoder's pick, the energy map, is within the noise of the optimised one (paired ratio 0.996, 0.959 to 1.031).

The surrogate's absolute values are far off. Fitted to one noisy round at a time, it puts the baseline 8 to 9 times too low per round, and it predicts p_imp 0.20 for the 32 % optimised map where decoding gives 0.53. The optimiser uses it only to rank layouts; every result above comes from decoding.

## Validation

[validation/README.md](validation/README.md) has the details. The pass rules were fixed in the design before any script ran.

| Check | Reference | phonontrap | Verdict |
|---|---|---|---|
| V0: phonon lifetime on Iaia's chip without copper | about 60 µs (Iaia) | 55.8 to 55.9 µs | pass |
| V1: qubit dose without copper over dose with 64 % copper islands | more than 20 (Iaia) | 1,019 to 9,803 | pass |
| V2: poisoned footprint of a 100 keV gamma on Yelton's chip | with copper at most 3 mm and gone within 100 µs; without back metal the whole chip, recovered after about 150 µs (Yelton) | 4.7 mm, gone at 91 µs; the whole line, gone at 263 µs | pass |
| V3: peak quasiparticle density above a 100 keV gamma | 6 × 10⁻⁴ (Yelton) | 3.8 × 10⁻⁴ | pass |
| V4: dose on the NbTiN side over the Al-trap side of Bargerbos's chip | 2 to 5, a lower bound (Bargerbos) | 2.54 and 5.69 | pass |
| V5: share of the burst penalty removed by 200 nm, 500 nm and 13 µm of back-side copper | 0.90, 0.96, 0.98 (Baity) | 0.990, 0.996, 0.997 | pass |
| Diffusion model against a ballistic Monte Carlo, qubits beyond 1 mm | the design's 20 % switch rule | worst far qubit off by 1.6 % (no copper) to 66 % (uniform 64 %) | D refitted; 5 of 6 cases still over 20 % |
| Surrogate's ranking of the decoded comparison | Spearman at least 0.9 and the decoder's best layout | 0.811; a different best layout at 5 and 32 % | fail |

The last two rows are not passes. Under copper the diffusion model reads up to 37 % high at qubits near where phonons meet the copper, and far from it up to 66 % low (31 % among the qubits whose dose the Monte Carlo knows to 5 %), probably because some phonons cross long distances in a single flight, which a local diffusion model cannot carry; [validation/README.md](validation/README.md) gives the per-case errors. The surrogate's failure is explained in [its acceptance test](#the-surrogates-acceptance-test) above.

## Limits

- One phonon band at 2Δ_Al. Real impacts release a spectrum that downconverts as it spreads, and copper absorbs high-frequency phonons faster.
- Phonons diffuse in two dimensions. The diffusion closure is fitted to a ballistic Monte Carlo; at the worst far qubit it is still off by 66 % under uniform 64 % copper, where the far doses are small and the Monte Carlo knows that one only to 10 %, and by 37 % under an optimised map's islands ([validation/README.md](validation/README.md)).
- Quasiparticles are one lumped density per electrode (Yelton Eq. 1), with no diffusion inside the films.
- The frequency shift is taken as holding still through each round, giving phase flips with probability sin²(φ/2), so past a phase of π more quasiparticles mean fewer phase flips. With T1 coupling on, T1 errors saturate first and this barely shows; in phase_limited it can decide a ranking, and the tool warns when a round passes π ([docs/theory.md](docs/theory.md#6-pauli-errors-per-round)).
- The baseline is decoherence only, T1 = 100 µs and T2 = 200 µs, applied once per round. There are no gate, readout or leakage errors, so it is optimistic.
- The decoder knows the true burst, which no real decoder does. This is optimistic too.
- Back-side copper cannot stop the phonons that reach a qubit on their first flight from the impact (Q4).
- The surrogate's per-round error F is a loose fit (at distance 5 its worst training map is off by a factor of 11 to 16), and it puts the baseline 8 to 9 times too low per round. It failed its acceptance test, mostly because nearly half the decoded layouts are saturated, so it only steers the optimiser; every reported p_imp is decoded.
- No comparison with a measured chip. The checks are against published measurements and simulations of other chips.

## Related work

- Baity et al., arXiv:2602.06202: G4CMP-derived quasiparticle densities, per-cycle noise and Stim decoding of a distance-3 code; sweeps copper thickness and chip size with the metric ζ_c, reproduced here as V5. Their Sec. VI suggests machine-learning optimisation and active learning to search the design space for lower ζ_c.
- Yelton et al., arXiv:2402.15471: G4CMP simulation of phonon-mediated poisoning in qubit arrays with downconverting films; the film absorption model and V2, V3.
- Iaia et al., arXiv:2203.06586: copper islands on the back side that cut the pair-breaking phonon flux by more than a factor of 20; V0, V1.
- Bargerbos et al., arXiv:2207.12754: Al traps on half of the ground plane; V4.
- Hosseinkhani et al., arXiv:1706.09336: optimised quasiparticle-trap positions inside a single transmon.
- [Cogitan/radchain](https://github.com/Cogitan/radchain) (Apache-2.0): Geant4 deposits, G4CMP kernels and Stim decoding; it runs fixed trap-grid arms and does not optimise placement. No code was copied from it.
- Zhu and Hardavellas (Northwestern University), "Layout Co-Design for Radiation Mitigation and Modular Qubit Placement in Superconducting Quantum Chips", poster at RISQ26 (Madison, Wisconsin, June 2026): the abstract describes a study of where to place phonon and quasiparticle traps and a frequency-aware optimisation of qubit and coupler placement; no method, results or code were public in December 2026.

A search of arXiv and GitHub in December 2026 found no public tool that optimises where traps go across a chip against logical failure. phonontrap adds that step: an adjoint-gradient topology optimiser over a phonon model, scored by Stim decoding.

## Licence

MIT. See [LICENSE](LICENSE).
