# Validation

This folder holds six checks against published measurements and simulations (V0 to V5), a Monte Carlo check of the diffusion model (`mc_check.py`), the acceptance test of the optimiser's surrogate against the decoded comparison (`acceptance.py`) and a check of the cap on the decoding window (`window_cap.py`). The design fixed the pass rules before any script ran; `window_cap.py` has none. Each script writes its results to `results/`. Where a CSV has a `role` column, the rows that decide the verdict are marked `verdict` and the rest `reported`.

Run them from the repository root after `pip install -e .`:

```
python validation/v0_iaia_lifetime.py
python validation/v1_iaia_ratio.py
python validation/v2_yelton_footprint.py
python validation/v3_yelton_peak.py
python validation/v4_bargerbos_ratio.py
python validation/v5_baity_zeta.py
python validation/mc_check.py
python validation/acceptance.py
python validation/window_cap.py
```

V5 takes about an hour on 12 cores, `mc_check.py` about 12 minutes, `acceptance.py` about two minutes and `window_cap.py` about a minute; the others take under ten seconds each.

## Results

| Check | Published | Pass rule | Model | Verdict |
|---|---|---|---|---|
| V0: phonon lifetime on Iaia's chip without copper | Iaia: a recovery of about 60 µs | every qubit's decay time in 30 to 120 µs | 55.8 to 55.9 µs at the three qubits; slowest mode of the phonon operator 54.6 µs | pass |
| V1: dose without copper over dose with 10 µm Cu islands at 64 %, qubits 3.9 to 5.9 mm from the injector | Iaia: more than a factor of 20 | all six injector and qubit pairs at least 20 | 1,019 to 9,803 | pass |
| V2: poisoned footprint on the line through a 100 keV gamma at the centre of Yelton's chip | Yelton: with copper at most 3 mm, gone within 100 µs; with no back metal it fills the chip and recovers after about 150 µs | copper: 1.5 to 6 mm, gone at 50 to 200 µs; no metal: at least 90 % of the line, gone at 75 to 300 µs | copper: 4.7 mm, gone at 91 µs; no metal: the whole 8 mm line, gone at 263 µs | pass |
| V3: peak quasiparticle density above a 100 keV gamma, no back metal | Yelton: 6 × 10⁻⁴ | within a factor of 3 | 3.8 × 10⁻⁴ with the source at mid-depth | pass |
| V4: dose on the NbTiN side over the Al-trap side, Bargerbos's chip | Bargerbos: a factor of 2 to 5, called a lower bound | at least 2 for the near and the far pair | near 2.54, far 5.69 | pass |
| V5: share of the burst penalty that full back-side Cu of 200 nm, 500 nm and 13 µm removes, after Baity | Baity: 0.90, 0.96, 0.98 | order 13 µm ≥ 500 nm ≥ 200 nm, each within 0.10 | 0.990, 0.996, 0.997 | pass |

## Notes on each check

**V0.** Niobium absorbs nothing at the band energy, so on this chip the phonons leave only through the edges and the electrodes. The fitted decay time is 7 % below Iaia's 60 µs and 5 % above the 53 µs, L/(c_s p_wall), that a uniform fill would give from the edge loss alone.

**V1.** Iaia's number is a lower bound, so this check can confirm only the bound and the direction of the effect. The verdict compares each chip with and without copper at fixed geometry. Iaia's own comparison crosses two chips with different injectors; done that way the model gives 968 to 3,688. At D_factor 0.93 the same-chip ratios are 606 to 3,970.

**V2.** With copper the footprint is 4.7 mm, wider than Yelton's 3 mm but inside the pass range. The design had warned that a rough estimate put it near 7 mm, which would have failed. The no-metal recovery takes 263 µs against Yelton's 150 µs: inside the pass range, but 75 % slower. The impact sits at the centre of the cell that holds the die centre, 50 µm from it in x and y.

**V3.** The model's peak is 1.6 times below Yelton's. Yelton gives no depth, and the peak depends on it: 2.7 × 10⁻⁴ with the source three quarters of the way down and 9.0 × 10⁻⁴ a quarter of the way down. The first flight alone gives 2.1 × 10⁻⁴ of the 3.8 × 10⁻⁴. The near field is averaged over a cell, so the peak also depends on where in its cell the impact lies; the script puts it at the centre of the cell that holds the die centre.

**V4.** The Al traps are built from Bargerbos's figure: on the half of the ground plane at x < 3 mm, outside 0.34 mm discs around the qubits, at 67.5 % coverage so that the half's mean is the figure's 64.8 %. The verdict uses the back face glued to copper; a bare back gives 2.90 and 4.55, and D_factor 0.93 gives 2.18 and 4.26.

**V5.** The check uses Baity's 40 mm chip with a distance-3 code at 4 mm pitch and 64 muon strikes at scrambled Sobol points (seed 0). Each strike deposits 203.5 keV, the PDG minimum-ionising loss in 525 µm of silicon (Baity gives no energy). The 1,500 rounds are decoded one at a time by Protocol II and composed by Baity's Eq. 6. Without copper every one of the 64 strikes nearly scrambles the logical qubit: ζ_c per strike is 0.46 to 0.50 and the mean 0.478, close to the ceiling of 0.5, which under Eq. 6 a single scrambled round already reaches. Every film removes 99.0 % of the penalty or more. The order matches Baity's, but the 200 nm film does better than Baity found: 0.990 against 0.90, which uses 0.09 of the 0.10 tolerance. The bootstrap intervals over strikes are narrow (0.984 to 0.994 at 200 nm). At 100 and 400 keV, and with a 2 % edge loss, the verdict holds, with every film removing 0.978 to 0.997 of the penalty. With 16,384 shots no baseline round failed, so p_L without a strike is 0 here.

**D_factor.** Every preset uses a lateral diffusivity of 0.65 c_s d (D_factor 0.65), the Monte Carlo fit on baity2026. The Monte Carlo's per-case values run from 0.63 to 0.93, so V1, V2 and V4 also report results at 0.93. All their verdicts hold there too.

## Monte Carlo check

`mc_check.py` runs a ballistic phonon Monte Carlo on baity2026 (1 million phonons per case in 10 seeds) and compares the qubit doses with the diffusion model. Beyond 1 mm from the impact, on qubits whose Monte Carlo dose is known to 5 %, the worst and median errors are:

| Case | Worst | Median |
|---|---|---|
| no copper | 1.6 % | 0.7 % |
| uniform 64 % copper | 20.9 % | 9.7 % |
| uniform 64 %, explicit islands | 24.9 % | 12.1 % |
| optimised map, 10 % budget | 31.0 % | 2.2 % |
| optimised map, explicit islands | 37.0 % | 1.8 % |
| 64 % copper on the top face | 31.4 % | 6.3 % |

The 5 % filter is chosen here, so that the switch rule would not follow noise. Under uniform 64 % copper it leaves out 29 of the 47 far qubits, and the model misses some of those by much more than the noise: over all 47 the worst error there is 66 %, at 4.6 mm, where the Monte Carlo knows the dose to 10 % (the model reads 0.34 of it, 6.6 standard errors low). `mc_check.py` prints both figures for every case.

Within 1 mm the ratio of model to Monte Carlo dose is 0.92 to 1.18, so the first-flight term stays and no tabulated near-field kernel is needed.

The design's rule switched the model to the Monte Carlo's effective D when the far field was off by more than 20 %. That was done (0.65), and five cases still exceed 20 % at their worst qubit. Under copper the Monte Carlo dose falls faster than the model's near where phonons meet the copper and slower far from it. A likely cause is that some phonons cross long distances in a single flight, which a local diffusion model cannot carry. The model reads high where phonons first meet the copper (1.09 to 1.17 at the four qubits 1.1 mm from the impact under uniform 64 %, with or without explicit islands; 1.20 to 1.37 at five qubits inside or beside the optimised map's copper block) and low farther out (0.75 to 0.79 at 3 mm under uniform 64 %, down to 0.34 at 4.6 mm among the qubits the filter leaves out; 0.69 at 7.6 mm on the top face). On the same far qubits, the median qubit's median arrival time in the model is within 2 % of the Monte Carlo's, except under uniform 64 %, where the model is 20 to 22 % late.

## Surrogate acceptance

`acceptance.py` scores the optimiser's surrogate on the main comparison's 1,152 decoded (layout, impact) pairs, without new decoding (theory Section 16). The design asked for a Spearman correlation of at least 0.9 and the decoder's best layout at every budget, and named three fallbacks to try in order.

| Surrogate | Spearman | Unsaturated layouts only | Same best layout as the decoder | Verdict |
|---|---|---|---|---|
| Fit on 400 maps, used by the optimiser | 0.811 | 0.947 | at 10 and 20 %, not at 5 or 32 % | fail |
| Refit on 1,600 maps | 0.811 | 0.948 | the same | fail |
| Free exponent, 1,600 maps | 0.802 | 0.951 | the same | fail |
| Time-resolved model, forward only | 0.807 | 0.946 | the same | fail |

`acceptance_checks.csv` shows why no form could pass. Eight of the 18 layouts are saturated: their mean P_L is 0.750 where a random logical qubit gives 0.75, and their p_imp varies as binomial shot noise predicts (variance ratio 0.982). Within them the saved fit's Spearman is 0.025. If the true p_imp were an increasing function of the surrogate's, the surrogate would rank every layout exactly and still score only 0.84 (0.83 to 0.86) against redrawn shots over all layouts, below the 0.9 the test asks for; over the unsaturated layouts it would score 0.98. The fit's baseline is also too low: 1.7 × 10⁻⁵ per round in the Z basis and 2.1 × 10⁻⁶ in X, where the decoded 766-round baseline implies 1.5 × 10⁻⁴ and 1.9 × 10⁻⁵.

## Window cap at distance 3

The design keeps the baseline P_L at or below 0.25 over the window (theory Section 8). `window_cap.py` sets the cap two ways on baity2026 at distance 3, where it binds, and decodes the baseline over each window (Protocol I, 200,000 shots per basis):

| Per-round ε from | ε (Z, X) | Window | P_L by Eq. 6 | P_L decoded |
|---|---|---|---|---|
| Protocol II, one noisy round between noiseless ones | 3.6 × 10⁻⁴, 1.6 × 10⁻⁴ | 607 rounds | 0.250 | 0.457 (0.454 to 0.460) |
| the baseline decoded over 300 rounds, as the comparison uses | 1.09 × 10⁻³, 2.8 × 10⁻⁴ | 235 rounds | 0.250 | 0.248 (0.246 to 0.251) |

Protocol II understates the long-run rate about threefold in the Z basis, so its window would let the baseline fail 46 % of the time. The comparison's own distance-3 study runs the same rule with other seeds and caps its window at 237 rounds, over which the decoded baseline P_L is 0.250 (0.248 to 0.253). The two rounds between 235 and 237 are shot noise in ε.
