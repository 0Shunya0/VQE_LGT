# Revision notes (v2 of arXiv:2609.30496)

Decisions that later phases must follow. Values quoted here are for orientation; scripts read them from `results/v2/`.

## Level crossings (decided 2026-12-17)

All boundary-dependent work reads the crossings from `results/v2/phase1_ksweep.json`, never v1 values.

| N | crossings at x = 16 |
|---|---|
| 2 | ±3.9456 |
| 3 | ±2.8628 |
| 4 | ±2.4573, ±6.3648 |
| 5 | ±2.0481, ±5.4083 |
| 6 | ±1.7852, ±4.9289, ±7.0738 |

- **Why:** v1 put odd N in the wrong charge sector, so its N = 3 boundary was wrong.
- At odd N and K != 0 the neutral energies depend on the site-origin choice (origin n = 0).
- Within a flavor sector E(K) = E_sector(0) + 8 N0 K at x = 16. The N = 3 branches have slopes 8 in (1,1) and 0 in (0,2).
- Phase 2 reference-state study: centre the K windows on |K| = 2.8628 (N = 3) and on both 2.4573 and 6.3648 (N = 4).

## Phase 5: noise at the crossing (redesigned 2026-12-17)

This replaces the 13-point K grid. There is no K sweep at all: for any fixed circuit state E(K) is exactly linear in K
with slope 8 <N0> (at x = 16), with or without postselection, so E(0) and <N0> contain everything a sweep would show.

- **Primary observable:** the noisy estimate of the N = 3 crossing K_c between the branches A = (1,1) and B = (0,2), from
  energies at K = 0, with bootstrap confidence intervals.
- **Three postselection levels:** none, total number, full (N0,N1). Report the kept-shot fraction for each.
- **Estimator, full (N0,N1) postselection:** K_c = (E_B - E_A) / 8, exact because N0 differs by exactly one.
- **Estimator, no postselection and total-number postselection:** K_c = (E_B - E_A) / (8 (<N0>_A - <N0>_B)), with the
  measured <N0>, because leakage moves N0 away from its integer values.
- **N = 4 inner crossing:** same design with A = (2,2), B = (1,3).
- **Mixed-state reference slopes:** N = 3: 12 (full space), 8 (neutral-projected). N = 4: 16 for both.
- **The N = 4 central slope is noise-blind:** the exact slope of the (2,2) branch is also 16, so that slope cannot show
  noise. At N = 3 the same holds for the (1,1) branch against the neutral-projected reference (both 8).

## DMRG convergence policy (decided 2026-12-17)

- Every miss of a target is flagged per point: energy change over the last two bond dimensions below 1e-8, and
  |E - E_ED| below 1e-9 where ED exists.
- A point that misses at its largest bond dimension also reports E extrapolated linearly in the variance over the last
  2-3 bond dimensions, with error |E_extrap - E_last|.
- Phase 2 HF error map: a point is usable if its DMRG error is at most 1% of E_HF - E_DMRG. Report both numbers.

## Phase 3: LUCJ on the UHF seed (decided 2026-12-21)

- **Ansatz.** The UHF determinant of Phase 2, then L layers of ffsim's spin-unbalanced UCJ operator
  (`schwinger/lucj.py`), with a final orbital rotation. Flavor 0 is alpha. Orbital rotations are general unitaries,
  N^2 real parameters per flavor. Two patterns: full (all pairs) and local (same-site inter-flavor plus
  nearest-neighbour same-flavor).
- **Gradient.** An exact adjoint gradient, checked against finite differences. A finite-difference gradient would cost
  about n_params energy evaluations, up to 7,000 at N = 12, L = 12.
- **Compute tiers.** One gradient at N = 12 costs 0.74 s per layer on one core. With all cores loaded, this 12-core
  laptop delivers about 5 single-core equivalents. The literal grid at N = 12 (8 restarts, L = 1..12, iterations run
  to the 1e-6 target, 2 sectors, 4 x, 2 patterns) is of order 1e4 core-hours. The run therefore uses tiers:
  - N <= 8: full protocol, cap 2000 iterations.
  - N = 9, 10: full protocol, cap 1000.
  - N = 11: L <= 8, x in {1, 2, 16}, 8 cold starts at L <= 2 only, cap 800.
  - N = 12: L <= 4, x in {1, 2, 16}, 8 cold starts at L <= 2 only, cap 600.

  At every L, every start (8 cold, plus the warm start from L - 1) is screened for 100-200 iterations, and the
  lowest is continued to the cap. Exact values live in `phase3_lucj.json` meta.tiers.
- **Line connectivity: the requested test cannot pass.** The test "the local pattern compiles with no SWAPs on a
  line" is impossible as specified. The local pattern's interaction graph is a ladder: two flavor lines plus same-site
  rungs. It contains the 4-cycle a_p - a_p+1 - b_p+1 - b_p, and a path has no cycles, so no qubit order on a line
  makes every gate nearest-neighbour.
  - `tests/test_phase3.py` keeps the line test as a strict xfail.
  - It proves the obstruction (`test_local_interaction_graph_is_a_ladder`).
  - It checks with VF2Layout that the local pattern needs no SWAPs on the ladder, while the full pattern does.
  - CX counts are reported on the line (SWAPs included, as requested), all-to-all, and the ladder.
- **Correction (2026-12-23): the ladder is square-lattice connectivity, not heavy-hex.** IBM heavy-hex has no
  4-cycles, so the ladder (which contains a_p - a_p+1 - b_p+1 - b_p) does not embed in it either: the local pattern
  is SWAP-free only on a square lattice. Earlier wording ("heavy-hex / square style") was wrong; the docstring of
  `scripts/phase3_gates.py` still carries it, left unedited so that the script still matches the code hash recorded
  in `phase3_gates.json`.
  - A third pattern, ffsim's heavy-hex LUCJ, is added in `schwinger/ansatze.py` (`LUCJPairs`, pattern `heavyhex`):
    same-flavor nearest neighbours as in `local`, inter-flavor pairs (p, p) only for p % 4 == 0. It is kept out of
    `lucj.py` so the Phase 3 code and its cache hash are unchanged.
  - `scripts/phase4_gates.py` -> `results/v2/phase4_gates.json`: CX counts of all three patterns on a heavy-hex
    coupling map (FakeMarrakesh's), the heavyhex pattern also on line, ladder and all-to-all, and SWAP-free checks.
- **Future work, not done:** transfer of the LUCJ circuits to MPS (DMRG-seeded or MPS-simulated LUCJ at N > 12).

## Phase 4: ansatz comparison, penalty, gradients (run 2026-12-24)

- **Matching.** HW and v1 depths are matched to LUCJ local L = 1 separately on parameter count, line CX and heavy-hex
  CX. 50 restarts, L-BFGS, cap 2000 iterations. At N = 6 most LUCJ restarts stop at the cap, so their errors are upper
  bounds.
- **Error metric.** Relative to |E0|, except where |E0| < 1e-8 (N = 3, x = 1, K_c), where it is absolute
  (`error_metric` in the JSON).
- **Signed errors.** HW is not number conserving. A negative HW error at K_c means leakage into Q_tot != 0, not success.
- **Penalty threshold.** lambda_c = max(0, max_{q != 0} (E0(0) - E0(q)) / q^2) for a penalty lambda Q_tot^2, exact
  because [H, Q_tot] = 0. It bounds the exact ground state only; an imperfectly optimized HW state can leak above it.
- **DLA.** LUCJ is computed inside the flavor sector. HW does not conserve charge, so it has no sector to restrict to
  and its DLA is on the full space.

## Phase 5: noise study (run 2026-12-24, simulation only)

- **Measurement.** 3 circuits per energy (z, even hops, odd hops). Hop pairs are diagonalized by Givens rotations, so
  N0 and N1 are available from every shot and every circuit can be postselected.
- **ZNE.** Exponential fit at 1, 3, 5, applied to the kept numerator and the kept weight separately; ratios are formed
  after extrapolation. The first version extrapolated the postselected ratio and was biased. **It was replaced after
  its results had been seen**; all quoted numbers are from the second version.
- **Two stacks.** `ideal` amplifies the noise model directly, which a sampler job cannot do. `sampler` allows only
  gate folding. Quote `sampler` for anything about hardware feasibility.
- **Best stack** is the lowest median |K_c error| over x = 16, L >= 1 and the two realistic models. It is chosen on the
  same cases it is quoted for, and differences between the top entries are not meaningful.
- **Limits of the models.** Aer idle noise is Markovian, so DD cannot show a benefit. Readout mitigation is a tensored
  confusion inversion, not the mthree library or TREX.
- **Not done:** the two-site validation against published hardware data. No published numbers are in the repo.
  `scripts/melzer_check.py` runs it once `docs/melzer_hardware.md` is added (table format in its docstring).

## Phase 5b: crossover against Hartree-Fock, gradients near the UHF point (run 2026-12-25 to 28)

- **Prediction.** Predicted K_c error = |noiseless ansatz error| + |noise error|. Noise error = a (p n_CX)^b, with n_CX the
  compiled CX count at each N, fitted to the exact Phase 5 simulations at N = 3, 4 and capped at 1. Perfect readout
  mitigation and infinite shots are assumed.
- **The law failed its held-out test.** Exact simulations at N = 5, 6 (`phase5b_holdout.json`) were compared with the fit's
  95 % scatter. Only 29 % (no ZNE) and 71 % (folding) of the points fell inside it without postselection, and 21 % and 93 %
  with full postselection. The signed noise error passes through zero as N, L and x change, so its size does not follow a
  power law closely.
- **Changed after that test.** The fit was kept; the band was widened to cover the held-out misses, and the exact points
  were drawn on the figure. The curves give the scale of the noise error, not its value.
- **Result is a window, not one N.** Noisy LUCJ can beat HF only while the HF error has grown and the circuit is still
  short. At larger N the noise error overtakes HF again.

N range where the predicted error is below the HF error, N <= 12 (in brackets: at the pessimistic edge of the band).
Configurations not listed have none.

| x | L | pattern | p | no ZNE, postselected | no ZNE, not postselected | folding, postselected | folding, not postselected |
|---|---|---|---|---|---|---|---|
| 1 | 1 | local | 0.001 | 2-10 (2-9) | 2-11 (5-7) | 2-12 (2-11) | 2-12 (2-12) |
| 1 | 1 | local | 0.003 | none | none | 2-7 (2) | 2-12 (2-10) |
| 1 | 1 | local | 0.01 | none | none | none | 5-7 (none) |
| 1 | 1 | heavyhex | 0.001 | 2-10 (2-8) | 2-10 (6) | 2-12 (2-10) | 2-12 (2-12) |
| 1 | 1 | heavyhex | 0.003 | 2 (none) | 2 (none) | 2-6 (2) | 2-12 (2-10) |
| 1 | 1 | heavyhex | 0.01 | none | none | 2 (none) | 6 (none) |
| 1 | 2 | local | 0.001 | 5-8 (5-6) | 5-9 (none) | 2-11 (2-8) | 2-12 (2-12) |
| 1 | 2 | local | 0.003 | none | none | 2 (2) | 2-12 (5-8) |
| 1 | 2 | heavyhex | 0.001 | 4-7 (6) | 4-8 (2) | 2-10 (2-8) | 2-12 (2-12) |
| 1 | 2 | heavyhex | 0.003 | none | none | 2 (2) | 2-12 (5-7) |
| 2 | 1 | local | 0.001 | 2 (2) | 2 (none) | 2-12 (5-9) | 2-12 (5-12) |
| 2 | 1 | local | 0.003 | none | none | 2-3 (2) | 5-12 (2) |
| 2 | 1 | heavyhex | 0.001 | 2 (2) | 2 (none) | 5-12 (6-8) | 5-12 (5-12) |
| 2 | 1 | heavyhex | 0.003 | none | none | 2-3 (2) | 6-12 (2) |
| 2 | 2 | local | 0.001 | none | none | 5-9 (2-3) | 2-12 (6-12) |
| 2 | 2 | local | 0.003 | none | none | 2 (none) | 7-12 (none) |
| 2 | 2 | heavyhex | 0.001 | 2 (none) | 2 (none) | 5-7 (2-3) | 2-12 (6-12) |
| 2 | 2 | heavyhex | 0.003 | none | none | 2 (none) | 9-10 (none) |

- **x = 16: no window** for any p, stack, pattern or L up to N = 12. The HF error there is 0.19 % at N = 12.
- Windows at N = 2-4 mean little: the HF error is about 1 % there because it changes sign between N = 3 and 4.
- The central windows for folding without postselection are the least reliable: exact points scatter from 0.02 to 1.96
  times the prediction.
- **Gradient near UHF.** 200 points in a ball of radius r (norm of the whole parameter vector). The gradient vanishes at the
  UHF point, so the variance grows as r^2 and is much smaller than at random initialization for small r. Its raw decay with N
  is slow: about N^-0.6 to N^-0.7 at x = 1 and N^-1.15 at x = 16. Divided by the squared spectral width it still falls
  exponentially at x = 1 (rate 0.98 per site) and as N^-3.4 at x = 16. HW at random initialization decays exponentially,
  raw, at 0.59 (L = 1) and 0.84 (L = 2) per site at x = 16.

## Phase 6: IBM scripts (written 2026-12-26 to 28, never run on hardware)

- **Estimator interface.** qiskit-ibm-runtime 0.52.1 learns the PEA noise in a separate NoiseLearnerV3 job. Plan A therefore
  sends three jobs. The submission path is tested offline against stubs that run the package's real client-side checks; it
  has not been tested against the service.
- **Cost.** Plan A needs 15 (Heron) or 17 (Nighthawk) learned layers, about 80 % of its 1301 s or 1441 s.
- **Dry-run limits.** The Plan A dry run scales the fake device's noise directly, i.e. it assumes perfect noise learning.
  The package states that FakeNighthawk's error values are not typical of a real Nighthawk.
- **x = 16 cannot show an advantage.** The HF error of K_c is 0.025 % (N = 3) and 0.003 % (N = 4), far below the dry-run
  errors of 0.1-9 %. At x = 16 the plans test noise handling only. `--x 1` has HF errors of 1.2 % and 2.4 %.

## Old versus new: complete list for the response letter

Paths are in `results/v2/` unless given in full.

**Model and exact results**

1. **Odd-N charge sector.** v1 used half filling, which at odd N has total charge +1. Now N_0 + N_1 = 2 floor(N/2), the
   neutral sector. All odd-N results change. (`phase0_foundations.json`)
2. **K = 0 energies at x = 16 (Table II).** N = 3: -43.566 -> -44.0350. N = 5: -84.090 -> -84.8686. Even N is unchanged
   (N = 2: -30.5644, N = 4: -68.5764, N = 6: -107.3030). (`phase0_foundations.json`, `phase1_ed.json`)
3. **Site origin.** v1 did not state one. Now zero background charge on site n = 0. Odd-N energies at K != 0 depend on it.
4. **Mass.** Lattice mass zero is not the chiral limit at finite spacing: with the additive mass shift it is
   m/g = 1/(4 sqrt(x)), 0.0625 at x = 16.
5. **N = 3 boundary at x = 16.** 5.571 -> 2.8628. (`phase1_ksweep.json`)
6. **N = 4 crossings at x = 16.** v1 quoted only the outermost, 6.36, and stated that others exist. Both 2.4573 and 6.3648
   are now reported; the outermost value did not change.
7. **System sizes and couplings.** v1: exact results for N <= 6 at x = 16. Now exact diagonalization for N <= 14 and DMRG up
   to N = 60, at x = 1 to 32. Two of 78 DMRG points, (N, x) = (50, 32) and (60, 32), miss the bond-dimension target and
   are flagged. (`phase1_validation.md`)

**The v1 ansatz**

8. **It is a Slater-determinant circuit.** Every v1 optimum behind Tables IV and V has natural occupations 0 or 1 to 2e-15,
   and converged energies equal the Hartree-Fock energy. Tables IV and V are therefore Hartree-Fock energies or worse.
   (`phase2_v1_slater.json`)
9. **The p/d >= 1 rule (Eq. 6) is withdrawn.** The circuit reaches its optimum, the HF energy, at L = 2, 2, 4, 4, 6 for
   N = 2..6, against rule values 1, 2, 5, 14, 41. No L brings it below HF.
10. **Table IV values not reproduced.** N = 2, L = 1: 49.26 % printed, 55.60 % on rerun. N = 3, L = 1: 28.81 % printed,
    33.26 % on rerun. N = 4, L = 4: the manuscript prints -68.542 (0.05 %), `results/precomputed_N456.json` has -67.8955;
    the rerun gives -68.5420.
11. **Table V and the "one extra layer near the boundary" rule are replaced.** The third layer only brings the circuit to
    the HF energy; the remaining 0.08 % at K = 4.5 is the HF error. The layer count depends on the reference state, from 1
    to 5 in the same window. (`phase2_refstates.json`)

**New: Hartree-Fock baseline and LUCJ**

12. **Hartree-Fock error of the inner crossing K_c.** At N = 12 HF is 14.2 % (x = 1), 11.2 % (x = 2) and 0.19 % (x = 16) too
    high. At N = 60 it is 18.9 %, 24.8 % and 21.8 % too high. v1 had no ansatz beyond HF and could not improve on this.
    (`phase2_kc.json`)
13. **LUCJ on the UHF state.** K_c within 1 % of exact for N <= 12 at L = 2 (full pattern) and L = 3 (local pattern). At
    L = 4: within 0.02 % (full); within 0.5 % at x = 1 and 0.19 % at x = 2 (local). (`phase3_summary.json`)
14. **Hardware connectivity.** The local pattern needs no SWAPs on a square lattice only. ffsim's heavy-hex pattern needs
    none on heavy-hex for N <= 4 as laid out here. (`phase4_gates.json`)

**Hardware-efficient ansatz, penalty, gradients**

15. **Ansatz comparison.** v1 compared at chosen depths. Now depths are matched on parameter count and on CX count, with 50
    restarts. A hardware-efficient energy below the exact neutral energy is charge leakage, not accuracy. At N = 6 most
    LUCJ restarts stop at the iteration cap, so those errors are upper bounds. (`phase4_ansatz.json`)
16. **Penalty strength.** Now an exact threshold: 14.57 at v1's Fig. 4 point (N = 2, x = 16, K = -14); 16.51, 10.91, 8.42 at
    K_c for N = 2, 4, 6 (x = 16); zero for odd N at K_c and for every N tested at K = 0. (`phase4_penalty.json`)
17. **Gradient variance.** v1 credited charge conservation for the slow decay. The cause is instead the small algebra of a
    free-fermion circuit (DLA dimension 15, 35, 63 for N = 2, 3, 4), which also keeps it at or above HF. LUCJ conserves
    charge too, but its algebra is the largest possible in the flavor sector at N <= 4 and its variance falls much faster.
    (`phase4_dla.json`, `phase4_gradvar.json`)
18. **Initialization at UHF (new).** The gradient is zero at the UHF point and its variance nearby grows as r^2; its raw
    decay with N is slow. (`phase5b_gradvar.json`)

**Noise and hardware**

19. **N = 3 noise grid and Table VIII withdrawn.** The grid K in [4, 7] lies entirely in the (0,2) sector and crosses no
    transition, so the slope suppression, retained-fraction and boundary ZNE-residual results have no transition to refer to.
20. **Table X.** Its points K = 0, 1.25, 2.5 are not at the outer boundary; 2.5 lies just past the inner crossing 2.4573. The
    N = 4 noise result is now the noisy estimate of that crossing.
21. **New noise observable.** K_c from noisy energies of its two branches, with confidence intervals, for depolarizing,
    thermal and device noise. With readout mitigation and no postselection the median |K_c error| over 24 cases is 1.4 %,
    2.9 % and 9.1 % at p = 0.001, 0.003 and 0.01, and 0.4 %, 1.1 % and 2.4 % with folding ZNE. (`phase5_kc.json`)
22. **ZNE method changed after results were seen.** The first version extrapolated the postselected ratio and was biased.
    All quoted numbers extrapolate numerator and weight separately.
23. **Noisy LUCJ against Hartree-Fock (new).** Predicted to help at x = 1 for p = 0.001, and at x = 2 mainly with ZNE. Never
    at x = 16 for N <= 12. At p = 0.01 almost never. The scaling law behind this failed its held-out test and gives only the
    scale of the error; see Phase 5b above. (`phase5b_crossover.json`)
24. **v1 hardware runs (N = 3, L = 2, K = 0).** The Estimator results are invalid: one measurement group returned exactly 0
    (`results/README.md`). The Sampler results are valid measurements, but of the charge +1 state of item 1.
25. **Hardware in v2.** No new hardware data. Scripts and dry runs on simulated backends only.

**Still open for the author**

- v1 Eq. 8 (penalty) is not in the repository, so its wording has not been compared with item 16.
- v1 Tables III, VI, VII and IX are not mentioned in the repository, so this list may miss changes to them.
- The two-site comparison with published hardware data waits for `docs/melzer_hardware.md`.
- Whether the valid v1 Sampler runs of item 24 stay in the paper.

## Working rules

- Work goes phase by phase: report, stop, wait for "go".
- Commits and pushes are made by the author only.
