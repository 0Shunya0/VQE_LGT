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

## Entries for the Phase 7 old-versus-new list

- N = 3 boundary: v1 5.571, new 2.8628.
- N = 4 crossings: v1 quoted only the outermost, 6.36, and stated that others exist; both 2.4573 and 6.3648 are now
  reported. The outermost value did not change.
- v1's N=3 noise grid (K in [4,7]) lay entirely in the (0,2) sector and crossed no transition; Table VIII and the
  slope-suppression result are withdrawn.
- Odd-N K = 0 energies (v1 Table II) were in the Q_tot = +1 sector (half filling): N = 3 -43.566 -> -44.0350,
  N = 5 -84.090 -> -84.8686 (neutral sector, `results/v2/phase1_ed.json`).
- The v1 ansatz is a Slater-determinant circuit (`results/v2/phase2_v1_slater.json`). Every v1 optimum behind Tables IV
  and V has natural occupations 0 or 1 to 2e-15, and its Wick energy equals the circuit energy to 1.4e-14. Converged
  v1 energies equal E_GHF = E_UHF exactly, so the v1 Table IV and V energies are Hartree-Fock energies or worse.
- The p/d >= 1 rule (v1 Eq. 6) is withdrawn. The v1 circuit reaches its optimum, the HF energy, at L = 2, 2, 4, 4, 6
  for N = 2..6, against Eq. (6) values 1, 2, 5, 14, 41, and no L brings it below the HF energy.
- v1 Table IV values not reproduced: N = 2, L = 1 printed 49.26 % (rerun 55.60 %); N = 3, L = 1 printed 28.81 % (rerun
  33.26 %). N = 4, L = 4: the manuscript prints -68.542 (0.05 %), results/precomputed_N456.json has -67.8955; the rerun
  gives -68.5420.
- v1 Table V (N = 3, K = 4.0-5.0, half filling): the "third layer" brings the circuit to the HF energy; the remaining
  0.08 % at K = 4.5 is the HF error. Table V and the "one extra layer near the boundary" rule are replaced by the
  reference-state study (`results/v2/phase2_refstates.json`): the layer count needed depends on the reference state,
  from 1 to 5 layers in the same window.
- v1 had no ansatz beyond Hartree-Fock, so it could not move the inner crossing K_c off its HF value. The HF value
  is 14.2 % (x = 1) and 11.2 % (x = 2) too high at N = 12. The new LUCJ ansatz on the UHF seed
  (`results/v2/phase3_summary.json`) brings K_c within 1 % of exact at:
  - full pattern: L = 2 for N <= 12;
  - local pattern: L = 3.

  The full pattern at L = 4 is within 0.02 %. The local pattern at L = 4 is within 0.5 % (x = 1) and 0.19 % (x = 2).

- Local LUCJ connectivity: SWAP-free on a square lattice only, not on heavy-hex. ffsim's heavy-hex pattern is directly
  SWAP-free on heavy-hex only for N <= 4 as laid out here (`results/v2/phase4_gates.json`).
- Penalty: recomputed at v1's Fig. 4 point (N = 2, x = 16, K = -14), lambda_c = 14.57. At K_c it is 16.51, 10.91, 8.42
  for N = 2, 4, 6 (x = 16) and zero for odd N; at K = 0 it is zero for every N tested. v1 Eq. 8 is not in the repo, so
  the comparison with its wording is still to be made.
- v1 gradient variance: the slow decay goes with a small algebra (DLA dimension 4N^2 - 1 for N = 2, 3, 4), i.e. a
  free-fermion circuit that cannot go below Hartree-Fock. Charge conservation alone does not give it: LUCJ local
  conserves charge too and its variance falls much faster (`results/v2/phase4_gradvar.json`, `phase4_dla.json`).
- v1 noise study: replaced by the noisy K_c estimate (`results/v2/phase5_kc.json`, `phase5_shots.json`,
  `phase5_qpu.json`).

## Working rules

- Work goes phase by phase: report, stop, wait for "go".
- Commits and pushes are made by the author only.
