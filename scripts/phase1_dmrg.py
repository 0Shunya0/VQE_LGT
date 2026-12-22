"""
Phase 1 DMRG (TeNPy, conserved N_0 and N_1), K = 0.

For each (N, x): ground state in the flavor-singlet sector (M/2, M/2) and in the
adjacent sector (M/2+1, M/2-1), M = neutral filling.  The second gives the flavor-
triplet gap and confirms that the first is the neutral ground state.

Run in the v2 environment, after phase1_ed.py:
    python scripts/phase1_dmrg.py [--workers 16] [--big-workers 4]
Bond dimensions up to 1024 run first, then 2048 only where 1024 is not converged and
with fewer workers (memory).  The triplet sector stops at 512.
Output: results/v2/phase1_dmrg.json.  The state is checkpointed after every bond
dimension, so an interrupted sweep resumes.
"""
import argparse
import json
import os
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")                      # many small charge blocks
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import schwinger.lattice as lat
from schwinger.dmrg import ground_state
from schwinger.results_io import V2_DIR, cache_dir, save_v2

XS = (1, 2, 4, 8, 16, 32)
NS = (8, 9, 10, 11, 12, 14, 16, 20, 24, 30, 40, 50, 60)
CHIS = (64, 128, 256, 512, 1024, 2048)
CHI_TRIPLET = 512
CHI_TARGET, ED_TARGET, SEED = 1e-8, 1e-9, 0


def run(job):
    N, x, flip, chi_max = job
    t = time.time()
    m = lat.neutral_filling(N) // 2
    rec = ground_state(N, x, (m + flip, m - flip), chis=[c for c in CHIS if c <= chi_max], seed=SEED,
                       checkpoint=os.path.join(cache_dir("phase1_dmrg", __file__), f"N{N}_x{x}_f{flip}.pkl"))
    return job, rec, time.time() - t, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--big-workers", type=int, default=4)
    ap.add_argument("--nmax", type=int, default=60)
    a = ap.parse_args()
    Ns = [N for N in NS if N <= a.nmax]
    with open(os.path.join(V2_DIR, "phase1_ed.json"), encoding="utf-8") as f:
        ed = {(r["N"], r["x"]): r for r in json.load(f)["data"]}

    out, t0 = {}, time.time()

    def sweep(jobs, workers):
        jobs = sorted(jobs, key=lambda j: -j[0] * np.sqrt(j[1]))         # longest first
        with ProcessPoolExecutor(workers) as pool:
            for fut in as_completed([pool.submit(run, j) for j in jobs]):
                (N, x, flip, _), rec, sec, gb = fut.result()
                out[N, x, flip] = rec
                print(f"[{time.time() - t0:7.0f}s] N={N} x={x} flip={flip} chi={rec[-1]['chi']} E={rec[-1]['E']:.10f} "
                      f"dchi={rec[-2]['E'] - rec[-1]['E']:.1e} var={rec[-1]['variance']:.1e} ({sec:.0f}s, {gb:.1f}GB)", flush=True)

    sweep([(N, x, 0, 1024) for N in Ns for x in XS] + [(N, x, 1, CHI_TRIPLET) for N in Ns for x in XS], a.workers)
    hard = [(N, x, 0, 2048) for N in Ns for x in XS
            if abs(out[N, x, 0][-1]["E"] - out[N, x, 0][-2]["E"]) >= CHI_TARGET]
    print(f"chi = 2048 needed for {[(j[0], j[1]) for j in hard]}", flush=True)
    if hard:
        sweep(hard, a.big_workers)

    rows = []
    for x in XS:
        for N in Ns:
            r0, r1 = out[N, x, 0], out[N, x, 1]
            e = ed.get((N, x))
            rows.append(dict(
                N=N, x=x, K=0.0, Lg=N / np.sqrt(x), m_over_g=lat.m_over_g(x), sector=[lat.neutral_filling(N) // 2] * 2,
                E0=r0[-1]["E"], E0_per_site=r0[-1]["E"] / N, chi=r0[-1]["chi"], max_trunc_err=r0[-1]["max_trunc_err"],
                dE_last_two_chi=r0[-2]["E"] - r0[-1]["E"], chi_converged=abs(r0[-2]["E"] - r0[-1]["E"]) < CHI_TARGET,
                variance=r0[-1]["variance"], entropy_nats=r0[-1]["entropy_nats"], E_triplet=r1[-1]["E"], gap_triplet=r1[-1]["E"] - r0[-1]["E"],
                dE_last_two_chi_triplet=r1[-2]["E"] - r1[-1]["E"],
                E_minus_ED=(r0[-1]["E"] - e["E0"]) if e else None, ED_residual=e["residual"] if e else None,
                gap_minus_ED=(r1[-1]["E"] - r0[-1]["E"] - e["gap"]) if e else None,
                records_singlet=r0, records_triplet=r1))
    save_v2("phase1_dmrg", __file__, dict(xs=XS, Ns=Ns, K=0.0, chis=CHIS, chi_max_triplet=CHI_TRIPLET,
                                           chi_target=CHI_TARGET, ed_target=ED_TARGET), rows, seeds=dict(numpy=SEED),
            uncertainty="none statistical: dE_last_two_chi (energy change between the two largest bond "
                        "dimensions) is the truncation-error estimate and `variance` = <H^2> - <H>^2 an "
                        "independent one; energies are variational upper bounds")

    print("\nValidation against ED: max |E_DMRG - E_ED| by N")
    for N in Ns:
        d = [abs(r["E_minus_ED"]) for r in rows if r["N"] == N and r["E_minus_ED"] is not None]
        if d:
            print(f"  N={N:>2}: " + " ".join(f"{v:.1e}" for v in d) + ("   ok" if max(d) < ED_TARGET else "   ABOVE TARGET"))
    print(f"\n{'x':>3} {'m/g':>7} {'N':>3} {'Lg':>6} {'E0':>17} {'E0/N':>11} {'chi':>5} {'dE(chi)':>9} {'var':>8} {'E-E_ED':>9} {'S':>7} {'gap':>9}")
    for r in rows:
        print(f"{r['x']:>3} {r['m_over_g']:>7.4f} {r['N']:>3} {r['Lg']:>6.2f} {r['E0']:>17.9f} {r['E0_per_site']:>11.6f} {r['chi']:>5} "
              f"{r['dE_last_two_chi']:>9.1e} {r['variance']:>8.1e} {('%.1e' % r['E_minus_ED']) if r['E_minus_ED'] is not None else '-':>9} "
              f"{r['entropy_nats']:>7.4f} {r['gap_triplet']:>9.5f}" + ("" if r["chi_converged"] else "  NOT CONVERGED"))
    bad = [(r["N"], r["x"]) for r in rows if not r["chi_converged"]]
    print(f"\nchi convergence < {CHI_TARGET}: {len(rows) - len(bad)}/{len(rows)}; not met: {bad}")


if __name__ == "__main__":
    main()
