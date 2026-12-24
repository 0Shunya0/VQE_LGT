"""
Phase 4.2: charge penalty lam <Q_tot^2> for the hardware-efficient ansatz.

Gap condition from the corrected spectrum (schwinger.ansatze.penalty_threshold): [H, Q_tot] = 0,
so the minimum of H + lam Q_tot^2 over all states is min_q (E0(q) + lam q^2), with E0(q) the
lowest energy at total charge q (all flavor sectors, full Fock space).  It is neutral iff

    lam > lam_c = max(0, max_{q != 0} (E0(0) - E0(q)) / q^2).

lam_c is tabulated for N = 2..6, x in {1, 16}, K = 0 and K_c (and K = -14, x = 16, N = 2, the
v1 Fig. 4 point).  The v1 manuscript's Eq. (8) is not in this repository, so it is not quoted.

Sweep: HW at the parameter-matched depth (phase4_gates 'matched'), N = 2, 3, 4, the same
(x, K) points, lam in {0} + logspace(-2, 3, 16); 10 uniform(-pi, pi) restarts per lam,
L-BFGS-B on the penalized energy.  Reported per lam: the best restart (lowest penalized
energy): energy error of <H> against the neutral E0, <Q_tot^2>, P(Q != 0), fidelity; and
the median leakage over restarts.  lam_emp: smallest grid lam from which on every best
restart has P(Q != 0) < 1e-3.

Run:  python scripts/phase4_penalty.py [--workers 16]
Output: results/v2/phase4_penalty.json
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import schwinger.ansatze as az
from schwinger.results_io import cached, save_v2
from phase4_ansatz import ground, kc_table, load, run_one  # noqa: E402

NAME = "phase4_penalty"
SEED = 20261225
LAMS = [0.0] + [float(v) for v in np.logspace(-2, 3, 16)]
N_RESTARTS = 10
LEAK_OK = 1e-3


def points(Ns):
    kc = kc_table()
    pts = [(N, x, lab, 0.0 if lab == "K0" else kc[N, x]) for N in Ns for x in (1.0, 16.0) for lab in ("K0", "Kc")]
    if 2 in Ns:
        pts.append((2, 16.0, "Km14", -14.0))
    return pts


def gap_job(p):
    N, x, lab, K = p
    return cached(NAME, __file__, f"gap_N{N}_x{x:g}_{lab}", lambda: dict(N=N, x=x, K_label=lab, K=K,
                                                                        **az.penalty_threshold(N, x, K)))


def sweep_job(args):
    N, x, lab, K, L, il, r = args
    lam = LAMS[il]
    ent = [SEED, N, int(round(4 * x)), ("K0", "Kc", "Km14").index(lab), il, r]
    return cached(NAME, __file__, f"N{N}_x{x:g}_{lab}_lam{il}_r{r}",
                  lambda: dict(run_one("hw", N, L, x, K, "uniform", ent, lam=lam), seed_entropy=ent))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    Lp = {r["N"]: r["L_params"]["hw"] for r in load("phase4_gates")["matched"]}
    sweep_pts = points((2, 3, 4))
    jobs = [(N, x, lab, K, Lp[N], il, r) for N, x, lab, K in sweep_pts for il in range(len(LAMS)) for r in range(N_RESTARTS)]
    jobs.sort(key=lambda j: -j[0])
    with ProcessPoolExecutor(a.workers) as pool:
        gaps = list(pool.map(gap_job, points((2, 3, 4, 5, 6))))
        res = dict(zip(jobs, pool.map(sweep_job, jobs, chunksize=4)))
    gap_by = {(g["N"], g["x"], g["K_label"]): g for g in gaps}
    sweeps = []
    for N, x, lab, K in sweep_pts:
        E0 = ground(N, x, K)[0]
        rows = []
        for il, lam in enumerate(LAMS):
            rr = [res[(N, x, lab, K, Lp[N], il, r)] for r in range(N_RESTARTS)]
            b = min(rr, key=lambda q: q["E_objective"])
            rows.append(dict(lam=lam, best=dict(E=b["E"], rel_error=b["rel_error"], Q2=b["Q2"], leak=b["leak"],
                                                fidelity=b["fidelity"], N0=b["N0"], E_objective=b["E_objective"]),
                             median_leak=float(np.median([q["leak"] for q in rr])),
                             median_abs_rel_error=float(np.median([abs(q["rel_error"]) for q in rr]))))
        lam_emp = None
        for i in range(len(rows)):
            if all(q["best"]["leak"] < LEAK_OK for q in rows[i:]):
                lam_emp = rows[i]["lam"]
                break
        g = gap_by[N, x, lab]
        sweeps.append(dict(N=N, x=x, K_label=lab, K=K, L=Lp[N], E0=E0, error_metric=res[(N, x, lab, K, Lp[N], 0, 0)]["error_metric"], lam_c=g["lam_c"], binding_charge=g["binding_charge"],
                           lam_emp=lam_emp, rows=rows))
    save_v2(NAME, __file__,
            dict(lams=LAMS, restarts=N_RESTARTS, leak_ok=LEAK_OK, ansatz="hw at the parameter-matched depth",
                 gap_condition="lam > max(0, max_{q!=0} (E0(0) - E0(q)) / q^2), exact because [H, Q_tot] = 0",
                 v1_eq8="not in this repository; not quoted"),
            dict(gap_table=gaps, sweeps=sweeps),
            seeds=dict(base=SEED), uncertainty="best of 10 seeded restarts per lam; no statistical error (exact states)")


if __name__ == "__main__":
    main()
