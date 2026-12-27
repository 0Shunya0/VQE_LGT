"""
Phase 5b.2: gradient variance near the Hartree-Fock point.

LUCJ local, L = 1, 2, N = 2..8, x in {1, 16}, central sector, K = 0: 200 points uniform in the
l2 ball |theta| <= r around theta = 0 (the UHF determinant), r in {0.01, 0.1, 0.3}, exact
adjoint gradient.  r is the norm of the WHOLE parameter vector, so the typical change of a single
parameter, r / sqrt(n_params), shrinks as N grows.  Same statistic (mean over parameters of the variance over points),
bootstrap (1000), normalizations and fits as phase4_gradvar, whose HW and LUCJ series at random
parameters are copied from phase4_gradvar.json for comparison (not recomputed).
Also: |grad| at theta = 0, the mean squared gradient (variance + mean^2), and Var / r^2 (constant
where the energy is quadratic in theta).

Run:  python scripts/phase5b_gradvar.py [--workers 16]
Output: results/v2/phase5b_gradvar.json
"""
import argparse
import json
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
from schwinger.results_io import V2_DIR, cached, save_v2
from phase3_lucj import reference, sectors  # noqa: E402
from phase4_gradvar import N_BOOT, N_POINTS, NS, XS, fits  # noqa: E402

NAME = "phase5b_gradvar"
SEED = 20261230
RADII = (0.01, 0.1, 0.3)


def ball(rng, n, d, r):
    g = rng.standard_normal((n, d))
    return r * rng.random((n, 1)) ** (1 / d) * g / np.linalg.norm(g, axis=1, keepdims=True)


def job(args):
    N, L, x, r = args

    def compute():
        s = sectors(N)[0]
        A = az.LUCJPairs(N, x, s, L, "local", reference(N, x, s)["orbitals"])
        rng = np.random.default_rng([SEED, N, L, int(4 * x), int(1000 * r)])
        G = np.array([A.energy_grad(t)[1] for t in ball(rng, N_POINTS, A.n_params, r)])
        v = G.var(0, ddof=1)
        boot = [G[i].var(0, ddof=1).mean() for i in rng.integers(0, N_POINTS, (N_BOOT, N_POINTS))]
        return dict(N=N, L=L, x=x, r=r, n_params=A.n_params, var_mean=float(v.mean()), var_param0=float(v[0]),
                    mean_sq_grad=float((G ** 2).mean()), grad_norm_at_UHF=float(np.linalg.norm(A.energy_grad(np.zeros(A.n_params))[1])),
                    ci95=[float(np.percentile(boot, q)) for q in (2.5, 97.5)], boot=boot)
    return cached(NAME, __file__, f"N{N}_L{L}_x{x:g}_r{r:g}", compute)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    with open(os.path.join(V2_DIR, "phase4_gradvar.json"), encoding="utf-8") as f:
        p4 = json.load(f)["data"]
    sp = {(q["N"], q["x"]): q for q in p4["spaces"] if q["space"] == "flavor"}
    jobs = sorted(((N, L, x, r) for N in NS for L in (1, 2) for x in XS for r in RADII), key=lambda j: -j[0])
    with ProcessPoolExecutor(a.workers) as pool:
        res = dict(zip(jobs, pool.map(job, jobs)))
    series = []
    for L in (1, 2):
        for x in XS:
            for r in RADII:
                rows = [res[N, L, x, r] for N in NS]
                norms = dict(raw={N: 1.0 for N in NS}, tr_H2={N: sp[N, x]["tr_H2_over_dim"] for N in NS},
                             width2={N: sp[N, x]["width"] ** 2 for N in NS})
                pts = [{k: v for k, v in q.items() if k != "boot"} | dict(
                    var_over_trH2=q["var_mean"] / norms["tr_H2"][q["N"]], var_over_width2=q["var_mean"] / norms["width2"][q["N"]],
                    var_over_r2=q["var_mean"] / r ** 2) for q in rows]
                series.append(dict(ansatz="lucj_local", init="UHF ball", depth_label=f"L{L}", x=x, r=r, points=pts,
                                   fits={k: fits(rows, v) for k, v in norms.items()}))
    save_v2(NAME, __file__,
            dict(Ns=list(NS), xs=list(XS), radii=list(RADII), points=N_POINTS, bootstrap=N_BOOT, K=0.0,
                 sampling="uniform in the l2 ball of radius r in the full parameter space, centre theta = 0 (UHF)",
                 comparison="phase4_gradvar.json series hw and lucj_local, uniform(-pi, pi)"),
            dict(series=series, random_init=[s for s in p4["series"] if s["ansatz"] in ("hw", "lucj_local")]),
            seeds=dict(base=SEED), uncertainty="95% bootstrap CIs over the 200 points (1000 resamples); slope CIs by refitting")


if __name__ == "__main__":
    main()
