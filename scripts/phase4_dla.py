"""
Phase 4.4: dynamical Lie algebra dimension of each ansatz's generator set, N = 2, 3, 4.

  hw             Pauli generators Y_q, Z_q and their conjugates by powers of the CX ladder,
                 full Fock space (HW does not conserve charge, so there is no sector to
                 restrict to; the algebra is reported on the whole 2^(2N)-dimensional space)
  v1             the v1 one-body generators in the neutral total-number sector
  lucj_local     u(N) + u(N) orbital rotations and n n on the local pairs, central flavor sector
  lucj_heavyhex  the same with the heavy-hex pairs
(schwinger/dla.py; trace parts removed, so the maximum is dim(sector)^2 - 1.)

Comparison with Phase 4.3: the theory (Ragone et al., Nat. Commun. 15, 7172 (2024); Fontana et
al., ibid. 7171) gives Var[dE] proportional to 1/dim(g) at fixed purities of H and rho in g.
The comparison table gives, for each ansatz, Var(N)/Var(2) at x = 16, depth L1 (phase4_gradvar)
next to dim g(2)/dim g(N).

Run:  python scripts/phase4_dla.py [--workers 8]
Output: results/v2/phase4_dla.json
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import schwinger.dla as dla
import schwinger.lattice as lat
from schwinger.results_io import V2_DIR, cached, save_v2

NAME = "phase4_dla"
NS = (2, 3, 4)
ANSATZE = ("hw", "v1", "lucj_local", "lucj_heavyhex")


def job(args):
    ans, N = args

    def compute():
        t0 = time.time()
        if ans == "hw":
            g = dla.hw_generators(N)
            d, space_dim = dla.pauli_closure(g), 4 ** N
            n_gen = len(g)
        else:
            if ans == "v1":
                gens = dla.v1_generators(N)
            else:
                from phase3_lucj import sectors
                gens = dla.lucj_generators(N, sectors(N)[0], ans.split("_", 1)[1])
            space_dim = gens[0].shape[0]
            d, n_gen = dla.matrix_closure(gens), len(gens)
        return dict(ansatz=ans, N=N, dla_dim=d, space_dim=space_dim, max_dim=space_dim ** 2 - 1,
                    full_su=bool(d == space_dim ** 2 - 1), n_generators=n_gen, seconds=round(time.time() - t0, 1))
    return cached(NAME, __file__, f"{ans}_N{N}", compute)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    jobs = [(ans, N) for N in sorted(NS, reverse=True) for ans in ANSATZE]
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(job, jobs))
    comp = None
    p = os.path.join(V2_DIR, "phase4_gradvar.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            gv = json.load(f)["data"]["series"]
        comp = []
        for ans in ANSATZE:
            s = next((q for q in gv if q["ansatz"] == ans and q["depth_label"] == "L1" and q["x"] == 16.0), None)
            dims = {r["N"]: r["dla_dim"] for r in rows if r["ansatz"] == ans}
            if s is None:
                continue
            v = {q["N"]: q for q in s["points"]}
            comp.append(dict(ansatz=ans, rows=[dict(N=N, dla_dim=dims[N], inv_dim_ratio=dims[2] / dims[N],
                                                    var_ratio_raw=v[N]["var_mean"] / v[2]["var_mean"],
                                                    var_ratio_trH2=v[N]["var_over_trH2"] / v[2]["var_over_trH2"],
                                                    var_ratio_width2=v[N]["var_over_width2"] / v[2]["var_over_width2"])
                                               for N in NS if N in v and N in dims]))
    save_v2(NAME, __file__,
            dict(Ns=list(NS), spaces=dict(hw="full Fock space (Pauli closure)", v1="neutral total-number sector",
                                          lucj="central flavor sector (M/2, M/2)"),
                 sector_dims={N: dict(number=len(dla.number_sector_labels(N, lat.neutral_filling(N))),
                                      flavor=lat.sector_dim(N, (lat.neutral_filling(N) // 2,) * 2)) for N in NS},
                 method="breadth-first left-normed brackets with the generators; Gram-Schmidt, tol 1e-9; traces removed"),
            dict(dla=rows, comparison_with_gradvar=comp),
            seeds=None, uncertainty="none: exact linear algebra (numerical rank with tolerance 1e-9)")


if __name__ == "__main__":
    main()
