"""
Phase 5b: noiseless optima of the heavy-hex LUCJ pattern at L = 1, 2 for N = 2..12, x in
{1, 2, 16}, both sectors of the inner crossing.  (Phase 3 has the full and local patterns;
Phase 5 has heavyhex only at N = 3, 4.)

Protocol as Phase 3 (L-BFGS, exact gradient, same screen / cap per N, `phase3_lucj.tier`), starts
  cold   UHF + N(0, 1e-2^2): 8 for N <= 10, 2 for N = 11, 12
  proj   the Phase 3 local-pattern optimum at the same L with the missing inter-flavor phases
         dropped (heavyhex pairs are a subset of the local pairs), where Phase 3 has one
  warm   the heavyhex L - 1 optimum plus a new layer, N(0, 1e-2^2) on that layer (L = 2)
Every energy is a variational upper bound; the exact sector energies are Phase 3's ED values.

Run:  python scripts/phase5b_lucj.py [--workers 16]
Output: results/v2/phase5b_lucj.json, phase5b_lucj_params.npz
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import schwinger.ansatze as az
from schwinger.results_io import V2_DIR, cached, save_v2
from phase3_lucj import LBFGS, NOISE, reference, sectors, tier  # noqa: E402

NAME = "phase5b_lucj"
SEED = 20261229
NS = tuple(range(2, 13))
XS = (1.0, 2.0, 16.0)


def n_cold(N):
    return 8 if N <= 10 else 2


@lru_cache(maxsize=2)
def ansatz(N, x, s, L):
    return az.LUCJPairs(N, x, s, L, "heavyhex", reference(N, x, s)["orbitals"])


def project_local(theta, N, L):
    """Local-pattern parameter vector -> heavyhex layout (drop inter-flavor pairs p % 4 != 0)."""
    n2, na = N * N, N - 1
    keep = np.concatenate([np.arange(2 * n2 + na), 2 * n2 + na + np.arange(0, N, 4), 2 * n2 + na + N + np.arange(na)])
    nl = 2 * n2 + 2 * na + N
    return np.concatenate([theta[k * nl:(k + 1) * nl][keep] for k in range(L)] + [theta[L * nl:]])


def _run(A, th0, maxiter):
    from scipy.optimize import minimize
    t = time.time()
    r = minimize(A.energy_grad, th0, jac=True, method="L-BFGS-B", options=dict(maxiter=maxiter, **LBFGS))
    return dict(E=float(r.fun), theta=r.x.tolist(), nit=int(r.nit), success=bool(r.success), seconds=round(time.time() - t, 1))


def tag(N, x, s, L):
    return f"N{N}_x{x:g}_heavyhex_s{s[0]}-{s[1]}_L{L}"


def screen_job(args):
    N, x, s, L, kind, r, th = args

    def compute():
        A = ansatz(N, x, s, L)
        rng = np.random.default_rng([SEED, N, int(4 * x), s[0], s[1], L, r])
        if kind == "cold":
            th0 = rng.normal(0, NOISE, A.n_params)
        elif kind == "proj":
            th0 = project_local(np.asarray(th), N, L)
        else:
            th0 = A.embed(np.asarray(th))
            i0 = (L - 1) * A.n_layer
            th0[i0:i0 + A.n_layer] = rng.normal(0, NOISE, A.n_layer)
        return dict(_run(A, th0, tier(N)["screen"]), kind=kind)
    return cached(NAME, __file__, f"screen_{tag(N, x, s, L)}_{kind}{r}", compute)


def refine_job(args):
    N, x, s, L, best = args

    def compute():
        if best["success"]:
            return dict(best, nit_total=best["nit"])
        out = _run(ansatz(N, x, s, L), np.array(best["theta"]), tier(N)["cap"] - best["nit"])
        return dict(out, kind=best["kind"], nit_total=best["nit"] + out["nit"])
    return cached(NAME, __file__, f"refine_{tag(N, x, s, L)}", compute)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    P3 = dict(np.load(os.path.join(V2_DIR, "phase3_lucj_params.npz")))
    with open(os.path.join(V2_DIR, "phase3_lucj.json"), encoding="utf-8") as f:
        exact = {(c["N"], float(c["x"])): c["exact"] for c in json.load(f)["data"] if c["pattern"] == "local"}
    pts = [(N, x, s) for N in NS for x in XS for s in sectors(N)]
    best, rows = {}, []
    with ProcessPoolExecutor(a.workers) as pool:
        for L in (1, 2):
            jobs = []
            for N, x, s in pts:
                jobs += [(N, x, s, L, "cold", r, None) for r in range(n_cold(N))]
                k = f"N{N}_x{x:g}_local_s{s[0]}-{s[1]}_L{L}"
                if k in P3:
                    jobs.append((N, x, s, L, "proj", 0, P3[k].tolist()))
                if L > 1:
                    jobs.append((N, x, s, L, "warm", 0, best[N, x, s, L - 1]["theta"]))
            jobs.sort(key=lambda j: -j[0])
            scr = {}
            for j, r in zip(jobs, pool.map(screen_job, jobs)):
                scr.setdefault(j[:3], []).append(r)
            rj = [(N, x, s, L, min(scr[N, x, s], key=lambda q: q["E"])) for N, x, s in sorted(pts, key=lambda p: -p[0])]
            for j, r in zip(rj, pool.map(refine_job, rj)):
                best[j[:4]] = r
                N, x, s = j[:3]
                ex = exact[N, x][f"{s[0]},{s[1]}"]
                E0 = [q["E"] for q in scr[N, x, s]]
                rows.append(dict(N=N, x=x, sector=list(s), L=L, E=r["E"], E_exact=ex["E"], E_UHF=ex["E_UHF"],
                                 abs_error=r["E"] - ex["E"], best_kind=r["kind"], nit_total=r["nit_total"],
                                 converged=r["success"], n_starts=len(E0), screened_min=min(E0),
                                 screened_median=float(np.median(E0)), screened_max=max(E0)))
    by = {(r["N"], r["x"], tuple(r["sector"]), r["L"]): r for r in rows}
    kc = []
    for N in NS:
        for x in XS:
            c, t = sectors(N)
            ex = (by[N, x, t, 1]["E_exact"] - by[N, x, c, 1]["E_exact"]) / (2 * np.sqrt(x))
            for L in (1, 2):
                K = (by[N, x, t, L]["E"] - by[N, x, c, L]["E"]) / (2 * np.sqrt(x))
                kc.append(dict(N=N, x=x, L=L, K_c=K, K_c_exact=ex, rel_error=K / ex - 1))
    np.savez_compressed(os.path.join(V2_DIR, NAME + "_params.npz"), **{tag(*k): np.array(v["theta"]) for k, v in best.items()})
    save_v2(NAME, __file__,
            dict(Ns=list(NS), xs=list(XS), Ls=[1, 2], pattern="heavyhex", K=0.0, noise=NOISE, lbfgs=LBFGS,
                 n_cold={N: n_cold(N) for N in NS}, tiers={N: {k: tier(N)[k] for k in ("screen", "cap")} for N in NS}),
            dict(sectors=sorted(rows, key=lambda r: (r["N"], r["x"], r["sector"], r["L"])), kc=kc),
            seeds=dict(base=SEED), uncertainty="none: deterministic optimization; energies are variational upper bounds, "
                                               "runs with converged = false stopped at the iteration cap")


if __name__ == "__main__":
    main()
