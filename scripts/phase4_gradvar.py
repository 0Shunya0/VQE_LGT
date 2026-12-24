"""
Phase 4.3: gradient variance at random parameters.

Ansatze: hw, v1, lucj_local at L = 1 and L = 2; hw and v1 at the depth whose parameter
count is closest to LUCJ local at the same L ('depth label' L1 / L2).  N = 2..8, x in
{1, 16}, K = 0.  200 points per (ansatz, depth, N, x), every parameter uniform(-pi, pi);
the exact gradient (adjoint / analytic) at each point.

Statistic: Var[dE] = mean over parameters k of the variance over points of dE/dtheta_k
(also reported: parameter 0 alone).  95% CIs from 1000 bootstrap resamples of the points.
Normalizations, in the space the ansatz moves in (hw: full Fock space; v1: neutral
total-number sector; lucj: central flavor sector):
    Var / (Tr(H^2) / dim)       and       Var / (E_max - E_min)^2.
Fits of log Var against N: exponential (log Var = a + b N) and power law
(log Var = a + b log N), least squares on the point estimates, AIC = n log(RSS/n) + 2k
(k = 2); slope CIs by refitting the bootstrap replicates.  A decay 'survives' a
normalization if the upper end of the 95% CI of the slope is below 0.

Run:  python scripts/phase4_gradvar.py [--workers 16]
Output: results/v2/phase4_gradvar.json
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import schwinger.ansatze as az
import schwinger.dla as dla
import schwinger.lattice as lat
from schwinger.results_io import cached, save_v2

NAME = "phase4_gradvar"
SEED = 20261226
NS = tuple(range(2, 9))
XS = (1.0, 16.0)
N_POINTS, N_BOOT = 200, 1000
ANSATZE = ("hw", "v1", "lucj_local")


def depth(ans, N, Lq):
    P = az.n_params_lucj(N, Lq, "local")
    if ans == "hw":
        f = lambda L: 4 * N * (L + 1)                  # noqa: E731
    elif ans == "v1":
        f = lambda L: (4 * N - 1) * L                  # noqa: E731
    else:
        return Lq
    return min(range(1, 200), key=lambda L: (abs(f(L) - P), -L))


def space(ans):
    return {"hw": "full", "v1": "number", "lucj_local": "flavor"}[ans]


def space_job(args):
    sp, N, x = args

    def compute():
        from scipy.sparse.linalg import eigsh
        if sp == "full":
            H = lat.build_H(N, x)
        elif sp == "number":
            lab = dla.number_sector_labels(N, lat.neutral_filling(N))
            H = lat.build_H(N, x)[lab][:, lab]
        else:
            from phase3_lucj import sectors
            H = lat.build_H_sector(N, x, sectors(N)[0])
        d = H.shape[0]
        tr2 = float((H.multiply(H)).sum())
        if d <= 2000:
            w = np.linalg.eigvalsh(H.toarray())
            lo, hi = float(w[0]), float(w[-1])
        else:
            v0 = np.random.default_rng(SEED).standard_normal(d)
            lo = float(eigsh(H, 1, which="SA", v0=v0, tol=1e-10)[0][0])
            hi = float(eigsh(H, 1, which="LA", v0=v0, tol=1e-10)[0][0])
        return dict(dim=d, tr_H2_over_dim=tr2 / d, E_min=lo, E_max=hi, width=hi - lo)
    return cached(NAME, __file__, f"space_{sp}_N{N}_x{x:g}", compute)


def grad_job(args):
    ans, N, Lq, x = args
    L = depth(ans, N, Lq)

    def compute():
        if ans == "hw":
            A = az.HWEfficient(N, L, x=x)
        elif ans == "v1":
            A = az.V1Ansatz(N, L, x)
        else:
            from phase3_lucj import reference, sectors
            s = sectors(N)[0]
            A = az.LUCJPairs(N, x, s, L, "local", reference(N, x, s)["orbitals"])
        rng = np.random.default_rng([SEED, ANSATZE.index(ans), N, Lq, int(round(4 * x))])
        t0 = time.time()
        G = np.array([A.energy_grad(rng.uniform(-np.pi, np.pi, A.n_params))[1] for _ in range(N_POINTS)])
        v = G.var(0, ddof=1)
        brng = np.random.default_rng([SEED, 1, ANSATZE.index(ans), N, Lq, int(round(4 * x))])
        boot = np.array([G[i].var(0, ddof=1).mean() for i in (brng.integers(0, N_POINTS, N_POINTS) for _ in range(N_BOOT))])
        return dict(ansatz=ans, N=N, depth_label=f"L{Lq}", L=L, x=x, n_params=A.n_params, var_mean=float(v.mean()),
                    var_param0=float(v[0]), mean_grad_abs=float(np.abs(G.mean(0)).mean()),
                    ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))], boot=boot.tolist(),
                    seconds=round(time.time() - t0, 1))
    return cached(NAME, __file__, f"grad_{ans}_N{N}_L{Lq}_x{x:g}", compute)


def fit(Ns, y):
    Ns = np.asarray(Ns, float)
    out = {}
    for model, X in (("exponential", Ns), ("power", np.log(Ns))):
        A = np.vstack([np.ones_like(X), X]).T
        c, *_ = np.linalg.lstsq(A, y, rcond=None)
        rss = float(np.sum((A @ c - y) ** 2))
        n = len(y)
        out[model] = dict(intercept=float(c[0]), slope=float(c[1]), rss=rss, aic=n * np.log(max(rss, 1e-300) / n) + 4)
    return out


def fits(rows, scale):
    """rows sorted by N; scale[N] the normalization; fit log(var / scale)."""
    Ns = [r["N"] for r in rows]
    y = np.log([r["var_mean"] / scale[r["N"]] for r in rows])
    f = fit(Ns, y)
    boots = np.log(np.array([np.array(r["boot"]) / scale[r["N"]] for r in rows]))        # (n_N, B)
    for model in f:
        sl = [fit(Ns, boots[:, b])[model]["slope"] for b in range(boots.shape[1])]
        f[model]["slope_ci95"] = [float(np.percentile(sl, 2.5)), float(np.percentile(sl, 97.5))]
    pref = min(f, key=lambda m: f[m]["aic"])
    f["preferred"] = pref
    f["delta_aic"] = float(abs(f["exponential"]["aic"] - f["power"]["aic"]))
    f["decay_survives"] = bool(f[pref]["slope_ci95"][1] < 0)
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    sjobs = sorted({(space(ans), N, x) for ans in ANSATZE for N in NS for x in XS}, key=lambda j: -j[1])
    gjobs = [(ans, N, Lq, x) for ans in ANSATZE for N in NS for Lq in (1, 2) for x in XS]
    gjobs.sort(key=lambda j: -(4 ** j[1] if j[0] == "hw" else j[1] ** 4) * j[2])
    with ProcessPoolExecutor(a.workers) as pool:
        sp = dict(zip(sjobs, pool.map(space_job, sjobs)))
        gr = list(pool.map(grad_job, gjobs))
    series = []
    for ans in ANSATZE:
        for Lq in (1, 2):
            for x in XS:
                rows = sorted([r for r in gr if r["ansatz"] == ans and r["depth_label"] == f"L{Lq}" and r["x"] == x],
                              key=lambda r: r["N"])
                s = {N: sp[space(ans), N, x] for N in NS}
                norms = dict(raw={N: 1.0 for N in NS}, tr_H2={N: s[N]["tr_H2_over_dim"] for N in NS},
                             width2={N: s[N]["width"] ** 2 for N in NS})
                series.append(dict(ansatz=ans, depth_label=f"L{Lq}", x=x, space=space(ans),
                                   points=[{k: v for k, v in r.items() if k != "boot"} | dict(
                                       space_dim=s[r["N"]]["dim"], tr_H2_over_dim=s[r["N"]]["tr_H2_over_dim"],
                                       width=s[r["N"]]["width"],
                                       var_over_trH2=r["var_mean"] / s[r["N"]]["tr_H2_over_dim"],
                                       var_over_width2=r["var_mean"] / s[r["N"]]["width"] ** 2) for r in rows],
                                   fits={k: fits(rows, v) for k, v in norms.items()}))
    save_v2(NAME, __file__,
            dict(Ns=list(NS), xs=list(XS), K=0.0, points=N_POINTS, bootstrap=N_BOOT,
                 sampling="uniform(-pi, pi) on every parameter",
                 statistic="mean over parameters of the variance over points of dE/dtheta_k",
                 spaces=dict(hw="full Fock space", v1="neutral total-number sector", lucj_local="central flavor sector"),
                 depth="hw and v1 matched in parameter count to LUCJ local at L = 1 (L1) and L = 2 (L2)"),
            dict(series=series, spaces=[dict(space=k[0], N=k[1], x=k[2], **v) for k, v in sp.items()]),
            seeds=dict(base=SEED, points="default_rng([seed, ansatz index, N, L, 4x])"),
            uncertainty="95% bootstrap CIs over the 200 points (1000 resamples); slope CIs by refitting the replicates")


if __name__ == "__main__":
    main()
