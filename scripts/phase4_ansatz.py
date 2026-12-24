"""
Phase 4.1: ansatz comparison on the corrected Hamiltonian, neutral sector.

Points: N = 2..6, x in {1, 16}, K = 0 and K = K_c (inner crossing, phase2_kc.json).
Ansatze (schwinger/ansatze.py):
  hw          RyRz + CX ladder, full Fock space (can leave the neutral sector)
  v1          the v1 free-fermion circuit, total number fixed (neutral filling)
  lucj_local  UHF + 1 LUCJ layer, local pattern, central flavor sector
  lucj_heavyhex  UHF + 1 LUCJ layer, ffsim heavy-hex pattern, central sector
Matching (phase4_gates.json 'matched'): hw and v1 at the depth whose parameter count is
closest to LUCJ local L = 1 ('params'), and at the depth whose CX count is closest to
LUCJ local L = 1 on a line ('cx_line') and to LUCJ heavyhex L = 1 on heavy-hex
('cx_heavy_hex').  LUCJ is always L = 1.
Restarts: 50 per (point, configuration), L-BFGS-B with exact gradients (maxiter 2000,
gtol 1e-9).  Starts: uniform(-pi, pi) on every parameter for every ansatz ('uniform');
LUCJ also from UHF + N(0, 0.1^2) noise ('uhf'), its natural start.
Per restart: E, relative error against the neutral ground energy E0 (signed: an ansatz
that leaks can go below E0), <Q_tot^2>, P(Q_tot != 0), <N0>, Var(N0), fidelity with the
neutral ground space (projector; degenerate at K_c and at odd N).

Run:  python scripts/phase4_ansatz.py [--workers 16]
Output: results/v2/phase4_ansatz.json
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
from scipy.optimize import minimize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import schwinger.ansatze as az
import schwinger.lattice as lat
from schwinger.results_io import V2_DIR, cached, save_v2

NAME = "phase4_ansatz"
SEED = 20261224
NS = (2, 3, 4, 5, 6)
XS = (1.0, 16.0)
N_RESTARTS = 50
LBFGS = dict(maxiter=2000, gtol=1e-9, ftol=1e-14)
UHF_SIGMA = 0.1
WITHIN = 1e-3
REL_UNDEFINED = 1e-8      # |E0| below this (N = 3, x = 1, K = K_c: E0 = 0): absolute error instead, as Phase 3
ANSATZE = ("hw", "v1", "lucj_local", "lucj_heavyhex")


def load(name):
    with open(os.path.join(V2_DIR, name + ".json"), encoding="utf-8") as f:
        return json.load(f)["data"]


def kc_table():
    return {(r["N"], float(r["x"])): r["K_c_exact"] for r in load("phase2_kc")["inner"]}


def points():
    kc = kc_table()
    return [(N, x, lab, 0.0 if lab == "K0" else kc[N, x]) for N in NS for x in XS for lab in ("K0", "Kc")]


def configs(N):
    m = {r["N"]: r for r in load("phase4_gates")["matched"]}[N]
    out = {}

    def add(ans, L, init, match):
        out.setdefault((ans, L, init), []).append(match)
    for a in ("hw", "v1"):
        add(a, m["L_params"][a], "uniform", "params")
        add(a, m["L_cx_line"][a], "uniform", "cx_line")
        add(a, m["L_cx_heavy_hex"][a], "uniform", "cx_heavy_hex")
    for a in ("lucj_local", "lucj_heavyhex"):
        for init in ("uniform", "uhf"):
            add(a, 1, init, "params")
    return out


# --- worker -------------------------------------------------------------------------

@lru_cache(maxsize=8)
def ground(N, x, K):
    return az.neutral_ground_space(N, x, K)


@lru_cache(maxsize=4)
def H_full(N, x, K):
    return lat.build_H(N, x, K)


@lru_cache(maxsize=4)
def build(ans, N, L, x, K, lam=0.0):
    if ans == "hw":
        return az.HWEfficient(N, L, H=H_full(N, x, K), lam=lam)
    if ans == "v1":
        return az.V1Ansatz(N, L, x, K)
    from phase3_lucj import reference, sectors
    s = sectors(N)[0]
    return az.LUCJPairs(N, x, s, L, ans.split("_", 1)[1], reference(N, x, s)["orbitals"], K=K)


def full_state(ans, A, theta):
    if ans.startswith("lucj"):
        return A.full_state(theta)
    return A.state(theta)


def run_one(ans, N, L, x, K, init, seed_entropy, lam=0.0):
    A = build(ans, N, L, x, K, lam)
    rng = np.random.default_rng(np.random.SeedSequence(seed_entropy))
    if init == "uniform":
        th0 = rng.uniform(-np.pi, np.pi, A.n_params)
    else:
        th0 = rng.normal(0.0, UHF_SIGMA, A.n_params)
    t0 = time.time()
    r = minimize(A.energy_grad, th0, jac=True, method="L-BFGS-B", options=LBFGS)
    psi = full_state(ans, A, r.x)
    E0, G = ground(N, x, K)
    obs = az.observables(psi, N, G)
    H = H_full(N, x, K)
    E_H = float(np.vdot(psi, H @ psi).real)               # energy without any penalty
    rel = (E_H - E0) / abs(E0) if abs(E0) >= REL_UNDEFINED else E_H - E0
    return dict(E_objective=float(r.fun), E=E_H, rel_error=rel, nit=int(r.nit),
                error_metric="relative" if abs(E0) >= REL_UNDEFINED else "absolute",
                success=bool(r.success), grad_norm=float(np.linalg.norm(r.jac)), seconds=round(time.time() - t0, 2),
                n_params=A.n_params, **obs)


def job(args):
    N, x, lab, K, ans, L, init, r = args
    ent = [SEED, N, int(round(4 * x)), 0 if lab == "K0" else 1, ANSATZE.index(ans), L, 0 if init == "uniform" else 1, r]
    return cached(NAME, __file__, f"N{N}_x{x:g}_{lab}_{ans}_L{L}_{init}_r{r}",
                  lambda: dict(run_one(ans, N, L, x, K, init, ent), seed_entropy=ent))


# --- summary ---------------------------------------------------------------------------

def summarize(rows):
    rel = np.array([q["rel_error"] for q in rows])
    a = np.abs(rel)
    best = int(np.argmin([q["E"] for q in rows]))
    pick = lambda k: np.array([q[k] for q in rows])           # noqa: E731
    med = lambda k: float(np.median(pick(k)))                 # noqa: E731
    return dict(n=len(rows), error_metric=rows[0]["error_metric"], rel_error_median=float(np.median(rel)),
                rel_error_iqr=[float(np.percentile(rel, 25)), float(np.percentile(rel, 75))],
                abs_rel_error_median=float(np.median(a)), best_rel_error=float(rel[best]), best_E=rows[best]["E"],
                frac_within=float(np.mean(a < WITHIN)),
                median=dict(Q2=med("Q2"), leak=med("leak"), N0=med("N0"), varN0=med("varN0"), fidelity=med("fidelity")),
                best=dict(Q2=rows[best]["Q2"], leak=rows[best]["leak"], N0=rows[best]["N0"], varN0=rows[best]["varN0"],
                          fidelity=rows[best]["fidelity"]),
                frac_fidelity_above_099=float(np.mean(pick("fidelity") > 0.99)),
                median_nit=med("nit"), frac_converged=float(np.mean(pick("success"))),
                per_restart=dict(rel_error=rel.tolist(), fidelity=pick("fidelity").tolist(), leak=pick("leak").tolist(),
                                 N0=pick("N0").tolist()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    jobs, meta = [], []
    for N, x, lab, K in points():
        for (ans, L, init), match in configs(N).items():
            meta.append((N, x, lab, K, ans, L, init, match))
            jobs += [(N, x, lab, K, ans, L, init, r) for r in range(N_RESTARTS)]
    cost = {"hw": 3.0, "v1": 0.3, "lucj_local": 1.0, "lucj_heavyhex": 1.0}
    jobs.sort(key=lambda j: -cost[j[4]] * j[0] ** 3 * j[5])
    with ProcessPoolExecutor(a.workers) as pool:
        res = dict(zip(jobs, pool.map(job, jobs, chunksize=4)))
    data = []
    for N, x, lab, K, ans, L, init, match in meta:
        rows = [res[(N, x, lab, K, ans, L, init, r)] for r in range(N_RESTARTS)]
        E0 = ground(N, x, K)[0]
        data.append(dict(N=N, x=x, K_label=lab, K=K, E0=E0, ansatz=ans, L=L, init=init, matched=match,
                         n_params=rows[0]["n_params"], **summarize(rows)))
    save_v2(NAME, __file__,
            dict(Ns=list(NS), xs=list(XS), K="0 and K_c inner (phase2_kc.json)", restarts=N_RESTARTS, lbfgs=LBFGS,
                 inits=dict(uniform="uniform(-pi, pi) on every parameter",
                            uhf=f"LUCJ only: UHF + N(0, {UHF_SIGMA}^2) on every parameter"),
                 within=WITHIN, rel_error_undefined_below=REL_UNDEFINED,
                 error_metric="relative (E - E0)/|E0|; absolute E - E0 where |E0| < 1e-8 (flagged per entry)",
                 reference="lowest neutral-sector eigenvalue; fidelity against the projector on the "
                                          "neutral ground space (all states within 1e-8 relative)",
                 hw_initial_state="neutral strong-coupling product (both flavors on odd sites)",
                 v1_initial_state="same neutral product state (v1 itself started from all flavor-0 modes filled)",
                 lucj_sector="central (M/2, M/2); at K_c degenerate with (M/2-1, M/2+1)",
                 matching="phase4_gates.json 'matched'"),
            data, seeds=dict(base=SEED, per_run="numpy SeedSequence(seed_entropy), recorded per restart in the cache"),
            uncertainty="distribution over 50 seeded restarts (median, IQR, best, fraction within 1e-3); no "
                        "statistical error on individual runs (exact state vectors)")


if __name__ == "__main__":
    main()
