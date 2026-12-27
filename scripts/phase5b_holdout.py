"""
Phase 5b: held-out check of the noise scaling used in the crossover plot.

The crossover prediction fits the Phase 5 K_c errors (N = 3, 4) as a function of the CX count.
Here the same quantity is computed exactly (density matrix, as phase5_noise) at sizes the fit
has not seen:
  N = 5  local and heavyhex, L = 1, 2, x in {1, 16}: dep at p = 1e-3, 3e-3, 1e-2, no ZNE and
         gate folding (1, 3, 5); at L = 1 also thermal p = 3e-3
  N = 6  local, L = 1, x in {1, 16}: dep p = 3e-3 only
Circuits: UHF + LUCJ at the noiseless optima (Phase 3 local, phase5b_lucj heavyhex), three
measurement bases, transpiled as in phase5_circuits (FakeNighthawk / FakeMarrakesh).  Circuits
that use more than MAX_ACTIVE qubits after routing are skipped and listed.  Infinite shots;
readout error assumed perfectly mitigated (the distributions carry none).

Run:  python scripts/phase5b_holdout.py [--workers 10]     (after phase5b_lucj.py)
Output: results/v2/phase5b_holdout.json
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
import schwinger.estimators as est
import schwinger.noisesim as ns
from schwinger.results_io import V2_DIR, cached, save_v2
from phase3_lucj import reference, sectors  # noqa: E402

NAME = "phase5b_holdout"
DEVICE = dict(local="FakeNighthawk", heavyhex="FakeMarrakesh")
ALPHAS = (1, 3, 5)
MAX_ACTIVE = 12
XS = (1.0, 16.0)


def models(N, L):
    if N == 6:
        return [("dep", 3e-3)]
    return [("dep", p) for p in (1e-3, 3e-3, 1e-2)] + ([("thermal", 3e-3)] if L == 1 else [])


def cases():
    return [(5, x, p, L) for x in XS for p in ("local", "heavyhex") for L in (1, 2)] + [(6, x, "local", 1) for x in XS]


def job(args):
    N, x, p, L, role, basis, theta = args

    def compute():
        t0 = time.time()
        c, t = sectors(N)
        s = c if role == "A" else t
        U = reference(N, x, s)["orbitals"]
        A = az.LUCJPairs(N, x, s, L, p, U)
        st = ns.state_circuit(N, s, U, A.ffsim_operator(np.array(theta)), swap=(role == "B"))
        be = ns.backend(DEVICE[p])
        tq = ns.transpile_to(ns.measurement_circuit(st, N, basis), be)
        cq, phys, meas = ns.compact(tq)
        out = dict(E=A.energy(np.array(theta)), cz=ns.two_qubit_count(tq), n_active=len(phys),
                   sector=list(s) if role == "A" else [s[1], s[0]], raw={})
        if len(phys) > MAX_ACTIVE:
            return dict(out, skipped=True)
        tab, masks = ns.tables(N, x), ns.masks(N, out["sector"])
        for kind, pr in models(N, L):
            for al in ALPHAS:
                nm, relax, _ = ns.noise_model(kind, cq, phys, 1, False, p=pr, be=be)
                circ = ns.fold(cq, al) if al > 1 else cq
                if kind != "dep":
                    circ = ns.schedule(circ, phys, be)
                d = ns.simulate(circ, meas, nm, relax, be.dt)
                for ps in ("none", "full"):
                    q = d * masks[ps]
                    out["raw"][f"{kind}{pr:g}|{ps}|{al}"] = dict(s=float(q @ tab[basis]), w=float(q.sum()), n0=float(q @ tab["n0"]))
        return dict(out, skipped=False, seconds=round(time.time() - t0, 1))
    return cached(NAME, __file__, f"N{N}_x{x:g}_{p}_L{L}_{role}_{basis}", compute)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    P = dict(np.load(os.path.join(V2_DIR, "phase3_lucj_params.npz"))) | dict(np.load(os.path.join(V2_DIR, "phase5b_lucj_params.npz")))
    jobs = []
    for N, x, p, L in cases():
        for role, s in zip("AB", sectors(N)):
            th = P[f"N{N}_x{x:g}_{p}_s{s[0]}-{s[1]}_L{L}"].tolist()
            jobs += [(N, x, p, L, role, b, th) for b in ns.BASES]
    jobs.sort(key=lambda j: (-j[0], -j[3]))
    with ProcessPoolExecutor(a.workers) as pool:
        res = {j[:6]: r for j, r in zip(jobs, pool.map(job, jobs))}
    rows, skipped = [], []
    for N, x, p, L in cases():
        R = {(r, b): res[N, x, p, L, r, b] for r in "AB" for b in ns.BASES}
        if any(q["skipped"] for q in R.values()):
            skipped.append(dict(N=N, x=x, pattern=p, L=L, n_active=max(q["n_active"] for q in R.values())))
            continue
        K0 = (R["B", "z"]["E"] - R["A", "z"]["E"]) / (2 * np.sqrt(x))
        tab = ns.tables(N, x)
        for kind, pr in models(N, L):
            m = f"{kind}{pr:g}"
            for ps in ("none", "full"):
                raw, asym = {}, {}
                for r in "AB":
                    raw[r] = []
                    for al in ALPHAS:
                        q = {b: R[r, b]["raw"][f"{m}|{ps}|{al}"] for b in ns.BASES}
                        d = {f"s_{b}": q[b]["s"] for b in q} | {f"w_{b}": q[b]["w"] for b in q}
                        raw[r].append(d | dict(s_n0=sum(v["n0"] for v in q.values()), w_n0=sum(v["w"] for v in q.values())))
                    asym[r] = est.mixed_raw(tab, ns.masks(N, R[r, "z"]["sector"])[ps])
                for z in ("none", "fold"):
                    c = {r: est.from_raw(raw[r][0] if z == "none" else est.zne(list(ALPHAS), raw[r], asym[r])[0]) for r in "AB"}
                    K = float(est.kc(c["A"], c["B"], x))
                    rows.append(dict(N=N, x=x, pattern=p, L=L, model=m, ZNE=z, postsel=ps, K_c=K, K_c_noiseless=K0,
                                     rel_err_vs_noiseless=K / K0 - 1, cz_z=R["A", "z"]["cz"], n_active=R["A", "z"]["n_active"]))
    save_v2(NAME, __file__,
            dict(alphas=list(ALPHAS), devices=DEVICE, max_active=MAX_ACTIVE, readout="none (perfect mitigation)", shots="infinite"),
            dict(rows=rows, skipped=skipped), seeds=dict(transpiler=7), uncertainty="exact distributions, no shot noise")


if __name__ == "__main__":
    main()
