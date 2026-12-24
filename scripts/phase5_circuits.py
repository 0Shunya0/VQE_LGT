"""
Phase 5.2: the circuits of the noise study, at fixed noiseless optima.

States: N = 3 sectors A = (1,1), B = (0,2); N = 4 sectors A = (2,2), B = (1,3); x in {1, 16};
UHF preparation + LUCJ at L = 0 (UHF only), 1, 2; patterns local and heavyhex.
Parameters (fixed, noiseless):
  local    phase3_lucj_params.npz where present.  Phase 3 stopped a chain once it reached
           1e-6 (N = 3, x = 16 stops at L = 1), so missing L = 2 optima are made here with the
           Phase 3 protocol (8 cold starts + the warm start, screen 200, best continued to 2000).
  heavyhex optimized here with the same protocol (schwinger.ansatze.LUCJPairs).
Phase 3 optimized the flavor triplet (M/2+1, M/2-1); B = (M/2-1, M/2+1) is the same circuit with
the two flavor registers exchanged (H is flavor symmetric at K = 0, so E_B = E_triplet).

Measurement: 3 circuits per energy (noisesim: z, even, odd; number-resolving).
Transpile: local -> FakeNighthawk (square lattice, 120 q), heavyhex -> FakeMarrakesh (heavy-hex
Heron r2, 156 q); L = 0 on both.  Optimization level 3, seed 7, ffsim PRE_INIT, the device
Target (so layout uses its calibration).  Recorded: 2q-gate (cz) count, depth, active qubits.

Run:  python scripts/phase5_circuits.py [--workers 16]
Output: results/v2/phase5_circuits.json, phase5_params.npz, phase5_circuits/*.qpy
"""
import argparse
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
import schwinger.noisesim as ns
from schwinger.results_io import V2_DIR, cached, save_v2
from phase3_lucj import LBFGS, NOISE, N_COLD, reference, sectors  # noqa: E402

NAME = "phase5_circuits"
SEED = 20261227
NS_ = (3, 4)
XS = (1.0, 16.0)
PATTERNS = ("local", "heavyhex")
DEVICE = dict(local="FakeNighthawk", heavyhex="FakeMarrakesh")
QPY_DIR = os.path.join(V2_DIR, "phase5_circuits")
SCREEN, CAP = 200, 2000


def key(N, x, p, s, L):
    return f"N{N}_x{x:g}_{p}_s{s[0]}-{s[1]}_L{L}"


@lru_cache(maxsize=1)
def phase3_params():
    return dict(np.load(os.path.join(V2_DIR, "phase3_lucj_params.npz")))


@lru_cache(maxsize=8)
def ansatz(N, x, s, L, p):
    return az.LUCJPairs(N, x, s, L, p, reference(N, x, s)["orbitals"])


def _run(A, th0, maxiter):
    from scipy.optimize import minimize
    r = minimize(A.energy_grad, th0, jac=True, method="L-BFGS-B", options=dict(maxiter=maxiter, **LBFGS))
    return dict(E=float(r.fun), theta=r.x.tolist(), nit=int(r.nit), success=bool(r.success))


def optimize(N, x, s, L, p, prev):
    """Phase 3 protocol for one (N, x, sector, L, pattern); prev = L-1 optimum or None."""
    def compute():
        A = ansatz(N, x, s, L, p)
        starts = []
        for r in range(N_COLD + (1 if prev is not None else 0)):
            rng = np.random.default_rng(np.random.SeedSequence([SEED, N, int(4 * x), s[0], s[1], PATTERNS.index(p), L, r]))
            if r < N_COLD:
                th0 = rng.normal(0, NOISE, A.n_params)
            else:
                th0 = A.embed(np.array(prev))
                i0 = (L - 1) * A.n_layer
                th0[i0:i0 + A.n_layer] = rng.normal(0, NOISE, A.n_layer)
            starts.append(dict(_run(A, th0, SCREEN), start=r))
        best = min(starts, key=lambda q: q["E"])
        out = best if best["success"] else dict(_run(A, np.array(best["theta"]), CAP - best["nit"]), start=best["start"])
        out["screens"] = [q["E"] for q in starts]
        return out
    return cached(NAME, __file__, "opt_" + key(N, x, p, s, L), compute)


def params_job(args):
    N, x, p, s = args
    out, prev = {}, None
    P3 = phase3_params()
    for L in (1, 2):
        k = key(N, x, p, s, L)
        if p == "local" and k in P3:
            th, src = P3[k], "phase3_lucj_params.npz"
        else:
            th, src = np.array(optimize(N, x, s, L, p, prev)["theta"]), "phase5 (Phase 3 protocol)"
        A = ansatz(N, x, s, L, p)
        out[L] = dict(theta=th.tolist(), E=A.energy(th), source=src)
        prev = th
    return (N, x, p, s), out


def circuit_job(args):
    N, x, p, L, role, theta = args
    tag = f"N{N}_x{x:g}_{p}_L{L}_{role}"

    def compute():
        from qiskit import qpy
        A_s, B_s = sectors(N)                                    # central, triplet (M/2+1, M/2-1)
        s = A_s if role == "A" else B_s
        U = reference(N, x, s)["orbitals"]
        op = None if L == 0 else ansatz(N, x, s, L, p).ffsim_operator(np.array(theta))
        st = ns.state_circuit(N, s, U, op, swap=(role == "B"))
        be = ns.backend(DEVICE[p])
        rows = {}
        for b in ns.BASES:
            t0 = time.time()
            t = ns.transpile_to(ns.measurement_circuit(st, N, b), be)
            cq, phys, meas = ns.compact(t)
            with open(os.path.join(QPY_DIR, f"{tag}_{b}.qpy"), "wb") as f:
                qpy.dump(t, f)
            rows[b] = dict(file=f"phase5_circuits/{tag}_{b}.qpy", cz=ns.two_qubit_count(t), depth=int(t.depth()),
                           cz_depth=int(t.depth(lambda g: g.operation.num_qubits == 2)), n_active=len(phys),
                           physical_qubits=[int(q) for q in phys], meas_compact=meas, seconds=round(time.time() - t0, 1))
        sector = list(s) if role == "A" else [s[1], s[0]]
        return dict(tag=tag, N=N, x=x, pattern=p, L=L, role=role, sector=sector, device=DEVICE[p], bases=rows)
    return cached(NAME, __file__, "circ_" + tag, compute)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    os.makedirs(QPY_DIR, exist_ok=True)
    pjobs = [(N, x, p, s) for N in NS_ for x in XS for p in PATTERNS for s in sectors(N)]
    with ProcessPoolExecutor(a.workers) as pool:
        P = dict(pool.map(params_job, pjobs))
        cjobs = []
        for N in NS_:
            A_s, B_s = sectors(N)
            for x in XS:
                for p in PATTERNS:
                    for L in (0, 1, 2):
                        for role, s in (("A", A_s), ("B", B_s)):
                            th = None if L == 0 else P[N, x, p, s][L]["theta"]
                            cjobs.append((N, x, p, L, role, th))
        cjobs.sort(key=lambda j: -j[0] * (j[3] + 1))
        circs = list(pool.map(circuit_job, cjobs))
    npz, energies = {}, []
    for (N, x, p, s), out in P.items():
        for L, r in out.items():
            npz[key(N, x, p, s, L)] = np.array(r["theta"])
            energies.append(dict(N=N, x=x, pattern=p, sector=list(s), L=L, E=r["E"], source=r["source"]))
    for N in NS_:
        for x in XS:
            A_s, B_s = sectors(N)
            energies.append(dict(N=N, x=x, pattern="any", sector=list(A_s), L=0, E=float(reference(N, x, A_s)["E"]), source="UHF"))
            energies.append(dict(N=N, x=x, pattern="any", sector=list(B_s), L=0, E=float(reference(N, x, B_s)["E"]), source="UHF"))
    np.savez_compressed(os.path.join(V2_DIR, "phase5_params.npz"), **npz)
    save_v2(NAME, __file__,
            dict(Ns=list(NS_), xs=list(XS), patterns=list(PATTERNS), Ls=[0, 1, 2], devices=DEVICE, optimization_level=3,
                 seed_transpiler=7, pre_init="ffsim.qiskit.PRE_INIT", bases=list(ns.BASES),
                 measurement="z: all diagonal terms; even/odd: Givens(pi/4) on hop pairs (n, n+1), n even/odd, both "
                             "flavors; 3 circuits per energy, each resolving N0 and N1",
                 B_sector="flavor-exchanged triplet circuit", protocol=dict(cold=N_COLD, noise=NOISE, screen=SCREEN, cap=CAP)),
            dict(circuits=circs, energies=energies),
            seeds=dict(base=SEED, transpiler=7), uncertainty="none: deterministic optimization and compilation")


if __name__ == "__main__":
    main()
