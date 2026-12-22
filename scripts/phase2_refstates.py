"""
Phase 2, reference-state study (replaces v1 Table V).

The v1 ansatz (XX+YY on adjacent interleaved qubits, then Rz; schwinger/v1circuit.py)
at x = 16 in the neutral sector, started from EVERY computational-basis product state
of the two flavor sectors adjacent to a level crossing, on a K window centred on the
corrected crossings of results/v2/phase1_ksweep.json:
    N = 3:  |K| = 2.8628        sectors (1,1) | (0,2)
    N = 4:  |K| = 2.4573        sectors (2,2) | (1,3)
            |K| = 6.3648        sectors (1,3) | (0,4)
(positive K; the negative-K crossings are their flavor mirrors).

Every state of this circuit is a Slater determinant with the reference's total number,
so the best it can do is E_GHF(K).  For each reference and K the layer count L grows
from 1 until the best of R converged (L-BFGS, analytic gradient) runs reaches
E_GHF within REACH_TOL |E_GHF|, then one more layer confirms it.
L_min(reference, K) is the first L that reaches.  We also record the relative error
against the exact energy at every L.

Run in the v2 environment:  python scripts/phase2_refstates.py [--workers 16]
Output: results/v2/phase2_refstates.json
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import schwinger.freefermion as ff
import schwinger.lattice as lat
import schwinger.v1circuit as v1c
from schwinger.results_io import V2_DIR, cached, save_v2

X = 16.0
OFFSETS = (-0.5, -0.2, 0.0, 0.2, 0.5)
RESTARTS, L_MAX, SEED = 8, 8, 20261218
REACH_TOL = 1e-8


def windows():
    with open(os.path.join(V2_DIR, "phase1_ksweep.json"), encoding="utf-8") as f:
        ks = {r["N"]: r for r in json.load(f)["data"]}
    out = []
    for N in (3, 4):
        for c in ks[N]["crossings"]:
            if c["K"] > 0:
                out.append(dict(N=N, K_c=c["K"], below=tuple(c["sector_below"]), above=tuple(c["sector_above"]),
                                sector_offsets=ks[N]["sector_offsets"]))
    return out


def product_references(N, sector):
    """Occupied blocked modes of every basis state in the flavor sector."""
    out = []
    for s0 in lat.strings(N, sector[0]):
        for s1 in lat.strings(N, sector[1]):
            out.append([n for n in range(N) if (s0 >> n) & 1] + [N + n for n in range(N) if (s1 >> n) & 1])
    return out


def ghf(N, K):
    model = ff.Model(N, X, K)
    M = lat.neutral_filling(N)
    seeds = [ff.hartree_fock(model, "U", s, n_random=4, seed=SEED)["rho"] for s in lat.neutral_sectors(N)]
    G = ff.hartree_fock(model, "G", M, n_random=8, seed=SEED, seeds=seeds)
    return G["E"]


def exact(N, K, offsets):
    """Exact ground energy from the sector energies at K = 0 (exactly linear in K inside a sector)."""
    slope = 2 * np.sqrt(X)
    return min(e + slope * int(k.split(",")[0]) * K for k, e in offsets.items())


def one(job):
    N, K, ref, E_G, E_ex = job
    model, rho0 = ff.Model(N, X, K), v1c.reference_rho(N, ref)
    rows, L_min = [], None
    for L in range(1, L_MAX + 1):
        r = v1c.vqe_bfgs(v1c.Circuit(N, L), model, rho0, RESTARTS, SEED + 100 * L)
        ok = r["E"] - E_G <= REACH_TOL * abs(E_G)
        rows.append(dict(L=L, E=r["E"], minus_GHF=r["E"] - E_G, rel_err_exact=(r["E"] - E_ex) / abs(E_ex),
                         fraction_reaching=float(np.mean(np.array(r["energies"]) - E_G <= REACH_TOL * abs(E_G)))))
        if ok and L_min is None:
            L_min = L
        if L_min is not None and L > L_min:
            break
    return dict(L_min=L_min, rows=rows)


def run(job):
    N, K, ref = job[0], job[1], job[2]
    key = f"N{N}_K{K:.4f}_ref{'-'.join(map(str, ref))}"
    return cached("phase2_refstates", __file__, key, lambda: one(job))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    t0 = time.time()
    plan = []
    for w in windows():
        for d in OFFSETS:
            K = round(w["K_c"] + d, 10)
            E_G = cached("phase2_refstates", __file__, f"ghf_N{w['N']}_K{K:.4f}", lambda: ghf(w["N"], K))
            E_ex = exact(w["N"], K, w["sector_offsets"])
            target = w["below"] if d < 0 else w["above"] if d > 0 else None      # exact ground-state sector
            for sec in (w["below"], w["above"]):
                for ref in product_references(w["N"], sec):
                    plan.append(dict(window=f"N{w['N']}_Kc{w['K_c']:.4f}", N=w["N"], K_c=w["K_c"], K=K, offset=d,
                                     sector=list(sec), target_sector=None if target is None else list(target),
                                     in_target=None if target is None else sec == target, reference=ref,
                                     E_GHF=E_G, E_exact=E_ex))
    jobs = [(p["N"], p["K"], p["reference"], p["E_GHF"], p["E_exact"]) for p in plan]
    with ProcessPoolExecutor(a.workers) as pool:
        res = list(pool.map(run, jobs, chunksize=4))
    rows = [dict(p, **r) for p, r in zip(plan, res)]
    summary = []
    for wname in dict.fromkeys(r["window"] for r in rows):
        for d in OFFSETS:
            for sec in dict.fromkeys(tuple(r["sector"]) for r in rows if r["window"] == wname):
                sel = [r for r in rows if r["window"] == wname and r["offset"] == d and tuple(r["sector"]) == sec]
                Ls = [r["L_min"] for r in sel]
                summary.append(dict(window=wname, offset=d, K=sel[0]["K"], sector=list(sec), in_target=sel[0]["in_target"],
                                    n_references=len(sel), L_min_values=sorted(set(l for l in Ls if l is not None)),
                                    L_min_counts={str(l): Ls.count(l) for l in sorted(set(Ls), key=lambda v: (v is None, v))},
                                    E_GHF=sel[0]["E_GHF"], E_exact=sel[0]["E_exact"],
                                    rel_err_GHF=(sel[0]["E_GHF"] - sel[0]["E_exact"]) / abs(sel[0]["E_exact"])))
    save_v2("phase2_refstates", __file__,
            dict(x=X, offsets=OFFSETS, restarts=RESTARTS, L_max=L_MAX, reach_tol=REACH_TOL, optimizer="L-BFGS-B, analytic gradient"),
            dict(summary=summary, runs=rows), seeds=dict(numpy=SEED, per_layer="SEED + 100 L"),
            uncertainty="none statistical: L_min is the first L at which the best of the restarts reaches E_GHF")
    print(f"{len(rows)} runs in {time.time() - t0:.0f}s")
    for s in summary:
        print(f"{s['window']:>14} dK={s['offset']:+.1f} K={s['K']:.4f} sector {tuple(s['sector'])} target={s['in_target']} "
              f"n={s['n_references']:>2} L_min counts {s['L_min_counts']}  rel err GHF {s['rel_err_GHF']:.2e}")


if __name__ == "__main__":
    main()
