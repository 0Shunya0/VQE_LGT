"""
Phase 3 circuit costs: the UHF preparation followed by L LUCJ layers (with the final
orbital rotation), as ffsim's PrepareSlaterDeterminantJW + UCJOpSpinUnbalancedJW, in
ffsim's qubit order (qubits 0..N-1 flavor 0, N..2N-1 flavor 1).

Qiskit transpile: basis [cx, rz, sx, x], optimization level 3, seed_transpiler 7,
ffsim's PRE_INIT stage (merges the Slater preparation with the first orbital rotation),
on three coupling maps:
  all_to_all,
  line   : CouplingMap.from_line(2N), routing chosen by the transpiler (SWAPs included),
  ladder : two flavor lines + same-site rungs (heavy-hex / square-lattice style).
Random parameters N(0, 0.5^2) (seeded), so no gate is accidentally trivial; the UHF
orbitals are those of x = 1 (the count does not depend on x).
Per (N, pattern): L = 0 (UHF only) and L = 1..L_max(N) of phase3_lucj's tiers, the
per-layer increments CX(L) - CX(L-1), and VF2Layout's verdict on whether a SWAP-free
layout exists on the line and on the ladder.  For 2N <= 12 the compiled circuit's state is
checked against lucj.LUCJ.state (the line transpile).

Run:  python scripts/phase3_gates.py [--workers 3]
Output: results/v2/phase3_gates.json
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
import schwinger.freefermion as ff
import schwinger.lattice as lat
import schwinger.lucj as lucj
from schwinger.results_io import cached, save_v2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phase3_lucj import HF_RANDOM, HF_SEED, HF_TOL, NS, PATTERNS, sectors, tier  # noqa: E402

NAME = "phase3_gates"
SEED, TRANSPILE_SEED, SV_MAX_QUBITS = 20261222, 7, 12
BASIS = ["cx", "rz", "sx", "x"]


def ladder(N):
    from qiskit.transpiler import CouplingMap
    e = [(i, i + 1) for i in range(N - 1)] + [(N + i, N + i + 1) for i in range(N - 1)] + [(i, N + i) for i in range(N)]
    return CouplingMap(e + [(b, a) for a, b in e])


def _virtual_statevector(qc):
    from qiskit.quantum_info import Statevector
    sv = Statevector(qc).data
    n = qc.num_qubits
    if qc.layout is None:
        return sv
    final = qc.layout.final_index_layout(filter_ancillas=True)
    t = sv.reshape([2] * n)
    return t.transpose([n - 1 - final[n - 1 - k] for k in range(n)]).reshape(-1)


def _swap_free(qc, cmap):
    from qiskit import transpile
    from qiskit.transpiler import PassManager
    from qiskit.transpiler.passes import VF2Layout
    from qiskit.transpiler.passes.layout.vf2_layout import VF2LayoutStopReason
    pm = PassManager([VF2Layout(cmap, seed=TRANSPILE_SEED, call_limit=10 ** 7)])
    pm.run(transpile(qc, basis_gates=BASIS, optimization_level=0))
    return pm.property_set["VF2Layout_stop_reason"] == VF2LayoutStopReason.SOLUTION_FOUND


def point(job):
    N, p, L = job

    def compute():
        import ffsim
        from qiskit import QuantumCircuit
        from qiskit.transpiler import CouplingMap, generate_preset_pass_manager
        s = sectors(N)[0]
        model = ff.Model(N, 1.0)
        R = ff.hartree_fock(model, "R", s, n_random=HF_RANDOM, seed=HF_SEED, tol=HF_TOL)
        U = ff.hartree_fock(model, "U", s, n_random=HF_RANDOM, seed=HF_SEED, tol=HF_TOL, seeds=[R["rho"]])
        qc = QuantumCircuit(2 * N)
        qc.append(ffsim.qiskit.PrepareSlaterDeterminantJW(N, (range(s[0]), range(s[1])),
                                                          orbital_rotation=tuple(U["orbitals"])), range(2 * N))
        ref = None
        if L > 0:
            A = lucj.LUCJ(N, 1.0, s, L, p, U["orbitals"])
            th = np.random.default_rng([SEED, N, PATTERNS.index(p), L]).normal(0, 0.5, A.n_params)
            qc.append(ffsim.qiskit.UCJOpSpinUnbalancedJW(A.ffsim_operator(th)), range(2 * N))
            if 2 * N <= SV_MAX_QUBITS:
                ref = np.zeros(4 ** N, complex)
                ref[lat.sector_labels(N, s)] = A.state(th)
        out = dict(N=N, pattern=p, L=L, sector=list(s),
                   n_params=0 if L == 0 else lucj.n_params(N, L, p))
        maps = dict(all_to_all=None, line=CouplingMap.from_line(2 * N), ladder=ladder(N))
        for name, cmap in maps.items():
            t0 = time.time()
            pm = generate_preset_pass_manager(3, basis_gates=BASIS, coupling_map=cmap, seed_transpiler=TRANSPILE_SEED)
            pm.pre_init = ffsim.qiskit.PRE_INIT
            t = pm.run(qc)
            row = dict(cx=int(t.count_ops().get("cx", 0)), depth=int(t.depth()),
                       cx_depth=int(t.depth(lambda g: g.operation.num_qubits == 2)), seconds=round(time.time() - t0, 1))
            if ref is not None:
                row["overlap_with_lucj_state"] = float(abs(np.vdot(ref, _virtual_statevector(t))))
            out[name] = row
        if L in (0, 1, 2):
            out["swap_free_line"] = _swap_free(qc, maps["line"])
            out["swap_free_ladder"] = _swap_free(qc, maps["ladder"])
        return out
    return cached(NAME, __file__, f"N{N}_{p}_L{L}", compute)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    jobs = [(N, p, L) for N in NS for p in PATTERNS for L in range(0 if p == PATTERNS[0] else 1, tier(N)["L_max"] + 1)]
    jobs.sort(key=lambda j: -(j[0] ** 2) * max(j[2], 1))
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(point, jobs))
    by = {(r["N"], r["pattern"], r["L"]): r for r in rows}
    for N in NS:                                    # L = 0 is pattern-free
        for p in PATTERNS[1:]:
            by[N, p, 0] = dict(by[N, PATTERNS[0], 0], pattern=p)
    data = []
    for N in NS:
        for p in PATTERNS:
            Ls = sorted(L for (n, q, L) in by if n == N and q == p)
            pts = [by[N, p, L] for L in Ls]
            inc = {m: [pts[i][m]["cx"] - pts[i - 1][m]["cx"] for i in range(1, len(pts))] for m in ("all_to_all", "line", "ladder")}
            data.append(dict(N=N, pattern=p, points=pts, cx_per_layer=inc,
                             n_params_per_layer=lucj.n_params(N, 1, p, final=False), n_params_final_rotation=2 * N * N))
    save_v2(NAME, __file__,
            dict(basis_gates=BASIS, optimization_level=3, seed_transpiler=TRANSPILE_SEED, pre_init="ffsim.qiskit.PRE_INIT",
                 parameters="N(0, 0.5^2), numpy default_rng([seed, N, pattern index, L])", x_for_UHF_orbitals=1.0,
                 sector="central", statevector_check_max_qubits=SV_MAX_QUBITS,
                 swap_free_check="VF2Layout on the two-qubit-gate circuit (opt level 0), L <= 2"),
            data, seeds=dict(numpy=SEED, transpiler=TRANSPILE_SEED),
            uncertainty="none: deterministic compilation of one seeded random parameter set per point")


if __name__ == "__main__":
    main()
