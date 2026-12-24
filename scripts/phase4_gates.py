"""
Phase 4 gate counts: the heavy-hex correction to Phase 3, and the CX table behind the
matched-CX ansatz comparison.

IBM heavy-hex has no 4-cycles, so Phase 3's local (ladder) LUCJ pattern is SWAP-free only on
a square lattice.  This script adds ffsim's heavy-hex LUCJ pattern (inter-flavor pairs (p, p)
for p % 4 == 0, `schwinger.ansatze.interaction_pairs`) and compiles all three patterns on a
heavy-hex coupling map (FakeMarrakesh's, 156 qubits, no noise information used).

Compilation exactly as phase3_gates: UHF preparation + L layers (final orbital rotation),
basis [cx, rz, sx, x], optimization level 3, seed_transpiler 7, ffsim PRE_INIT, random
parameters N(0, 0.5^2).  Maps: all_to_all, line, ladder (square-lattice style) and heavy_hex.
  LUCJ: N = 2..12; L = 0..4 for N <= 8, L = 0..2 above; full and local on heavy_hex (their
        line / ladder / all-to-all counts are in phase3_gates.json), heavyhex on all four.
  SWAP-free checks at L = 1 (VF2Layout on the compiled two-qubit-gate circuit): each pattern
        on heavy_hex and on the ladder; plus a graph check that the pattern's interaction
        graph with every inter-flavor rung replaced by a 2-edge path through one extra
        (bridge) qubit embeds in heavy-hex.
  HW and v1 (N = 2..6, L = 1, 2) on line and heavy_hex, to confirm the per-layer formulas
        (2N - 1 and 2 (2N - 1) CX) used for the matched-CX comparison.
The 'matched' table: for N = 2..6 the layer counts at matched parameter count (target: LUCJ
local, L = 1) and at matched CX count (targets: LUCJ local L = 1 on the line, LUCJ heavyhex
L = 1 on heavy_hex).

Run:  python scripts/phase4_gates.py [--workers 12]
Output: results/v2/phase4_gates.json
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
import schwinger.freefermion as ff
from schwinger.results_io import cached, save_v2
from phase3_gates import BASIS, TRANSPILE_SEED, _swap_free, ladder  # noqa: E402
from phase3_lucj import HF_RANDOM, HF_SEED, HF_TOL, sectors  # noqa: E402

NAME = "phase4_gates"
SEED = 20261223
NS = tuple(range(2, 13))
NS_SMALL = tuple(range(2, 7))


def heavy_hex():
    from qiskit_ibm_runtime.fake_provider import FakeMarrakesh
    return FakeMarrakesh().coupling_map


def maps(N):
    from qiskit.transpiler import CouplingMap
    return dict(all_to_all=None, line=CouplingMap.from_line(2 * N), ladder=ladder(N), heavy_hex=heavy_hex())


def L_max(N):
    return 4 if N <= 8 else 2


def compile_counts(qc, cmap):
    import ffsim
    from qiskit.transpiler import generate_preset_pass_manager
    t0 = time.time()
    pm = generate_preset_pass_manager(3, basis_gates=BASIS, coupling_map=cmap, seed_transpiler=TRANSPILE_SEED)
    pm.pre_init = ffsim.qiskit.PRE_INIT
    t = pm.run(qc)
    return dict(cx=int(t.count_ops().get("cx", 0)), depth=int(t.depth()),
                cx_depth=int(t.depth(lambda g: g.operation.num_qubits == 2)), seconds=round(time.time() - t0, 1))


def pattern_graph(N, pattern, bridged=False):
    import rustworkx as rx
    aa, ab, _ = az.interaction_pairs(N, pattern)
    g = rx.PyGraph()
    g.add_nodes_from(range(2 * N))
    for f in (0, 1):
        g.add_edges_from_no_data([(f * N + i, f * N + i + 1) for i in range(N - 1)])
    for i, j in ab:
        if bridged:
            b = g.add_node(None)
            g.add_edges_from_no_data([(i, b), (b, N + j)])
        else:
            g.add_edge(i, N + j, None)
    return g


def embeds(N, pattern, bridged):
    import rustworkx as rx
    hh = heavy_hex().graph.to_undirected(multigraph=False)
    return bool(rx.is_subgraph_isomorphic(hh, pattern_graph(N, pattern, bridged), induced=False, call_limit=10 ** 7))


def lucj_point(job):
    N, p, L, which = job

    def compute():
        import ffsim
        from qiskit import QuantumCircuit
        s = sectors(N)[0]
        model = ff.Model(N, 1.0)
        R = ff.hartree_fock(model, "R", s, n_random=HF_RANDOM, seed=HF_SEED, tol=HF_TOL)
        U = ff.hartree_fock(model, "U", s, n_random=HF_RANDOM, seed=HF_SEED, tol=HF_TOL, seeds=[R["rho"]])
        qc = QuantumCircuit(2 * N)
        qc.append(ffsim.qiskit.PrepareSlaterDeterminantJW(N, (range(s[0]), range(s[1])),
                                                          orbital_rotation=tuple(U["orbitals"])), range(2 * N))
        if L > 0:
            A = az.LUCJPairs(N, 1.0, s, L, p, U["orbitals"])
            th = np.random.default_rng([SEED, N, az.ALL_PATTERNS.index(p), L]).normal(0, 0.5, A.n_params)
            qc.append(ffsim.qiskit.UCJOpSpinUnbalancedJW(A.ffsim_operator(th)), range(2 * N))
        out = dict(N=N, pattern=p, L=L, n_params=0 if L == 0 else az.n_params_lucj(N, L, p))
        M = maps(N)
        for name in which:
            out[name] = compile_counts(qc, M[name])
        if L == 1:
            out["swap_free_heavy_hex"] = _swap_free(qc, M["heavy_hex"])
            out["swap_free_ladder"] = _swap_free(qc, M["ladder"])
            if p != "full":
                out["pattern_graph_embeds_heavy_hex"] = embeds(N, p, False)
                out["bridged_pattern_graph_embeds_heavy_hex"] = embeds(N, p, True)
        return out
    return cached(NAME, __file__, f"lucj_N{N}_{p}_L{L}", compute)


def hw_circuit(N, L, rng):
    from qiskit import QuantumCircuit
    A = az.HWEfficient(N, L)
    qc = QuantumCircuit(2 * N)
    th = rng.uniform(-np.pi, np.pi, A.n_params)
    for kind, q, k in A.gates:
        if kind == "cx":
            qc.cx(*q)
        else:
            getattr(qc, kind)(th[k], q)
    return qc


def v1_circuit(N, L, rng):
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import XXPlusYYGate
    order = az.line_order(N)
    qc = QuantumCircuit(2 * N)
    for _ in range(L):
        for a, b in zip(order[:-1], order[1:]):
            qc.append(XXPlusYYGate(rng.uniform(-np.pi, np.pi)), [a, b])
        for q in order:
            qc.rz(rng.uniform(-np.pi, np.pi), q)
    return qc


def other_point(job):
    kind, N, L = job

    def compute():
        rng = np.random.default_rng([SEED, N, L, 0 if kind == "hw" else 1])
        qc = (hw_circuit if kind == "hw" else v1_circuit)(N, L, rng)
        M = maps(N)
        out = dict(kind=kind, N=N, L=L, formula=(2 * N - 1) * L * (1 if kind == "hw" else 2))
        for name in ("line", "heavy_hex"):
            out[name] = compile_counts(qc, M[name])
        return out
    return cached(NAME, __file__, f"{kind}_N{N}_L{L}", compute)


def dispatch(job):
    return lucj_point(job[1]) if job[0] == "lucj" else other_point(job[1])


def matched(lucj_rows):
    """Depths at matched parameter count and matched CX count (see module docstring)."""
    by = {(r["N"], r["pattern"], r["L"]): r for r in lucj_rows}
    out = []
    for N in NS_SMALL:
        P = az.n_params_lucj(N, 1, "local")
        hw_p = lambda L: 4 * N * (L + 1)                         # noqa: E731
        v1_p = lambda L: (4 * N - 1) * L                         # noqa: E731
        hw_c = lambda L: (2 * N - 1) * L                         # noqa: E731
        v1_c = lambda L: 2 * (2 * N - 1) * L                     # noqa: E731

        def best(f, target):
            Ls = range(1, 200)
            return min(Ls, key=lambda L: (abs(f(L) - target), -L))
        row = dict(N=N, param_target=P, lucj_local_params=P, lucj_heavyhex_params=az.n_params_lucj(N, 1, "heavyhex"),
                   L_params=dict(hw=best(hw_p, P), v1=best(v1_p, P)))
        row["params_at_L_params"] = dict(hw=hw_p(row["L_params"]["hw"]), v1=v1_p(row["L_params"]["v1"]))
        for m, pat in (("line", "local"), ("heavy_hex", "heavyhex")):
            C = by[N, pat, 1][m]["cx"] if m in by[N, pat, 1] else None
            row[f"cx_target_{m}"] = dict(pattern=pat, cx=C)
            row[f"L_cx_{m}"] = dict(hw=best(hw_c, C), v1=best(v1_c, C))
            row[f"cx_at_L_cx_{m}"] = dict(hw=hw_c(row[f"L_cx_{m}"]["hw"]), v1=v1_c(row[f"L_cx_{m}"]["v1"]))
        row["lucj_cx"] = {f"{p}_{m}": by[N, p, 1].get(m, {}).get("cx") for p in ("local", "heavyhex")
                          for m in ("line", "heavy_hex", "ladder")}
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    jobs = []
    for N in NS:
        for L in range(0, L_max(N) + 1):
            if L == 0:
                jobs.append(("lucj", (N, "local", 0, ("all_to_all", "line", "ladder", "heavy_hex"))))
                continue
            for p in ("full", "local"):
                jobs.append(("lucj", (N, p, L, ("heavy_hex",) + (("line", "ladder") if p == "local" and N <= 6 else ()))))
            jobs.append(("lucj", (N, "heavyhex", L, ("all_to_all", "line", "ladder", "heavy_hex"))))
    for N in NS_SMALL:
        for L in (1, 2):
            jobs += [("other", ("hw", N, L)), ("other", ("v1", N, L))]
    jobs.sort(key=lambda j: -(j[1][0] if j[0] == "lucj" else j[1][1]) ** 2 * max(j[1][2] if j[0] == "lucj" else 1, 1))
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(dispatch, jobs))
    lucj_rows = [r for r, j in zip(rows, jobs) if j[0] == "lucj"]
    for r in list(lucj_rows):                                       # L = 0 is pattern-free
        if r["L"] == 0:
            for p in ("full", "heavyhex"):
                lucj_rows.append(dict(r, pattern=p))
    other = [r for r, j in zip(rows, jobs) if j[0] == "other"]
    formula_ok = all(r[m]["cx"] == r["formula"] for r in other for m in ("line", "heavy_hex"))
    lucj_rows.sort(key=lambda r: (r["N"], az.ALL_PATTERNS.index(r["pattern"]), r["L"]))
    per_layer = []
    for N in NS:
        for p in az.ALL_PATTERNS:
            pts = [r for r in lucj_rows if r["N"] == N and r["pattern"] == p]
            per_layer.append(dict(N=N, pattern=p, heavy_hex=[pts[i]["heavy_hex"]["cx"] - pts[i - 1]["heavy_hex"]["cx"]
                                                             for i in range(1, len(pts))]))
    save_v2(NAME, __file__,
            dict(basis_gates=BASIS, optimization_level=3, seed_transpiler=TRANSPILE_SEED, pre_init="ffsim.qiskit.PRE_INIT",
                 heavy_hex_map="FakeMarrakesh coupling map (156 qubits); counts use the map only, no noise data",
                 heavyhex_pattern="aa, bb: (p, p+1); ab: (p, p) for p % 4 == 0 (ffsim heavy-hex LUCJ)",
                 parameters="N(0, 0.5^2), numpy default_rng([seed, N, pattern index in (full, local, heavyhex), L])",
                 x_for_UHF_orbitals=1.0, sector="central",
                 bridged_check="rustworkx subgraph isomorphism (non-induced) of the pattern graph, rungs subdivided "
                               "by one bridge node, into the heavy-hex graph"),
            dict(lucj=lucj_rows, cx_per_layer_heavy_hex=per_layer, hw_v1=other, hw_v1_formula_confirmed=formula_ok,
                 matched=matched(lucj_rows)),
            seeds=dict(numpy=SEED, transpiler=TRANSPILE_SEED),
            uncertainty="none: deterministic compilation of one seeded random parameter set per point")


if __name__ == "__main__":
    main()
