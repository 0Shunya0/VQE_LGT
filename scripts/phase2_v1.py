"""
Phase 2: the v1 ansatz is Hartree-Fock; classically seeded circuits; parameter counts.

(A) v1 optima.  Every v1 optimum behind the old Tables IV (K = 0, x = 16) and V
    (N = 3, x = 16, K = 4.0-5.0) is rerun with v1's optimizer protocol (COBYLA,
    rhobeg 0.5, uniform(-pi, pi) starts, v1's restart and iteration budgets and seeds),
    in v1's sector (N_0 + N_1 = N, half filling) and with v1's reference state, using
    the free-fermion form of the circuit (schwinger/v1circuit.py).  The one v1
    parameter vector stored in the repo (results/theta_N3_L2_K0.json) is used as is.
    At each optimum the state vector comes from the LEGACY circuit code
    (core.gauge_invariant_ansatz), and from it: the 2N x 2N 1-RDM and its natural
    occupations, the Wick energy of that 1-RDM against <psi|H|psi>, <N_0>, <N_1>,
    Var(N_0), the flavor-spin vector <S> (S_+ = sum_n c^dag_{n,0} c_{n,1},
    S_z = (N_0 - N_1)/2), |<S>| and <S^2>.  These are compared with GHF and UHF at the same total number, with
    the exact energy, and with the best of 16 converged (L-BFGS) runs of the same
    circuit.
(B) Layers the v1 circuit needs to reach E_GHF (converged runs, K = 0, x = 16, N = 2..6).
(C) Classically seeded circuits, neutral sector, K = 0, x = 16, N = 2..6: the UHF
    Slater determinant (central sector) and the GHF one as ffsim state-preparation
    gates, energy against E_HF, compiled with Qiskit (CX + 1q basis, optimization
    level 3, all-to-all and a line of qubits) and checked against our state vector
    up to a global phase; two-qubit gate counts and parameters against the v1 circuit.
    Also: VQE over the UHF orbital rotation from random starts.
(D) Parameter counts and natural occupations of exact ground states.

Run in the v2 environment:  python scripts/phase2_v1.py [--workers 16]
Output: results/v2/phase2_v1_slater.json, phase2_seeded.json, phase2_params.json
"""
import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from math import ceil, comb

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import schwinger.freefermion as ff
import schwinger.lattice as lat
import schwinger.v1circuit as v1c
from schwinger import core
from schwinger.results_io import cached, save_v2

X = 16.0
SEED = 20261218
N_CONVERGED = 16
L_SCAN = range(1, 9)
SLATER_TOL = 1e-10
REACH_TOL = 1e-8                      # relative: E_VQE - E_GHF <= REACH_TOL |E_GHF| counts as reached
TRANSPILE_SEED = 7

# v1 optimizer budgets: core.run_vqe_scaling as used for Table IV (figures/make_fig2.py,
# experiments/regen_precomputed_fig2.py: 6 restarts, maxiter 2500, seed 42; N >= 4 best of
# seeds 42-45), and experiments/exp06 / exp11 for Table V.
TABLE_IV = [(2, 1), (2, 2), (3, 1), (3, 2), (4, 1), (4, 2), (4, 3), (4, 4), (4, 5), (5, 1), (5, 2), (6, 1)]
TABLE_V = [(4.0, 2), (4.5, 2), (5.0, 2), (4.5, 3), (4.5, 4)]


def v1_points():
    pts = []
    stored = {(r["N"], r["L"]): r["E"] for r in json.load(open(os.path.join(ROOT, "results", "precomputed_N456.json")))}
    th = json.load(open(os.path.join(ROOT, "results", "theta_N3_L2_K0.json")))
    stored[(3, 2)] = th["energy"]
    for N, L in TABLE_IV:
        seeds = [42] if N <= 3 else [42, 43, 44, 45]
        pts.append(dict(table="IV", N=N, L=L, K=0.0, restarts=6, maxiter=2500, seeds=seeds,
                        E_v1_file=stored.get((N, L)),
                        source=("results/precomputed_N456.json" if N >= 4 else
                                "results/theta_N3_L2_K0.json" if (N, L) == (3, 2) else None)))
    best = {}
    with open(os.path.join(ROOT, "results", "boundary_restart_scaling_N3.csv")) as f:
        for r in csv.DictReader(f):
            k = (float(r["K"]), int(r["L"]))
            best[k] = min(best.get(k, np.inf), float(r["energy"]))
    for i, (K, L) in enumerate(TABLE_V):
        pts.append(dict(table="V", N=3, L=L, K=K, restarts=32 if L == 2 else 8, maxiter=4000 if L == 2 else 2000,
                        seeds=[70000 + [4.0, 4.5, 5.0].index(K)] if L == 2 else [80000 + L],
                        E_v1_file=best.get((K, L)), source="results/boundary_restart_scaling_N3.csv"))
    return pts, th


def sector_exact(N, K, total):
    """Exact ground energy at fixed total number (min over flavor sectors)."""
    return min(float(lat.lowest(lat.build_H_sector(N, X, s, K), 1)[0][0])
               for s in [(a, total - a) for a in range(N + 1) if 0 <= total - a <= N])


def hf_at_total(N, K, total, n_random=8):
    """GHF and the lowest UHF over flavor sectors at fixed total number."""
    model = ff.Model(N, X, K)
    uhf = {}
    for a in range(N + 1):
        if 0 <= total - a <= N:
            s = (a, total - a)
            uhf[s] = ff.hartree_fock(model, "U", s, n_random=n_random, seed=SEED)
    low = min(uhf, key=lambda s: uhf[s]["E"])
    G = ff.hartree_fock(model, "G", total, n_random=n_random, seed=SEED, seeds=[u["rho"] for u in uhf.values()])
    return G, uhf[low], low, {f"{s[0]},{s[1]}": u["E"] for s, u in uhf.items()}


def diagnostics(N, L, K, theta):
    """Slater-determinant checks on the LEGACY state vector at parameters theta."""
    psi = lat.state_to_blocked(core.gauge_invariant_ansatz(np.asarray(theta), core.make_psi0(N), 2 * N, L), N)
    H = lat.build_H(N, X, K)
    rho = ff.rdm(psi, N)
    occ = ff.natural_occupations(rho)
    n0 = lat.number_diag(N, 0)
    p = np.abs(psi) ** 2
    h = np.zeros((2 * N, 2 * N))
    for n in range(N):
        h[lat.mode(n, 0, N), lat.mode(n, 1, N)] = 1
    Sp = v1c.one_body_operator(h, N)
    Sz = (n0 - lat.number_diag(N, 1)) / 2
    S2 = float(np.vdot(Sp @ psi, Sp @ psi).real + p @ (Sz ** 2 + Sz))
    sx, sy, sz = ff.flavor_spin(rho, N)
    spin = dict(Sx=sx, Sy=sy, Sz=sz, S_abs=float(np.sqrt(sx ** 2 + sy ** 2 + sz ** 2)), S2=S2,
                Sx_direct=float(np.vdot(psi, Sp @ psi).real), Sz_direct=float(p @ Sz))
    return dict(flavor_spin=spin, E_circuit=float(np.vdot(psi, H @ psi).real), E_wick=ff.Model(N, X, K).energy(rho),
                natural_occupations=[float(o) for o in occ], max_occ_deviation=float(np.abs(occ - np.round(occ)).max()),
                N0=float(p @ n0), N1=float(p @ lat.number_diag(N, 1)), var_N0=float(p @ n0 ** 2 - (p @ n0) ** 2),
                norm=float(p.sum()))


def v1_point(pt):
    N, L, K = pt["N"], pt["L"], pt["K"]
    total = N                                              # v1 sector: half filling
    circ, model = v1c.Circuit(N, L), ff.Model(N, X, K)
    rho0 = v1c.reference_rho(N, v1c.v1_reference_modes(N))
    runs = [v1c.vqe_cobyla(circ, model, rho0, pt["restarts"], s, pt["maxiter"]) for s in pt["seeds"]]
    rerun = min(runs, key=lambda r: r["E"])
    conv = v1c.vqe_bfgs(circ, model, rho0, N_CONVERGED, SEED)
    G, U, low, uhf = hf_at_total(N, K, total)
    E_ex = sector_exact(N, K, total)
    d = diagnostics(N, L, K, rerun["theta"])
    return dict(pt, total_number=total, E_rerun=rerun["E"], nfev_rerun=int(sum(sum(r["nfev"]) for r in runs)),
                theta_rerun=[float(t) for t in rerun["theta"]], E_converged=conv["E"],
                E_GHF=G["E"], E_UHF=U["E"], UHF_sector=list(low), UHF_sectors=uhf, E_exact=E_ex,
                GHF_flavor_mixing=float(np.linalg.norm(G["rho"][:N, N:])),
                rel_err_rerun=(rerun["E"] - E_ex) / abs(E_ex), rel_err_GHF=(G["E"] - E_ex) / abs(E_ex),
                rerun_minus_GHF=rerun["E"] - G["E"], converged_minus_GHF=conv["E"] - G["E"],
                GHF_minus_UHF=G["E"] - U["E"], diagnostics=d,
                wick_minus_circuit=d["E_wick"] - d["E_circuit"], free_fermion_minus_legacy=rerun["E"] - d["E_circuit"])


def layer_scan(N):
    """Converged v1 energy vs L at K = 0 (v1 sector) and the first L that reaches E_GHF."""
    G, U, low, _ = hf_at_total(N, 0.0, N)
    model, rho0 = ff.Model(N, X), v1c.reference_rho(N, v1c.v1_reference_modes(N))
    rows, L_reach = [], None
    for L in L_SCAN:
        r = v1c.vqe_bfgs(v1c.Circuit(N, L), model, rho0, N_CONVERGED, SEED + L)
        reached = r["E"] - G["E"] <= REACH_TOL * abs(G["E"])
        rows.append(dict(L=L, n_params=L * (4 * N - 1), E=r["E"], minus_GHF=r["E"] - G["E"],
                         fraction_of_restarts_reaching=float(np.mean(np.array(r["energies"]) - G["E"] <= REACH_TOL * abs(G["E"]))),
                         reached=bool(reached)))
        if reached and L_reach is None:
            L_reach = L
        if L_reach is not None and L >= L_reach + 1:
            break
    return dict(N=N, total_number=N, E_GHF=G["E"], E_UHF=U["E"], E_exact=sector_exact(N, 0.0, N), rows=rows,
                L_reach_GHF=L_reach)


# --- (C) seeded circuits --------------------------------------------------------------

def _virtual_statevector(qc):
    from qiskit.quantum_info import Statevector
    sv = Statevector(qc).data
    n = qc.num_qubits
    if qc.layout is None:
        return sv
    final = qc.layout.final_index_layout(filter_ancillas=True)        # virtual -> physical
    t = sv.reshape([2] * n)                                             # axis k = physical qubit n-1-k
    axes = [n - 1 - final[n - 1 - k] for k in range(n)]
    return t.transpose(axes).reshape(-1)


def _compile(gate, n_qubits, psi_ref, line):
    from qiskit import QuantumCircuit, transpile
    from qiskit.transpiler import CouplingMap
    qc = QuantumCircuit(n_qubits)
    qc.append(gate, range(n_qubits))
    out = {}
    for name, cmap in (("all_to_all", None), ("line", CouplingMap.from_line(n_qubits) if line else None)):
        if cmap is None and name == "line":
            continue
        t = transpile(qc, basis_gates=["cx", "rz", "sx", "x"], coupling_map=cmap, optimization_level=3,
                      seed_transpiler=TRANSPILE_SEED)
        sv = _virtual_statevector(t)
        ov = abs(np.vdot(psi_ref, sv))
        out[name] = dict(cx=int(t.count_ops().get("cx", 0)), depth=t.depth(), overlap_with_reference=float(ov))
    return out


def v1_qiskit_circuit(N, L, theta):
    """The v1 circuit in Qiskit (v1 qubit q -> Qiskit qubit 2N-1-q), checked against the legacy state."""
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import XXPlusYYGate
    nq = 2 * N
    qc = QuantumCircuit(nq)
    psi0 = core.make_psi0(N)
    lab = int(np.flatnonzero(np.abs(psi0) > 0)[0])
    for j in range(nq):
        if (lab >> j) & 1:
            qc.x(j)
    k = 0
    for _ in range(L):
        for q in range(nq - 1):
            qc.append(XXPlusYYGate(theta[k]), [nq - 1 - q, nq - 2 - q])
            k += 1
        for q in range(nq):
            qc.rz(theta[k], nq - 1 - q)
            k += 1
    return qc


def seeded(N):
    import ffsim
    from qiskit import QuantumCircuit, transpile
    from qiskit.quantum_info import Statevector
    M = lat.neutral_filling(N)
    c = (M // 2, M // 2)
    model = ff.Model(N, X)
    U = ff.hartree_fock(model, "U", c, n_random=8, seed=SEED)
    G = ff.hartree_fock(model, "G", M, n_random=8, seed=SEED, seeds=[U["rho"]])
    # UHF: ffsim state and gate
    rots = tuple(U["orbitals"])
    vec = ffsim.slater_determinant(N, (range(c[0]), range(c[1])), orbital_rotation=rots)
    E_u = float(np.vdot(vec, lat.build_H_sector(N, X, c) @ vec).real)
    full_u = np.zeros(4 ** N, complex)
    full_u[lat.sector_labels(N, c)] = vec
    gate_u = ffsim.qiskit.PrepareSlaterDeterminantJW(N, (range(c[0]), range(c[1])), orbital_rotation=rots)
    # GHF: spinless over the 2N blocked modes
    UG = G["orbitals"][0]
    vec_g = ffsim.slater_determinant(2 * N, range(M), orbital_rotation=UG)
    full_g = np.zeros(4 ** N, complex)
    full_g[lat.strings(2 * N, M)] = vec_g
    E_g = float(np.vdot(full_g, lat.build_H(N, X) @ full_g).real)
    gate_g = ffsim.qiskit.PrepareSlaterDeterminantSpinlessJW(2 * N, range(M), orbital_rotation=UG)
    # VQE over the UHF orbital rotation (general unitary per flavor) from random starts
    rng = np.random.default_rng(SEED)

    def energy(k):
        rho = np.zeros((2 * N, 2 * N), complex)
        for f, n in enumerate(c):
            A = (k[f * N * N:(f + 1) * N * N]).reshape(N, N)
            kap = np.triu(A, 1) - np.triu(A, 1).T + 1j * (np.tril(A, -1) + np.tril(A, -1).T + np.diag(np.diag(A)))
            V = expm(kap)[:, :n]
            rho[f * N:(f + 1) * N, f * N:(f + 1) * N] = V @ V.conj().T
        return model.energy(rho)

    vqe = [float(minimize(energy, rng.uniform(-np.pi, np.pi, 2 * N * N), method="BFGS",
                          options=dict(gtol=1e-9)).fun) for _ in range(8)]
    # v1 circuit at the layer count that reaches GHF in (B) is compiled in main()
    return dict(N=N, M=M, sector=list(c), E_UHF=U["E"], E_ffsim_UHF=E_u, ffsim_minus_UHF=E_u - U["E"],
                rdm_ffsim_minus_UHF=float(np.abs(ff.rdm(full_u, N) - U["rho"]).max()),
                E_GHF=G["E"], E_ffsim_GHF=E_g, ffsim_minus_GHF=E_g - G["E"],
                compiled_UHF=_compile(gate_u, 2 * N, full_u, line=True),
                compiled_GHF=_compile(gate_g, 2 * N, full_g, line=True),
                params_UHF_real=sum(n * (N - n) for n in c), params_UHF_complex=2 * sum(n * (N - n) for n in c),
                params_GHF_real=M * (2 * N - M), params_GHF_complex=2 * M * (2 * N - M),
                orbital_vqe_energies=vqe, orbital_vqe_fraction_reaching=float(np.mean(np.array(vqe) - U["E"] <= 1e-8 * abs(U["E"]))))


def v1_compiled(N, L, theta):
    """CX count of the v1 circuit (Qiskit), checked against the legacy state vector."""
    from qiskit import transpile
    qc = v1_qiskit_circuit(N, L, theta)
    ref = core.gauge_invariant_ansatz(np.asarray(theta), core.make_psi0(N), 2 * N, L)
    out = {}
    from qiskit.transpiler import CouplingMap
    for name, cmap in (("all_to_all", None), ("line", CouplingMap.from_line(2 * N))):
        t = transpile(qc, basis_gates=["cx", "rz", "sx", "x"], coupling_map=cmap, optimization_level=3,
                      seed_transpiler=TRANSPILE_SEED)
        out[name] = dict(cx=int(t.count_ops().get("cx", 0)), depth=t.depth(),
                         overlap_with_reference=float(abs(np.vdot(ref, _virtual_statevector(t)))))
    return out


def exact_occupations(N):
    """Natural occupations of the exact ground state in v1's sector (K = 0, x = 16)."""
    best = None
    for a in range(N + 1):
        s = (a, N - a)
        if 0 <= N - a <= N:
            w, v = lat.lowest(lat.build_H_sector(N, X, s), 1)
            if best is None or w[0] < best[0]:
                best = (w[0], v[:, 0], s)
    full = np.zeros(4 ** N, complex)
    full[lat.sector_labels(N, best[2])] = best[1]
    return dict(N=N, E=float(best[0]), sector=list(best[2]), natural_occupations=[float(o) for o in ff.natural_occupations(ff.rdm(full, N))])


def run(job):
    kind, arg = job
    key = {"v1": lambda a: f"v1_{a['table']}_N{a['N']}_L{a['L']}_K{a['K']}", "scan": lambda a: f"scan_N{a}",
           "seeded": lambda a: f"seeded_N{a}", "occ": lambda a: f"occ_N{a}"}[kind](arg)
    fn = {"v1": v1_point, "scan": layer_scan, "seeded": seeded, "occ": exact_occupations}[kind]
    return cached("phase2_v1", __file__, key, lambda: fn(arg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    pts, th = v1_points()
    Ns = range(2, 7)
    jobs = [("scan", N) for N in Ns][::-1] + [("v1", p) for p in pts] + [("seeded", N) for N in Ns] + [("occ", N) for N in Ns]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as pool:
        res = dict(zip(range(len(jobs)), pool.map(run, jobs)))
    scans = [res[i] for i, j in enumerate(jobs) if j[0] == "scan"][::-1]
    v1rows = [res[i] for i, j in enumerate(jobs) if j[0] == "v1"]
    seeds = [res[i] for i, j in enumerate(jobs) if j[0] == "seeded"]
    occ = [res[i] for i, j in enumerate(jobs) if j[0] == "occ"]

    # the stored v1 parameter vector, as is
    stored = dict(N=3, L=2, K=0.0, E_v1_file=th["energy"], diagnostics=diagnostics(3, 2, 0.0, th["theta"]))
    stored["E_GHF"] = hf_at_total(3, 0.0, 3)[0]["E"]
    stored["E_file_minus_GHF"] = th["energy"] - stored["E_GHF"]

    # v1 circuits compiled at the layer count that reaches GHF, random parameters
    rng = np.random.default_rng(SEED)
    for s, sc in zip(seeds, scans):
        L = sc["L_reach_GHF"]
        s["v1_L_reach_GHF"] = L
        s["v1_params_at_L_reach"] = None if L is None else L * (4 * s["N"] - 1)
        s["v1_compiled_at_L_reach"] = None if L is None else v1_compiled(s["N"], L, rng.uniform(-np.pi, np.pi, L * (4 * s["N"] - 1)))
        s["v1_cx_formula_at_L_reach"] = None if L is None else 2 * L * (2 * s["N"] - 1)

    save_v2("phase2_v1_slater", __file__,
            dict(x=X, L_scan=list(L_SCAN), n_converged_restarts=N_CONVERGED, slater_tol=SLATER_TOL, reach_tol=REACH_TOL,
                 table_IV=TABLE_IV, table_V=TABLE_V),
            dict(v1_optima=v1rows, stored_v1_parameters=stored, layer_scan=scans, exact_natural_occupations=occ),
            seeds=dict(numpy=SEED, v1_protocol="per point, see `seeds` in each row"),
            uncertainty="none statistical: deterministic optimizations; best of the stated restarts")
    save_v2("phase2_seeded", __file__, dict(x=X, K=0.0, transpile_seed=TRANSPILE_SEED,
                                             basis_gates=["cx", "rz", "sx", "x"], optimization_level=3),
            seeds, seeds=dict(numpy=SEED, transpiler=TRANSPILE_SEED), uncertainty="none: exact constructions")

    params = []
    for N in range(2, 13):
        M = lat.neutral_filling(N)
        c = (M // 2, M // 2)
        sc = next((s for s in scans if s["N"] == N), None)
        params.append(dict(N=N, M=M, neutral_dim=lat.neutral_dim(N), central_dim=lat.sector_dim(N, c),
                           v1_sector_dim=comb(2 * N, N), v1_params_per_layer=4 * N - 1,
                           v1_L_min_formula=ceil(comb(2 * N, N) / (4 * N - 1)),
                           v1_params_at_L_min=ceil(comb(2 * N, N) / (4 * N - 1)) * (4 * N - 1),
                           slater_params_per_flavor=[n * (N - n) for n in c],
                           UHF_params_real=sum(n * (N - n) for n in c), GHF_params_real=M * (2 * N - M),
                           v1_L_reach_GHF=None if sc is None else sc["L_reach_GHF"]))
    save_v2("phase2_params", __file__, dict(note="real parameter counts; complex orbitals double them"), params,
            seeds=None, uncertainty="none: counting")

    print(f"done in {time.time() - t0:.0f}s")
    print("\n(A) v1 optima: table N L K | E_v1(file) E_rerun E_conv E_GHF E_UHF E_exact | occ dev  Wick-circ  <N0> <N1> Var(N0)")
    for r in v1rows:
        d = r["diagnostics"]
        f = "%.4f" % r["E_v1_file"] if r["E_v1_file"] is not None else "-"
        print(f"{r['table']:>2} {r['N']} {r['L']} {r['K']:.1f} | {f:>10} {r['E_rerun']:.4f} {r['E_converged']:.6f} {r['E_GHF']:.6f} "
              f"{r['E_UHF']:.6f} {r['E_exact']:.6f} | {d['max_occ_deviation']:.1e} {r['wick_minus_circuit']:.1e} "
              f"{d['N0']:.4f} {d['N1']:.4f} {d['var_N0']:.4f} |S| {d['flavor_spin']['S_abs']:.6f} S2 {d['flavor_spin']['S2']:.6f}")
    d = stored["diagnostics"]
    print(f"stored v1 theta N=3 L=2: E_file {stored['E_v1_file']:.6f}  E_circ {d['E_circuit']:.6f}  E_GHF {stored['E_GHF']:.6f} "
          f"occ dev {d['max_occ_deviation']:.1e}  N0 {d['N0']:.4f} Var {d['var_N0']:.4f}")
    print("\n(B) layers to reach GHF:", [(s["N"], s["L_reach_GHF"], [(r["L"], "%.2e" % r["minus_GHF"]) for r in s["rows"]]) for s in scans])
    print("\n(C) seeded:")
    for s in seeds:
        print(s["N"], "dE(ffsim-UHF) %.1e dE(ffsim-GHF) %.1e" % (s["ffsim_minus_UHF"], s["ffsim_minus_GHF"]),
              "UHF", s["compiled_UHF"], "GHF", s["compiled_GHF"], "v1", s["v1_compiled_at_L_reach"],
              "orbital VQE reach", s["orbital_vqe_fraction_reaching"])


if __name__ == "__main__":
    main()
