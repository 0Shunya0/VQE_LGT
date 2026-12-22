"""Phase 3 tests: LUCJ on the UHF seed (schwinger/lucj.py) and its circuits."""
import numpy as np
import pytest

import schwinger.freefermion as ff
import schwinger.lattice as lat
import schwinger.lucj as lucj

ffsim = pytest.importorskip("ffsim")
HF_SEED = 20261218


def sectors(N):
    M = lat.neutral_filling(N)
    return (M // 2, M // 2), (M // 2 + 1, M // 2 - 1)


def uhf(N, x, s):
    return ff.hartree_fock(ff.Model(N, x), "U", s, n_random=4, seed=HF_SEED, tol=1e-10)


CASES = [(N, x, s, p) for N in (2, 3, 4, 5, 6) for x in (1.0, 16.0) for s in sectors(N) for p in lucj.PATTERNS]


@pytest.mark.parametrize("N,x,s,p", CASES)
def test_zero_parameters_reproduce_uhf(N, x, s, p):
    U = uhf(N, x, s)
    for L in (1, 2, 3):
        A = lucj.LUCJ(N, x, s, L, p, U["orbitals"])
        assert abs(A.energy(np.zeros(A.n_params)) - U["E"]) < 1e-10


@pytest.mark.parametrize("N,x,s,p", [c for c in CASES if c[0] in (3, 4, 5)])
def test_ffsim_energy_matches_build_H_sector(N, x, s, p):
    """ffsim's own UCJ operator on the UHF state, energy from lattice.build_H_sector and
    from the full-space lattice.build_H, against LUCJ.energy at random parameters."""
    U = uhf(N, x, s)
    A = lucj.LUCJ(N, x, s, 2, p, U["orbitals"])
    rng = np.random.default_rng(7)
    H = lat.build_H_sector(N, x, s)
    Hf = lat.build_H(N, x)
    for _ in range(3):
        th = rng.normal(0, 0.7, A.n_params)
        v = ffsim.apply_unitary(A.ref, A.ffsim_operator(th), norb=N, nelec=s)
        E_sec = float(np.vdot(v, H @ v).real)
        full = np.zeros(4 ** N, complex)
        full[lat.sector_labels(N, s)] = v
        E_full = float(np.vdot(full, Hf @ full).real)
        assert abs(E_sec - E_full) < 1e-10 * max(1, abs(E_sec))
        assert abs(A.energy(th) - E_sec) < 1e-10 * max(1, abs(E_sec))
        assert np.abs(A.state(th) - v).max() < 1e-12


@pytest.mark.parametrize("N,s,p", [(3, (1, 1), "full"), (4, (3, 1), "local"), (5, (3, 1), "full"), (4, (2, 2), "local")])
def test_adjoint_gradient_matches_finite_differences(N, s, p):
    U = uhf(N, 2.0, s)
    A = lucj.LUCJ(N, 2.0, s, 2, p, U["orbitals"])
    rng = np.random.default_rng(3)
    th = rng.normal(0, 0.5, A.n_params)
    E, g = A.energy_grad(th)
    assert abs(E - A.energy(th)) < 1e-12
    eps = 1e-5
    for i in rng.choice(A.n_params, 30, replace=False):
        e = np.zeros(A.n_params)
        e[i] = eps
        fd = (A.energy(th + e) - A.energy(th - e)) / (2 * eps)
        assert abs(fd - g[i]) < 1e-7


def test_warm_start_embedding_keeps_the_state():
    N, s = 4, (2, 2)
    U = uhf(N, 1.0, s)
    A2 = lucj.LUCJ(N, 1.0, s, 2, "full", U["orbitals"])
    A3 = lucj.LUCJ(N, 1.0, s, 3, "full", U["orbitals"])
    th = np.random.default_rng(1).normal(0, 0.5, A2.n_params)
    assert np.abs(A3.state(A3.embed(th)) - A2.state(th)).max() < 1e-12


def test_parameter_counts():
    for N in range(2, 13):
        for p in lucj.PATTERNS:
            for L in (1, 4):
                assert lucj.n_params(N, L, p) == ffsim.UCJOpSpinUnbalanced.n_params(
                    N, L, interaction_pairs=lucj.interaction_pairs(N, p), with_final_orbital_rotation=True)
    assert lucj.n_params(4, 1, "local", final=False) == 2 * 16 + 3 + 4 + 3


# --- circuits ---------------------------------------------------------------------------

def _circuit(N, s, L, p, seed=0):
    from qiskit import QuantumCircuit
    U = uhf(N, 1.0, s)
    A = lucj.LUCJ(N, 1.0, s, L, p, U["orbitals"])
    th = np.random.default_rng(seed).normal(0, 0.5, A.n_params)
    qc = QuantumCircuit(2 * N)
    qc.append(ffsim.qiskit.PrepareSlaterDeterminantJW(N, (range(s[0]), range(s[1])), orbital_rotation=tuple(U["orbitals"])),
              range(2 * N))
    qc.append(ffsim.qiskit.UCJOpSpinUnbalancedJW(A.ffsim_operator(th)), range(2 * N))
    return qc, A, th


def _two_qubit(qc):
    from qiskit import transpile
    return transpile(qc, basis_gates=["cx", "rz", "sx", "x"], optimization_level=0)


def _swap_free(qc, cmap):
    """VF2Layout: does a layout exist with every two-qubit gate on a coupled pair?"""
    from qiskit.transpiler import PassManager
    from qiskit.transpiler.passes import VF2Layout
    from qiskit.transpiler.passes.layout.vf2_layout import VF2LayoutStopReason
    pm = PassManager([VF2Layout(cmap, seed=7, call_limit=10 ** 7)])
    pm.run(_two_qubit(qc))
    return pm.property_set["VF2Layout_stop_reason"] == VF2LayoutStopReason.SOLUTION_FOUND


def ladder(N):
    from qiskit.transpiler import CouplingMap
    e = [(i, i + 1) for i in range(N - 1)] + [(N + i, N + i + 1) for i in range(N - 1)] + [(i, N + i) for i in range(N)]
    return CouplingMap(e + [(b, a) for a, b in e])


def test_compiled_circuit_prepares_the_lucj_state():
    from qiskit import transpile
    from qiskit.quantum_info import Statevector
    from qiskit.transpiler import generate_preset_pass_manager, CouplingMap
    for N, s, p in ((3, (2, 0), "full"), (4, (2, 2), "local"), (4, (3, 1), "full")):
        qc, A, th = _circuit(N, s, 2, p)
        ref = np.zeros(4 ** N, complex)
        ref[lat.sector_labels(N, s)] = A.state(th)
        assert abs(abs(np.vdot(ref, Statevector(qc).data)) - 1) < 1e-10
        pm = generate_preset_pass_manager(3, basis_gates=["cx", "rz", "sx", "x"], coupling_map=CouplingMap.from_line(2 * N),
                                          seed_transpiler=7)
        pm.pre_init = ffsim.qiskit.PRE_INIT
        t = pm.run(qc)
        sv = Statevector(t).data
        n = 2 * N
        final = t.layout.final_index_layout(filter_ancillas=True)
        sv = sv.reshape([2] * n).transpose([n - 1 - final[n - 1 - k] for k in range(n)]).reshape(-1)
        assert abs(abs(np.vdot(ref, sv)) - 1) < 1e-8


@pytest.mark.parametrize("N", [3, 4, 6])
def test_local_pattern_compiles_without_swaps_on_a_ladder(N):
    """Same-flavor lines + same-site rungs (ffsim's qubit order): no SWAPs needed."""
    qc, _, _ = _circuit(N, sectors(N)[0], 2, "local")
    assert _swap_free(qc, ladder(N))
    qc, _, _ = _circuit(N, sectors(N)[0], 2, "full")
    assert not _swap_free(qc, ladder(N))


def test_local_interaction_graph_is_a_ladder():
    """The local pattern's pair graph contains the 4-cycle a_p - a_p+1 - b_p+1 - b_p, so it is
    not a subgraph of a path: no qubit order on a line makes every gate nearest-neighbour."""
    aa, ab, bb = lucj.interaction_pairs(3, "local")
    edges = {frozenset((("a", i), ("a", j))) for i, j in aa} | {frozenset((("b", i), ("b", j))) for i, j in bb} \
        | {frozenset((("a", i), ("b", j))) for i, j in ab}
    cycle = [("a", 0), ("a", 1), ("b", 1), ("b", 0)]
    assert all(frozenset((cycle[k], cycle[(k + 1) % 4])) in edges for k in range(4))


@pytest.mark.xfail(strict=True, reason="impossible as specified: the local pattern's interaction graph is a "
                                       "ladder (test_local_interaction_graph_is_a_ladder); see docs/revision_notes.md")
@pytest.mark.parametrize("N", [3, 4])
def test_local_pattern_compiles_without_swaps_on_a_line(N):
    from qiskit.transpiler import CouplingMap
    qc, _, _ = _circuit(N, sectors(N)[0], 1, "local")
    assert _swap_free(qc, CouplingMap.from_line(2 * N))
