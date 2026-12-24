"""Phase 4 tests: ansatz zoo (schwinger/ansatze.py) and DLA dimensions (schwinger/dla.py)."""
import numpy as np
import pytest

import schwinger.ansatze as az
import schwinger.dla as dla
import schwinger.freefermion as ff
import schwinger.lattice as lat
import schwinger.lucj as lucj

ffsim = pytest.importorskip("ffsim")


def fd_grad(f, th, h=1e-6):
    g = np.zeros_like(th)
    for k in range(len(th)):
        e = np.zeros_like(th); e[k] = h
        g[k] = (f(th + e) - f(th - e)) / (2 * h)
    return g


def uhf(N, x, s):
    return ff.hartree_fock(ff.Model(N, x), "U", s, n_random=4, seed=20261218, tol=1e-10)


def test_hw_state_matches_qiskit():
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector
    N, L = 2, 2
    A = az.HWEfficient(N, L)
    th = np.random.default_rng(1).uniform(-np.pi, np.pi, A.n_params)
    qc = QuantumCircuit(2 * N)
    for q in range(2 * N):
        if (A.init >> q) & 1:
            qc.x(q)
    for kind, q, k in A.gates:
        if kind == "cx":
            qc.cx(*q)
        else:
            getattr(qc, kind)(th[k], q)
    assert np.allclose(Statevector(qc).data, A.state(th), atol=1e-12)
    assert A.n_cx == (2 * N - 1) * L == qc.count_ops()["cx"]


@pytest.mark.parametrize("lam", [0.0, 0.7])
def test_hw_gradient_matches_finite_differences(lam):
    A = az.HWEfficient(2, 2, x=16.0, K=1.3, lam=lam)
    th = np.random.default_rng(2).uniform(-np.pi, np.pi, A.n_params)
    E, g = A.energy_grad(th)
    assert abs(E - A.energy(th)) < 1e-10
    assert np.allclose(g, fd_grad(A.energy, th), atol=1e-5)


def test_hw_starts_neutral():
    """The reference is neutral (the CX ladder itself is not number conserving, so only L = 0
    is the identity at zero angles)."""
    A = az.HWEfficient(3, 0, x=1.0)
    psi = A.state(np.zeros(A.n_params))
    assert az.observables(psi, 3)["leak"] < 1e-14
    assert az.HWEfficient(3, 1).n_params == 4 * 3 * 2


def test_v1_wick_energy_equals_state_energy_and_gradient():
    N, L, x, K = 3, 2, 16.0, 0.8
    A = az.V1Ansatz(N, L, x, K)
    th = np.random.default_rng(3).uniform(-np.pi, np.pi, A.n_params)
    psi = A.state(th)
    H = lat.build_H(N, x, K)
    assert abs(np.vdot(psi, H @ psi).real - A.energy(th)) < 1e-9
    o = az.observables(psi, N)
    assert o["leak"] < 1e-12 and abs(o["norm"] - 1) < 1e-12
    assert np.allclose(A.energy_grad(th)[1], fd_grad(A.energy, th), atol=1e-5)


def test_heavyhex_pairs():
    aa, ab, bb = az.interaction_pairs(9, "heavyhex")
    assert ab == [(0, 0), (4, 4), (8, 8)] and aa == bb == [(i, i + 1) for i in range(8)]


def test_lucjpairs_local_equals_lucj():
    N, x, s = 4, 1.0, (2, 2)
    U = uhf(N, x, s)
    A, B = lucj.LUCJ(N, x, s, 2, "local", U["orbitals"]), az.LUCJPairs(N, x, s, 2, "local", U["orbitals"])
    th = np.random.default_rng(4).normal(0, 0.5, A.n_params)
    assert abs(A.energy(th) - B.energy(th)) < 1e-12


def test_lucjpairs_heavyhex_matches_ffsim_and_gradient():
    N, x, s = 5, 16.0, (2, 2)
    U = uhf(N, x, s)
    A = az.LUCJPairs(N, x, s, 2, "heavyhex", U["orbitals"], K=0.4)
    th = np.random.default_rng(5).normal(0, 0.4, A.n_params)
    ref = ffsim.apply_unitary(A.ref, A.ffsim_operator(th), norb=N, nelec=s)
    assert abs(abs(np.vdot(ref, A.state(th))) - 1) < 1e-10
    assert np.allclose(A.energy_grad(th)[1], fd_grad(A.energy, th), atol=2e-5)


def test_penalty_threshold_is_exact():
    N, x, K = 2, 16.0, -14.0
    g = az.penalty_threshold(N, x, K)
    H = lat.build_H(N, x, K).toarray()
    q2 = np.diag(lat.q_tot_diag(N) ** 2).astype(float)
    assert g["lam_c"] > 0
    for lam, neutral in ((g["lam_c"] * 1.01, True), (g["lam_c"] * 0.99, False)):
        w, v = np.linalg.eigh(H + lam * q2)
        assert (az.observables(v[:, 0], N)["leak"] < 1e-9) == neutral


def test_neutral_ground_space_fidelity():
    E0, G = az.neutral_ground_space(3, 16.0, 0.0)
    assert az.observables(G[:, 0], 3, G)["fidelity"] == pytest.approx(1.0)
    best = min(lat.lowest(lat.build_H_sector(3, 16.0, s), 1)[0][0] for s in lat.neutral_sectors(3))
    assert abs(E0 - best) < 1e-10


def test_dla_su2_and_pauli_vs_matrix_closure():
    X, Z = np.array([[0, 1], [1, 0]]), np.diag([1, -1])
    assert dla.matrix_closure([X, Z]) == 3
    assert dla.pauli_closure([(1, 0), (0, 1)]) == 3
    gens = dla.hw_generators(2)
    from qiskit.quantum_info import Pauli

    def mat(p):
        x, z = p
        lab = "".join("Y" if (x >> q) & (z >> q) & 1 else "X" if (x >> q) & 1 else "Z" if (z >> q) & 1 else "I"
                      for q in reversed(range(4)))
        return Pauli(lab).to_matrix()
    assert dla.pauli_closure(gens) == dla.matrix_closure([mat(p) for p in gens])


def test_dla_bounds():
    N = 2
    d1 = dla.matrix_closure(dla.v1_generators(N))
    assert d1 <= (2 * N) ** 2 - 1
    gl = dla.lucj_generators(N, (1, 1), "local")
    assert dla.matrix_closure(gl) <= 4 ** 2 - 1
