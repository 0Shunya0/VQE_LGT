"""Phase 1: matrix-free ED, entropy, ffsim layout and the DMRG MPO."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import schwinger.lattice as lat
from test_foundations import H_from_operators, interleaved

X = 16.0


def test_mass_shift():
    assert lat.m_over_g(1) == 0.25 and lat.m_over_g(16) == 0.0625


@pytest.mark.parametrize("N", [2, 3, 4, 5])
def test_matrix_free_equals_sparse(N):
    rng = np.random.default_rng(0)
    for s in lat.all_sectors(N):
        H = lat.build_H_sector(N, X, s, 4.5)
        v = rng.standard_normal(H.shape[0])
        np.testing.assert_allclose(lat.sector_operator(N, X, s, 4.5) @ v, H @ v, atol=1e-10)


@pytest.mark.parametrize("N", [3, 4, 5, 6])
def test_block_entropy_equals_full_space_schmidt(N):
    """Against an SVD of the full state written site by site (interleaved order)."""
    rng = np.random.default_rng(1)
    for s in lat.neutral_sectors(N):
        v = rng.standard_normal(lat.sector_dim(N, s))
        v /= np.linalg.norm(v)
        psi = np.zeros(4 ** N)
        psi[lat.sector_labels(N, s)] = v
        for cut in range(1, N):
            m = lat.state_to_interleaved(psi, N).reshape(4 ** cut, -1)
            p = np.linalg.svd(m, compute_uv=False) ** 2
            p = p[p > 1e-30]
            assert abs(lat.spatial_entropy(v, N, s, cut) + (p * np.log(p)).sum()) < 1e-10


def test_flavor_symmetry_gives_gap_from_central_sector():
    """At K=0 every neutral level of N_0 != N_1 also occurs at N_0 = N_1."""
    for N in (4, 5):
        M = lat.neutral_filling(N) // 2
        central = np.linalg.eigvalsh(lat.build_H_sector(N, X, (M, M)).toarray())
        for s in lat.neutral_sectors(N):
            for e in np.linalg.eigvalsh(lat.build_H_sector(N, X, s).toarray()):
                assert np.min(np.abs(central - e)) < 1e-8


@pytest.mark.parametrize("N", [3, 4, 5])
def test_ffsim_layout_and_hamiltonian(N):
    """Build W from fermion operators inside ffsim and compare matrix elements."""
    ffsim = pytest.importorskip("ffsim")
    from ffsim import FermionOperator, cre_a, cre_b, des_a, des_b
    K = 4.5
    ops = {}

    def add(term, c):
        ops[term] = ops.get(term, 0.0) + c

    num = lambda n, f: ((cre_a(n), des_a(n)) if f == 0 else (cre_b(n), des_b(n)))
    for n in range(N - 1):
        for c, d in ((cre_a, des_a), (cre_b, des_b)):
            add((c(n), d(n + 1)), -X)
            add((c(n + 1), d(n)), -X)
    for n in range(N):
        add(num(n, 0), 2 * np.sqrt(X) * K)
    b = lat.background(N)
    for link in range(N - 1):
        modes = [(n, f) for n in range(link + 1) for f in (0, 1)]
        B = float(sum(b[: link + 1]))
        for p in modes:
            add(num(*p), -2 * B)
            for q in modes:
                add(num(*p) + num(*q), 1.0)
        add((), B ** 2)
    for s in lat.neutral_sectors(N):
        H = ffsim.linear_operator(FermionOperator(ops), norb=N, nelec=s)
        mine = lat.build_H_sector(N, X, s, K).toarray()
        np.testing.assert_allclose(H @ np.eye(H.shape[0]), mine, atol=1e-9)


@pytest.mark.parametrize("N", [2, 3, 4])
def test_mpo_is_the_hamiltonian(N):
    """The MPO as a dense matrix equals W from explicit fermion operators."""
    pytest.importorskip("tenpy")
    from schwinger.dmrg import build_mpo
    K = 4.5
    sites, H = build_mpo(N, X, K)
    assert max(H.chi) <= 7
    M = 2 * N
    import tenpy.linalg.np_conserved as npc
    W = None
    for j in range(M):
        w = H.get_W(j).replace_labels(["p", "p*"], [f"p{j}", f"p{j}*"])
        W = w if W is None else npc.tensordot(W, w, axes=["wR", "wL"])
    W = W.take_slice([0, 0], ["wL", "wR"])
    A = W.transpose([f"p{j}" for j in range(M)] + [f"p{j}*" for j in range(M)]).to_ndarray()
    # mode j is the slowest index in A but bit j (least significant first) in the label
    idx = np.zeros(1, dtype=int)
    for j in range(M):
        idx = (idx[:, None] + (np.arange(2) << j)[None, :]).ravel()
    ref = H_from_operators(N, X, K, interleaved(N)).toarray().real
    np.testing.assert_allclose(A.reshape(4 ** N, 4 ** N), ref[np.ix_(idx, idx)], atol=1e-10)


def test_dmrg_matches_ed_small():
    pytest.importorskip("tenpy")
    from schwinger.dmrg import ground_state
    for N, s in ((6, (3, 3)), (7, (3, 3)), (6, (4, 2))):
        E = lat.lowest(lat.build_H_sector(N, X, s), 1)[0][0]
        rec = ground_state(N, X, s)
        assert abs(rec[-1]["E"] - E) < 1e-9
        assert abs(rec[-1]["variance"]) < 1e-7
        if s[0] == s[1]:
            _, v = lat.lowest(lat.build_H_sector(N, X, s), 1)
            assert abs(rec[-1]["entropy_nats"] - lat.spatial_entropy(v[:, 0], N, s)) < 1e-6
