"""
Phase 0: conventions and the single Hamiltonian builder (schwinger/lattice.py).

Run: python -m pytest tests/test_foundations.py
"""
import os
import sys
from math import comb

import numpy as np
import pytest
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import schwinger.core as core
import schwinger.lattice as lat

X = 16.0
KS = (-14.0, -3.0, 0.0, 4.5, 10.0)


# --- independent constructions used as cross-checks -------------------------------

def jw_annihilators(order):
    """c_{n,f} from explicit Pauli strings, for any ordering of the (n, f) modes.

    order[q] = (n, f) is the mode on qubit q; qubit q is bit q of the label and
    bit 1 = occupied.  Shares no code with schwinger/lattice.py.
    """
    Z, A, I = sp.diags([1.0, -1.0]), sp.csr_matrix([[0.0, 1.0], [0.0, 0.0]]), sp.identity(2)
    out = {}
    for q, m in enumerate(order):
        op = sp.identity(1)
        for r in range(len(order)):                   # later qubits are more significant
            op = sp.kron(Z if r < q else A if r == q else I, op)
        out[m] = op.tocsr()
    return out


def H_from_operators(N, x, K, order, hop=-1.0):
    """W term by term from fermion operators; `hop` is the hopping phase."""
    c = jw_annihilators(order)
    num = {m: c[m].T @ c[m] for m in c}
    Id = sp.identity(4 ** N)
    H = sp.csr_matrix((4 ** N, 4 ** N), dtype=complex)
    for f in (0, 1):
        for n in range(N - 1):
            T = hop * x * c[n, f].T @ c[n + 1, f]
            H = H + T + T.conj().T
    for n in range(N):
        H = H + 2 * np.sqrt(x) * K * num[n, 0]
    L = sp.csr_matrix((4 ** N, 4 ** N))
    for n in range(N - 1):
        L = L + num[n, 0] + num[n, 1] - (1 - (-1) ** n) * Id
        H = H + L @ L
    return H.tocsr()


def blocked(N):
    return [(n, f) for f in (0, 1) for n in range(N)]


def interleaved(N):
    return [(n, f) for n in range(N) for f in (0, 1)]


def frozen_v1_H_full(x, K, N, electric_sign=+1):
    """Frozen copy of v1 core.build_H_full (commit 1e38d65).

    electric_sign=-1 is the version before that commit, whose electric term counted
    vacancies ((I - Z)/2) while the chemical term counted particles ((I + Z)/2).
    """
    X2, Y2 = np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]])
    I2, Z2 = np.eye(2), np.diag([1.0, -1.0])
    nq = 2 * N

    def pauli(ops):
        r = np.eye(1)
        for q in range(nq):
            r = np.kron(r, ops.get(q, I2))
        return r

    Id = np.eye(2 ** nq)
    H = np.zeros((2 ** nq,) * 2, complex)
    for p in range(2 * (N - 1)):
        for G in (X2, Y2):
            H += -x / 2 * pauli({p: G, p + 1: Z2, p + 2: G})
    for n in range(N):
        H += np.sqrt(x) * K * (pauli({2 * n: Z2}) + Id)
    cum = np.zeros_like(Id)
    for k in range(N - 1):
        for f in (0, 1):
            cum = cum + (Id + electric_sign * pauli({2 * k + f: Z2})) / 2
        cum = cum - (1 - (-1) ** k) * Id
        H += cum @ cum
    return H


def spectrum(H):
    return np.linalg.eigvalsh(H.toarray() if sp.issparse(H) else H)


# --- electric term ------------------------------------------------------------------

def test_electric_term_N2_analytic():
    """W_elec(N=2) = Q_0^2 = 3/2 - Z_{0,0} - Z_{0,1} + Z_{0,0} Z_{0,1} / 2, with
    n = (1-Z)/2 (Eq. (4) of v1 with Z -> -Z, since v1 used bit 0 = occupied)."""
    d = lat.build_H(2, 0.0, nu=(0.0, 0.0)).diagonal()
    for s in range(16):
        z00 = 1 - 2 * ((s >> lat.mode(0, 0, 2)) & 1)
        z01 = 1 - 2 * ((s >> lat.mode(0, 1, 2)) & 1)
        assert d[s] == 1.5 - z00 - z01 + 0.5 * z00 * z01


@pytest.mark.parametrize("N", [2, 3, 4, 5, 6])
def test_electric_term_matches_itou_matsumoto_tanizaki(N):
    """arXiv:2407.11391 Eq. (3.2) at theta = 0, N_f = 2:

        H_J = J sum_{n=0}^{N-2} [ sum_f sum_{k<=n} n_{f,k}
                                  + (N_f/2) ( ((-1)^n - 1)/2 - n ) ]^2.

    Mapping: J = g^2 a / 2, w = 1/(2a), and W = H/J, so J -> 1 and
    w -> w/J = 1/(a g)^2 = x.
    """
    Nf = 2
    s = np.arange(4 ** N)
    total = np.zeros(4 ** N)
    for n in range(N - 1):
        filled = sum(((s >> (f * N + k)) & 1) for f in range(Nf) for k in range(n + 1))
        total += (filled + Nf / 2 * (((-1) ** n - 1) / 2 - n)) ** 2
    assert np.array_equal(total, lat.build_H(N, 0.0, nu=(0.0, 0.0)).diagonal())


@pytest.mark.parametrize("N", [2, 3, 4])
def test_spectrum_matches_itou_hopping(N):
    """Full H_J + H_w of arXiv:2407.11391 (hopping -i w (chi^dag_n chi_{n+1} - h.c.)),
    with their LATTICE mass m_lat = 0.  Their continuum m = 0 instead means
    m_lat = -N_f g^2 a / 8, an extra mass term that this model does not contain."""
    itou = H_from_operators(N, X, 0.0, blocked(N), hop=-1j)
    np.testing.assert_allclose(spectrum(itou), spectrum(lat.build_H(N, X)), atol=1e-10)


# --- benchmarks ---------------------------------------------------------------------

@pytest.mark.parametrize("K, E, tol, sector", [
    (-14.0, -223.0, 1e-10, (2, 0)),
    (0.0, -30.5644, 5e-5, (1, 1)),
    (10.0, 1.0, 1e-10, (0, 2)),
])
def test_melzer_benchmark(K, E, tol, sector):
    """Neutral ground state at N=2, x=16.  Melzer et al. tabulate -223.0, -30.7, 1.0;
    the K=0 reference here is v1's -30.5644 (0.136 from the published value)."""
    e = {s: lat.lowest(lat.build_H_sector(2, X, s, K), 1)[0][0] for s in lat.neutral_sectors(2)}
    best = min(e, key=e.get)
    assert best == sector and abs(e[best] - E) < tol


def min_energy(N, K, bg, neutral):
    """Ground energy with an arbitrary background bg[n], in its neutral sector or
    over the whole Fock space."""
    s = np.arange(4 ** N)
    L = np.zeros(4 ** N)
    elec = np.zeros(4 ** N)
    for n in range(N - 1):
        L = L + ((s >> n) & 1) + ((s >> (N + n)) & 1) - bg[n]
        elec += L ** 2
    H = (lat.build_H(N, X, K) - sp.diags(lat.build_H(N, 0.0, nu=(0.0, 0.0)).diagonal())
         + sp.diags(elec)).tocsr()
    if neutral:
        i = np.flatnonzero(lat.number_diag(N, 0) + lat.number_diag(N, 1) == sum(bg))
        H = H[i][:, i]
    return spectrum(H)[0]


def test_site_origin_and_background():
    """What the benchmark does and does not fix (see the lattice.py docstring)."""
    def origin(N, o):
        return [2 * ((n + o) % 2) for n in range(N)]

    assert list(lat.background(5)) == origin(5, 0)
    # background 1 per odd site fails the benchmark
    assert abs(min_energy(2, -14.0, [0, 1], True) + 127.5078) < 1e-4
    # even N: the neutral ground energy does not depend on the origin
    for N in (2, 4):
        for K in KS:
            assert abs(min_energy(N, K, origin(N, 0), True)
                       - min_energy(N, K, origin(N, 1), True)) < 1e-9
    # charged sectors do: the shifted origin reproduces v1's published -239.508
    assert abs(min_energy(2, -14.0, origin(2, 0), False) + 237.5702) < 1e-4
    assert abs(min_energy(2, -14.0, origin(2, 1), False) + 239.5078) < 1e-4
    # odd N: the neutral energy depends on the origin, except at K = 0
    assert abs(min_energy(3, 0.0, origin(3, 0), True)
               - min_energy(3, 0.0, origin(3, 1), True)) < 1e-9
    assert abs(min_energy(3, 4.5, origin(3, 0), True)
               - min_energy(3, 4.5, origin(3, 1), True)) > 1


# --- the -239.5 class of bug ------------------------------------------------------------

@pytest.mark.parametrize("N", [2, 3, 4, 5])
@pytest.mark.parametrize("K", KS)
def test_global_minimum_full_space_equals_best_sector(N, K):
    """Full-space H and the union of all sector H have the same minimum, and the
    same whole spectrum.  Also holds for the v1-basis wrapper in core.py."""
    union = np.sort(np.concatenate(
        [spectrum(lat.build_H_sector(N, X, s, K)) for s in lat.all_sectors(N)]))
    full = spectrum(lat.build_H(N, X, K))
    assert len(union) == 4 ** N
    assert abs(full[0] - union[0]) < 1e-9
    np.testing.assert_allclose(full, union, atol=1e-9)
    if N <= 4:
        assert abs(spectrum(core.build_H_full(X, K, N))[0] - union[0]) < 1e-9


def test_global_minimum_check_detects_the_v1_bug():
    """The pre-1e38d65 electric term gives the published -239.508; the test above
    would have rejected it.  Correct value: 2 nu_0 + 5/2 - sqrt(9/4 + x^2)."""
    exact = min(spectrum(lat.build_H_sector(2, X, s, -14.0))[0] for s in lat.all_sectors(2))
    assert abs(exact - (-224 + 2.5 - np.sqrt(2.25 + X ** 2))) < 1e-10
    buggy = spectrum(frozen_v1_H_full(X, -14.0, 2, electric_sign=-1))[0]
    assert abs(buggy - (-239.5078)) < 1e-4
    assert abs(buggy - exact) > 1.9


# --- symmetries ---------------------------------------------------------------------------

@pytest.mark.parametrize("N", [2, 3, 4, 5])
def test_conserved_charges(N):
    H = lat.build_H(N, X, 4.5)
    for d in (lat.q_tot_diag(N), lat.number_diag(N, 0), lat.number_diag(N, 1)):
        D = sp.diags(d.astype(float))
        assert abs(H @ D - D @ H).max() == 0
    assert np.array_equal(sum(lat.charge_diag(N, n) for n in range(N)), lat.q_tot_diag(N))


@pytest.mark.parametrize("N", [2, 3, 4, 5])
def test_hermitian_with_real_spectrum(N):
    H = lat.build_H(N, X, 4.5)
    assert abs(H - H.conj().T).max() == 0
    if N <= 4:
        assert np.max(np.abs(np.linalg.eigvals(H.toarray()).imag)) < 1e-8
    for s in lat.all_sectors(N):
        Hs = lat.build_H_sector(N, X, s, 4.5)
        assert abs(Hs - Hs.conj().T).max() == 0


@pytest.mark.parametrize("N", range(2, 13))
def test_neutral_dimension(N):
    """Direct count of Q_tot = 0 states over all 4^N labels vs the counting formula."""
    count = int(np.count_nonzero(lat.q_tot_diag(N) == 0))
    assert count == lat.neutral_dim(N)
    assert count == comb(2 * N, N if N % 2 == 0 else N - 1)
    assert count == sum(lat.sector_dim(N, s) for s in lat.neutral_sectors(N))


# --- builders and orderings agree ------------------------------------------------------------

@pytest.mark.parametrize("N", [2, 3, 4])
def test_builder_matches_explicit_fermion_operators(N):
    for K in (0.0, 4.5):
        assert abs(lat.build_H(N, X, K) - H_from_operators(N, X, K, blocked(N))).max() < 1e-10


@pytest.mark.parametrize("N", [2, 3, 4, 5])
def test_sector_block_equals_full_space_block(N):
    H = lat.build_H(N, X, 4.5)
    for s in lat.all_sectors(N):
        i = lat.sector_labels(N, s)
        assert abs(H[i][:, i] - lat.build_H_sector(N, X, s, 4.5)).max() < 1e-12


@pytest.mark.parametrize("N", [2, 3, 4])
def test_orderings_have_the_same_spectrum(N):
    a = spectrum(H_from_operators(N, X, 4.5, blocked(N)))
    b = spectrum(H_from_operators(N, X, 4.5, interleaved(N)))
    np.testing.assert_allclose(a, b, atol=1e-9)


@pytest.mark.parametrize("N", [2, 3, 4])
def test_v1_hamiltonian_is_the_same_operator(N):
    """Frozen v1 H == build_H after the signed basis map, and the core.py wrappers
    still return exactly what v1 returned."""
    for K in (-14.0, 0.0, 4.5):
        v1 = frozen_v1_H_full(X, K, N)
        np.testing.assert_allclose(
            lat.operator_to_interleaved(lat.build_H(N, X, K), N).toarray(), v1, atol=1e-10)
        np.testing.assert_allclose(core.build_H_full(X, K, N), v1, atol=1e-10)
        Hs, basis = core.build_H_subspace(X, K, N)
        np.testing.assert_allclose(Hs, v1[np.ix_(basis, basis)], atol=1e-10)


def test_state_conversion_round_trip():
    psi = np.random.default_rng(0).standard_normal(4 ** 3)
    np.testing.assert_array_equal(lat.state_to_interleaved(lat.state_to_blocked(psi, 3), 3), psi)


@pytest.mark.parametrize("N", [2, 4])
def test_entropy_matches_v1_at_even_N(N):
    """Same spatial cut as v1 for even N (v1's odd-N cut split the middle site)."""
    M = N // 2
    _, v = lat.lowest(lat.build_H_sector(N, X, (M, M)), 1)
    assert abs(lat.spatial_entropy(v[:, 0], N, (M, M)) - core.REF_S[N]) < 1e-3
