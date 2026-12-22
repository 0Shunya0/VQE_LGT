"""Phase 2: free-fermion tools, Hartree-Fock levels, and the v1 ansatz as a free-fermion circuit."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import schwinger.freefermion as ff
import schwinger.lattice as lat
import schwinger.v1circuit as v1c


def random_orbitals(n_modes, n_e, rng):
    z = rng.standard_normal((n_modes, n_modes)) + 1j * rng.standard_normal((n_modes, n_modes))
    return np.linalg.qr(z)[0][:, :n_e]


def neutral_ground(H, N):
    """Lowest eigenvalue of a full-space operator inside the neutral sector."""
    idx = np.flatnonzero(lat.q_tot_diag(N) == 0)
    return np.linalg.eigvalsh(H[np.ix_(idx, idx)].toarray())[0]


@pytest.mark.parametrize("N,x,K", [(2, 16, 0.0), (3, 2.5, 1.3), (4, 1.0, -0.7)])
def test_wick_energy_and_rdm_of_slater_determinants(N, x, K):
    rng = np.random.default_rng(N)
    H = lat.build_H(N, x, K)
    model = ff.Model(N, x, K)
    for n_e in (1, N, 2 * N - 1):
        C = random_orbitals(2 * N, n_e, rng)
        psi = ff.slater_state(C, N)
        assert np.vdot(psi, psi).real == pytest.approx(1, abs=1e-12)
        rho = ff.rdm(psi, N)
        assert np.abs(rho - C @ C.conj().T).max() < 1e-12
        assert model.energy(rho) == pytest.approx(np.vdot(psi, H @ psi).real, abs=1e-10)


def test_fock_is_the_energy_gradient():
    rng = np.random.default_rng(1)
    model = ff.Model(3, 4.0, 0.8)
    rho = random_orbitals(6, 3, rng)
    rho = rho @ rho.conj().T
    A = rng.standard_normal((6, 6)) + 1j * rng.standard_normal((6, 6))
    d = 1e-6 * (A + A.conj().T)
    dE = (model.energy(rho + d) - model.energy(rho - d)) / 2
    assert dE == pytest.approx(np.real(np.trace(model.fock(rho) @ d)), rel=1e-6)


@pytest.mark.parametrize("N", [2, 3])
def test_ghf_equals_ed_without_interaction(N):
    """Non-interacting limit: GHF is exact (N = 2 required, N = 3 as well)."""
    x, nu = 1.7, (0.9, -0.4)
    H = lat.build_H(N, x, nu=nu) - lat.build_H(N, 0.0, nu=(0.0, 0.0))     # drop the electric term
    model = ff.Model(N, x, nu=nu, interacting=False)
    out = ff.hartree_fock(model, "G", lat.neutral_filling(N), n_random=4)
    assert out["E"] == pytest.approx(neutral_ground(H, N), abs=1e-10)


@pytest.mark.parametrize("N", [3, 4])
def test_hf_exact_at_strong_coupling(N):
    """x = 0: the ground state is a product state, so every HF level equals ED."""
    E_ed = neutral_ground(lat.build_H(N, 0.0), N)
    M = lat.neutral_filling(N)
    model = ff.Model(N, 0.0)
    assert ff.hartree_fock(model, "G", M)["E"] == pytest.approx(E_ed, abs=1e-10)
    assert min(ff.hartree_fock(model, "U", s)["E"] for s in lat.neutral_sectors(N)) == pytest.approx(E_ed, abs=1e-10)


@pytest.mark.parametrize("N,x,K", [(4, 16.0, 0.0), (5, 2.0, 0.0), (4, 4.0, 1.1)])
def test_hf_levels_idempotent_and_ordered(N, x, K):
    model = ff.Model(N, x, K)
    M = lat.neutral_filling(N)
    s = (M // 2, M // 2)
    R = ff.hartree_fock(model, "R", s)
    U = ff.hartree_fock(model, "U", s, seeds=[R["rho"]])
    G = ff.hartree_fock(model, "G", M, seeds=[U["rho"]])
    for out, kind in ((R, "R"), (U, "U"), (G, "G")):
        rho = out["rho"]
        assert out["converged"]
        assert np.abs(rho @ rho - rho).max() < 1e-10
        assert np.abs(rho - rho.conj().T).max() < 1e-12
        assert np.trace(rho).real == pytest.approx(M, abs=1e-10)
        assert out["E"] == pytest.approx(model.energy(rho), abs=1e-12)
        if kind != "G":
            assert np.abs(rho[:N, N:]).max() < 1e-12
            assert ff.flavor_numbers(rho, N) == pytest.approx(s, abs=1e-10)
    assert np.abs(R["rho"][:N, :N] - R["rho"][N:, N:]).max() < 1e-10
    assert G["E"] <= U["E"] + 1e-10 and U["E"] <= R["E"] + 1e-10
    # the HF energy is the expectation value of H in the HF Slater determinant
    C = np.linalg.eigh(U["rho"])[1][:, -M:]
    psi = ff.slater_state(C, N)
    assert np.vdot(psi, lat.build_H(N, x, K) @ psi).real == pytest.approx(U["E"], abs=1e-9)


@pytest.mark.parametrize("N", [2, 3])
def test_v1_gates_are_one_body(N):
    assert v1c.check_generators(N) < 1e-14


@pytest.mark.parametrize("N,L", [(2, 2), (3, 1), (3, 2)])
def test_v1_free_fermion_circuit_reproduces_legacy_statevector(N, L):
    from schwinger import core
    rng = np.random.default_rng(10 * N + L)
    circ = v1c.Circuit(N, L)
    rho0 = v1c.reference_rho(N, v1c.v1_reference_modes(N))
    psi0 = lat.state_to_blocked(core.make_psi0(N), N)
    assert np.abs(ff.rdm(psi0, N) - rho0).max() < 1e-14
    model = ff.Model(N, 16.0, 0.6)
    H = lat.build_H(N, 16.0, 0.6)
    for _ in range(3):
        theta = rng.uniform(-np.pi, np.pi, circ.n_params)
        psi = lat.state_to_blocked(core.gauge_invariant_ansatz(theta, core.make_psi0(N), 2 * N, L), N)
        rho = circ.rho(theta, rho0)
        assert np.abs(ff.rdm(psi, N) - rho).max() < 1e-12
        assert circ.energy(theta, model, rho0) == pytest.approx(np.vdot(psi, H @ psi).real, abs=1e-10)
        occ = ff.natural_occupations(ff.rdm(psi, N))
        assert np.abs(occ - np.round(occ)).max() < 1e-12


def test_v1_circuit_gradient():
    rng = np.random.default_rng(3)
    circ, model = v1c.Circuit(3, 2), ff.Model(3, 16.0, 0.4)
    rho0 = v1c.reference_rho(3, v1c.v1_reference_modes(3))
    theta = rng.uniform(-np.pi, np.pi, circ.n_params)
    _, g = circ.energy_grad(theta, model, rho0)
    fd = [(circ.energy(theta + e, model, rho0) - circ.energy(theta - e, model, rho0)) / 2e-6
          for e in 1e-6 * np.eye(circ.n_params)]
    assert np.abs(g - fd).max() < 1e-5


def test_uhf_state_from_ffsim_orbital_rotation():
    ffsim = pytest.importorskip("ffsim")
    N, x = 4, 16.0
    model = ff.Model(N, x)
    s = (2, 2)
    U = ff.hartree_fock(model, "U", s)
    rots = tuple(o for o in U["orbitals"])                     # eigenvectors, occupied first
    vec = ffsim.slater_determinant(N, (range(s[0]), range(s[1])), orbital_rotation=rots)
    H = lat.build_H_sector(N, x, s)
    assert np.vdot(vec, H @ vec).real == pytest.approx(U["E"], abs=1e-10)
    full = np.zeros(4 ** N, complex)
    full[lat.sector_labels(N, s)] = vec
    assert np.abs(ff.rdm(full, N) - U["rho"]).max() < 1e-10


@pytest.mark.parametrize("N,s", [(4, (2, 2)), (5, (3, 1))])
def test_slater_entropy_and_flavor_spin(N, s):
    """Correlation-matrix entropy equals the state-vector entropy (Phase 1 cut);
    the flavor-spin vector from the 1-RDM equals the operator expectation."""
    rng = np.random.default_rng(N)
    C = np.zeros((2 * N, sum(s)), complex)
    C[:N, :s[0]] = random_orbitals(N, s[0], rng)
    C[N:, s[0]:] = random_orbitals(N, s[1], rng)
    full = ff.slater_state(C, N)
    rho = ff.rdm(full, N)
    vec = full[lat.sector_labels(N, s)]
    assert ff.entropy(rho, N) == pytest.approx(lat.spatial_entropy(vec, N, s), abs=1e-10)
    # flavor-mixing determinant: compare <S_+> with the operator
    Cm = random_orbitals(2 * N, sum(s), rng)
    psi = ff.slater_state(Cm, N)
    h = np.zeros((2 * N, 2 * N))
    for n in range(N):
        h[lat.mode(n, 0, N), lat.mode(n, 1, N)] = 1
    sp_ = np.vdot(psi, v1c.one_body_operator(h, N) @ psi)
    sx, sy, sz = ff.flavor_spin(ff.rdm(psi, N), N)
    assert (sx, sy) == pytest.approx((sp_.real, sp_.imag), abs=1e-12)
    p = np.abs(psi) ** 2
    assert sz == pytest.approx(p @ (lat.number_diag(N, 0) - lat.number_diag(N, 1)) / 2, abs=1e-12)


def test_newton_polish_converges_a_slow_sector():
    """N = 24, x = 1, sector (14, 10): damping + DIIS leave a residual near 1e-3; the polish converges."""
    model = ff.Model(24, 1.0)
    out = ff.scf(model, "U", (14, 10), ff._product_rho(24, "U", (14, 10)))
    assert not out["converged"]
    pol = ff.scf(model, "U", (14, 10), ff.newton_polish(model, "U", (14, 10), out["rho"]), maxiter=50)
    assert pol["converged"] and pol["E"] <= out["E"] + 1e-12
