"""Spin-unbalanced LUCJ ansatz on the UHF determinant (v2, Phase 3).

State:  |psi(theta)> = F * prod_{k=1..L} [ U_k exp(i J_k) U_k^dag ] |UHF>,
the operator of `ffsim.UCJOpSpinUnbalanced` (flavor 0 = alpha, flavor 1 = beta),
acting on the fixed-(N_0, N_1) sector in the ffsim layout, which is the
`lattice.build_H_sector` layout (index i0 * dim1 + i1, ascending strings).

* |UHF> = ffsim.slater_determinant with the UHF orbitals of `freefermion.hartree_fock`
  (the classically seeded state of Phase 2).
* U_k = (U_k^a, U_k^b) and F are general unitaries per flavor, U = expm(K), with K
  from `ffsim.linalg.util.antihermitian_from_parameters` (N^2 real parameters each).
* J_k = (J^aa, J^ab, J^bb) on the chosen interaction pairs:
    full  : all pairs (aa, bb upper triangle incl. diagonal; ab all N^2), which matches
            the all-to-all electric term;
    local : ab same site (p, p) and aa, bb nearest neighbours (p, p+1).
* The parameter vector is ffsim's own (`UCJOpSpinUnbalanced.from_parameters` order):
  per layer [K^a, K^b, J^aa, J^ab, J^bb], then the final [K^a, K^b].

With all parameters zero the operator is the identity, so the state is |UHF>.

`energy_grad` is an exact adjoint gradient: one forward pass, one backward pass that
un-applies each gate to the state and to lambda = H psi; diagonal-Coulomb gradients
from occupation contractions, orbital-rotation gradients from transition 1-RDMs
chained through the Frechet derivative of expm.  Checked against finite differences
in tests/test_phase3.py.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import expm, expm_frechet

from . import lattice as lat


# --- interaction patterns ---------------------------------------------------------

PATTERNS = ("full", "local")


def interaction_pairs(N, pattern):
    """(pairs_aa, pairs_ab, pairs_bb) in ffsim's format."""
    if pattern == "full":
        aa = [(i, j) for i in range(N) for j in range(i, N)]
        ab = [(i, j) for i in range(N) for j in range(N)]
    elif pattern == "local":
        aa = [(i, i + 1) for i in range(N - 1)]
        ab = [(i, i) for i in range(N)]
    else:
        raise ValueError(pattern)
    return aa, ab, list(aa)


def n_params(N, L, pattern, final=True):
    aa, ab, bb = interaction_pairs(N, pattern)
    return L * (2 * N * N + len(aa) + len(ab) + len(bb)) + (2 * N * N if final else 0)


# --- single-flavor transition 1-RDM -----------------------------------------------

def _excitations(s, N):
    """Table (src, dst, flat jk, sign) of <dst| a^dag_j a_k |src> over strings s."""
    s = np.asarray(s, dtype=np.int64)
    src, dst, jk, sg = [], [], [], []
    for k in range(N):
        occ_k = ((s >> k) & 1) == 1
        for j in range(N):
            if j == k:
                i = np.flatnonzero(occ_k)
                t, sign = s[i], np.ones(len(i), dtype=np.int64)
            else:
                i = np.flatnonzero(occ_k & (((s >> j) & 1) == 0))
                t = (s[i] ^ (1 << k)) | (1 << j)
                lo, hi = min(j, k) + 1, max(j, k)
                mask = ((1 << hi) - 1) ^ ((1 << lo) - 1)
                sign = 1 - 2 * (np.bitwise_count(s[i] & mask).astype(np.int64) % 2)
            src.append(i)
            dst.append(np.searchsorted(s, t))
            jk.append(np.full(len(i), j * N + k))
            sg.append(sign)
    return (np.concatenate(src), np.concatenate(dst), np.concatenate(jk),
            np.concatenate(sg).astype(float))


def _trdm(W, table, N):
    """T_jk = sum sign * W[dst, src]  (W[a', a] = <a'| ... |a> contracted over the other flavor)."""
    src, dst, jk, sg = table
    v = sg * W[dst, src]
    T = np.bincount(jk, weights=v.real, minlength=N * N) + 1j * np.bincount(jk, weights=v.imag, minlength=N * N)
    return T.reshape(N, N)


# --- the ansatz ---------------------------------------------------------------------

class LUCJ:
    """LUCJ on the UHF determinant in sector (N_0, N_1) of the K-shifted Hamiltonian."""

    def __init__(self, N, x, sector, L, pattern, ref_orbitals, K=0.0, final=True):
        import ffsim
        self.ffsim = ffsim
        self.N, self.x, self.L, self.pattern, self.final = N, x, L, pattern, final
        self.nelec = (int(sector[0]), int(sector[1]))
        self.pairs = interaction_pairs(N, pattern)
        self.n_rot = N * N
        self.n_J = [len(p) for p in self.pairs]
        self.n_layer = 2 * self.n_rot + sum(self.n_J)
        self.n_params = n_params(N, L, pattern, final)
        assert self.n_params == ffsim.UCJOpSpinUnbalanced.n_params(
            N, L, interaction_pairs=self.pairs, with_final_orbital_rotation=final)
        self.ref_orbitals = tuple(np.asarray(u) for u in ref_orbitals)
        self.ref = ffsim.slater_determinant(N, (range(self.nelec[0]), range(self.nelec[1])),
                                            orbital_rotation=self.ref_orbitals)
        s0, s1 = lat.strings(N, self.nelec[0]), lat.strings(N, self.nelec[1])
        self.shape = (len(s0), len(s1))
        self.occ = (lat.occupations(s0, N).astype(float), lat.occupations(s1, N).astype(float))
        self.h0, self.h1 = -x * lat._hopping(N, s0), -x * lat._hopping(N, s1)
        self.h1T = self.h1.T.tocsr()
        self.diag = lat._diagonal(N, x, K, None, s0, s1).astype(float)
        self.tables = (_excitations(s0, N), _excitations(s1, N))
        from ffsim.linalg.util import antihermitian_from_parameters
        self.basis = np.array([antihermitian_from_parameters(e, N) for e in np.eye(self.n_rot)])
        self.n_calls = 0

    # -- Hamiltonian on a sector state given as a (dim0, dim1) matrix
    def H(self, P):
        return self.h0 @ P + (self.h1T @ P.T).T + self.diag * P

    # -- parameters
    def _K(self, p):
        return np.tensordot(p, self.basis, 1)

    def _J(self, p):
        N = self.N
        mats, i = [], 0
        for pairs, n, sym in zip(self.pairs, self.n_J, (True, False, True)):
            J = np.zeros((N, N))
            if n:
                r, c = map(list, zip(*pairs))
                J[r, c] = p[i:i + n]
                if sym:
                    J[c, r] = p[i:i + n]
            mats.append(J)
            i += n
        return tuple(mats)

    def unpack(self, theta):
        theta = np.asarray(theta, dtype=float)
        n2, layers, i = self.n_rot, [], 0
        for _ in range(self.L):
            Ka, Kb = self._K(theta[i:i + n2]), self._K(theta[i + n2:i + 2 * n2])
            i += 2 * n2
            J = self._J(theta[i:i + sum(self.n_J)])
            i += sum(self.n_J)
            layers.append(((Ka, Kb), J))
        Kf = None
        if self.final:
            Kf = (self._K(theta[i:i + n2]), self._K(theta[i + n2:i + 2 * n2]))
        return layers, Kf

    def ffsim_operator(self, theta):
        return self.ffsim.UCJOpSpinUnbalanced.from_parameters(
            np.asarray(theta, dtype=float), norb=self.N, n_reps=self.L, interaction_pairs=self.pairs,
            with_final_orbital_rotation=self.final)

    def _gates(self, theta):
        layers, Kf = self.unpack(theta)
        U = [tuple(expm(K) for K in Ks) for Ks, _ in layers]
        F = None if Kf is None else tuple(expm(K) for K in Kf)
        g = [("R", tuple(u.conj().T for u in U[0])), ("D", layers[0][1])]
        for k in range(1, self.L):
            g.append(("R", tuple(U[k][s].conj().T @ U[k - 1][s] for s in range(2))))
            g.append(("D", layers[k][1]))
        last = U[-1] if F is None else tuple(F[s] @ U[-1][s] for s in range(2))
        g.append(("R", last))
        return g, layers, Kf, U, F

    def _apply(self, vec, gate, inverse=False):
        ff, N, ne = self.ffsim, self.N, self.nelec
        kind, op = gate
        if kind == "R":
            rot = tuple(u.conj().T for u in op) if inverse else op
            return ff.apply_orbital_rotation(vec, rot, norb=N, nelec=ne, copy=False)
        return ff.apply_diag_coulomb_evolution(vec, op, time=1.0 if inverse else -1.0, norb=N, nelec=ne, copy=False)

    def state(self, theta):
        gates = self._gates(theta)[0]
        v = self.ref.astype(complex)
        for g in gates:
            v = self._apply(v, g)
        return v

    def energy(self, theta):
        v = self.state(theta)
        P = v.reshape(self.shape)
        return float(np.vdot(P, self.H(P)).real)

    def energy_grad(self, theta):
        self.n_calls += 1
        gates, layers, Kf, U, F = self._gates(theta)
        v = self.ref.astype(complex)
        for g in gates:
            v = self._apply(v, g)
        psi = v.reshape(self.shape)
        lam = self.H(psi)
        E = float(np.vdot(psi, lam).real)
        psi, lam = psi.ravel(), lam.ravel()
        gJ, Gam = [None] * self.L, [None] * (self.L + 1)
        oa, ob = self.occ
        for idx in range(len(gates) - 1, -1, -1):
            kind, op = gates[idx]
            P, Lm = psi.reshape(self.shape), lam.reshape(self.shape)
            if kind == "D":
                w = np.conj(Lm) * P
                Pab = oa.T @ w @ ob
                r, c = w.sum(1), w.sum(0)
                Paa = oa.T @ (r[:, None] * oa)
                Pbb = ob.T @ (c[:, None] * ob)
                out = []
                for pairs, M, sym in zip(self.pairs, (Paa, Pab, Pbb), (True, False, True)):
                    vals = np.array([-(1.0 if (sym and i == j) else 2.0) * M[i, j].imag for i, j in pairs])
                    out.append(vals)
                gJ[idx // 2] = np.concatenate(out) if out else np.zeros(0)
            else:
                Wa = np.conj(Lm) @ P.T
                Wb = Lm.conj().T @ P
                T = (_trdm(Wa, self.tables[0], self.N), _trdm(Wb, self.tables[1], self.N))
                Gam[idx // 2] = tuple(op[s].conj().T @ T[s].T for s in range(2))
            psi = self._apply(psi, gates[idx], inverse=True)
            lam = self._apply(lam, gates[idx], inverse=True)
        # chain the rotation-gate gradients to U_k and F (dE = 2 Re tr(dU G))
        GU = [[np.zeros((self.N, self.N), complex) for _ in range(2)] for _ in range(self.L)]
        GF = [np.zeros((self.N, self.N), complex) for _ in range(2)]
        for s in range(2):
            GU[0][s] += Gam[0][s].conj().T
            for k in range(1, self.L):
                Gk = Gam[k][s]
                GU[k][s] += Gk.conj().T @ U[k - 1][s].conj().T
                GU[k - 1][s] += Gk @ U[k][s].conj().T
            GL = Gam[self.L][s]
            if F is None:
                GU[-1][s] += GL
            else:
                GF[s] += U[-1][s] @ GL
                GU[-1][s] += GL @ F[s]
        grad = []

        def rot_grad(K, G):
            C = expm_frechet(K, G, compute_expm=False)
            return 2 * np.real(np.einsum("mij,ji->m", self.basis, C))

        for k in range(self.L):
            (Ka, Kb), _ = layers[k]
            grad += [rot_grad(Ka, GU[k][0]), rot_grad(Kb, GU[k][1]), gJ[k]]
        if F is not None:
            grad += [rot_grad(Kf[0], GF[0]), rot_grad(Kf[1], GF[1])]
        return E, np.concatenate(grad)

    # -- warm start: append a zero layer to an L-1 optimum (same state, same energy)
    def embed(self, theta_prev):
        theta_prev = np.asarray(theta_prev, dtype=float)
        nl = self.n_layer
        body = theta_prev[:(self.L - 1) * nl]
        tail = theta_prev[(self.L - 1) * nl:]
        return np.concatenate([body, np.zeros(nl), tail])
