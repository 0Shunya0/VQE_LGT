"""
Phase 4 ansatz zoo on the corrected Hamiltonian (`lattice.build_H`, blocked qubits).

* `HWEfficient`  hardware-efficient: L layers of [Ry, Rz on every qubit; CX ladder along
                 the interleaved line (0,f0) (0,f1) (1,f0) ...], then a final Ry Rz layer.
                 Full-space state vector, exact adjoint gradient; optional penalty
                 lam * Q_tot^2.  Starts from the neutral strong-coupling product state.
* `V1Ansatz`     the v1 circuit (`v1circuit.Circuit`, a free-fermion circuit) on the same
                 neutral product state (v1 started from all flavor-0 modes filled, which is
                 not neutral at odd N); Wick energy, analytic gradient.
* `LUCJPairs`    `lucj.LUCJ` with a third interaction pattern, ffsim's heavy-hex LUCJ:
                 same-flavor nearest neighbours, inter-flavor (p, p) only for p % 4 == 0.
                 Kept out of lucj.py so the Phase 3 code (and its cache hash) is unchanged.

CX counts.  HW: 2N - 1 CX per layer, nearest neighbour on a line (and on heavy-hex, which
contains long paths).  v1: 2N - 1 exchange gates exp(-i t (XX+YY)/4) per layer, 2 CX each.
`scripts/phase4_gates.py` confirms both by transpiling.
"""
from __future__ import annotations

import numpy as np

from . import freefermion as ff
from . import lattice as lat
from . import lucj
from . import v1circuit

# --- interaction patterns ---------------------------------------------------------

ALL_PATTERNS = ("full", "local", "heavyhex")


def interaction_pairs(N, pattern):
    """(aa, ab, bb) pairs; 'heavyhex' is ffsim's heavy-hex LUCJ pattern."""
    if pattern in lucj.PATTERNS:
        return lucj.interaction_pairs(N, pattern)
    if pattern == "heavyhex":
        aa = [(i, i + 1) for i in range(N - 1)]
        return aa, [(p, p) for p in range(0, N, 4)], list(aa)
    raise ValueError(pattern)


def n_params_lucj(N, L, pattern, final=True):
    aa, ab, bb = interaction_pairs(N, pattern)
    return L * (2 * N * N + len(aa) + len(ab) + len(bb)) + (2 * N * N if final else 0)


class LUCJPairs(lucj.LUCJ):
    """lucj.LUCJ for any pattern of `interaction_pairs` (same state, gradient, layout)."""

    def __init__(self, N, x, sector, L, pattern, ref_orbitals, K=0.0, final=True):
        import ffsim
        from ffsim.linalg.util import antihermitian_from_parameters
        self.ffsim = ffsim
        self.N, self.x, self.L, self.pattern, self.final = N, x, L, pattern, final
        self.nelec = (int(sector[0]), int(sector[1]))
        self.pairs = interaction_pairs(N, pattern)
        self.n_rot = N * N
        self.n_J = [len(p) for p in self.pairs]
        self.n_layer = 2 * self.n_rot + sum(self.n_J)
        self.n_params = n_params_lucj(N, L, pattern, final)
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
        self.tables = (lucj._excitations(s0, N), lucj._excitations(s1, N))
        self.basis = np.array([antihermitian_from_parameters(e, N) for e in np.eye(self.n_rot)])
        self.n_calls = 0

    def full_state(self, theta):
        psi = np.zeros(4 ** self.N, complex)
        psi[lat.sector_labels(self.N, self.nelec)] = self.state(theta)
        return psi


# --- neutral product state and the interleaved line --------------------------------

def neutral_product_modes(N):
    """Strong-coupling vacuum: both flavors on every odd site (Q_n = 0 everywhere)."""
    return [lat.mode(n, f, N) for n in range(1, N, 2) for f in (0, 1)]


def neutral_product_label(N):
    return int(sum(1 << p for p in neutral_product_modes(N)))


def line_order(N):
    """Blocked qubit index of each position on the interleaved line."""
    return [lat.mode(n, f, N) for n in range(N) for f in (0, 1)]


# --- hardware-efficient ansatz -----------------------------------------------------

class HWEfficient:
    """RyRz + CX-ladder ansatz on 2N qubits, energy of H (+ lam Q_tot^2) with adjoint gradient.

    Parameters per layer: (Ry, Rz) per qubit in line order; n_params = 4N (L + 1).
    Ry(t) = exp(-i t Y/2), Rz(t) = exp(-i t Z/2), CX(c -> t) along the line.
    """

    def __init__(self, N, L, x=None, K=0.0, H=None, lam=0.0, init_label=None):
        self.N, self.L, self.n = N, L, 2 * N
        self.order = line_order(N)
        self.n_params = 4 * N * (L + 1)
        self.n_cx = (2 * N - 1) * L
        self.init = neutral_product_label(N) if init_label is None else init_label
        if H is None and x is not None:
            H = lat.build_H(N, x, K)
        self.H = H
        self.q2 = (lat.q_tot_diag(N) ** 2).astype(float)
        self.lam = lam
        g, k = [], 0
        for layer in range(L + 1):
            for q in self.order:
                g.append(("ry", q, k)); g.append(("rz", q, k + 1)); k += 2
            if layer < L:
                for a, b in zip(self.order[:-1], self.order[1:]):
                    g.append(("cx", (a, b), None))
        self.gates = g

    # -- elementary gates on a state vector (qubit q = bit q of the label)
    def _view(self, psi, q):
        return psi.reshape(-1, 2, 1 << q)

    def _rot(self, psi, kind, q, t, inverse=False):
        v = self._view(psi, q)
        if inverse:
            t = -t
        if kind == "ry":
            c, s = np.cos(t / 2), np.sin(t / 2)
            a0, a1 = v[:, 0, :].copy(), v[:, 1, :].copy()
            v[:, 0, :] = c * a0 - s * a1
            v[:, 1, :] = s * a0 + c * a1
        else:
            v[:, 0, :] *= np.exp(-0.5j * t)
            v[:, 1, :] *= np.exp(0.5j * t)
        return psi

    def _cx(self, psi, c, t):
        T = psi.reshape([2] * self.n)
        ac, at = self.n - 1 - c, self.n - 1 - t
        idx = [slice(None)] * self.n
        idx[ac] = 1
        sub = T[tuple(idx)]
        ax = at - (1 if at > ac else 0)
        sub[...] = np.flip(sub, axis=ax).copy()
        return psi

    def _gen(self, psi, kind, q):
        """G psi with G = Y/2 (ry) or Z/2 (rz)."""
        out = psi.copy()
        v, w = self._view(psi, q), self._view(out, q)
        if kind == "ry":
            w[:, 0, :] = -0.5j * v[:, 1, :]
            w[:, 1, :] = 0.5j * v[:, 0, :]
        else:
            w[:, 1, :] *= -1
            out *= 0.5
        return out

    def state(self, theta):
        psi = np.zeros(1 << self.n, complex)
        psi[self.init] = 1
        for kind, q, k in self.gates:
            if kind == "cx":
                self._cx(psi, *q)
            else:
                self._rot(psi, kind, q, theta[k])
        return psi

    def _apply_H(self, psi):
        out = self.H @ psi
        if self.lam:
            out = out + self.lam * self.q2 * psi
        return out

    def energy(self, theta):
        psi = self.state(theta)
        return float(np.vdot(psi, self._apply_H(psi)).real)

    def energy_grad(self, theta):
        psi = self.state(theta)
        lam = self._apply_H(psi)
        E = float(np.vdot(psi, lam).real)
        grad = np.zeros(self.n_params)
        for kind, q, k in reversed(self.gates):
            if kind == "cx":
                self._cx(psi, *q)
                self._cx(lam, *q)
                continue
            grad[k] = 2 * np.vdot(lam, self._gen(psi, kind, q)).imag
            self._rot(psi, kind, q, theta[k], inverse=True)
            self._rot(lam, kind, q, theta[k], inverse=True)
        return E, grad


# --- v1 ansatz on the neutral product state --------------------------------------

class V1Ansatz:
    """v1circuit.Circuit started from the neutral product state; Wick energy."""

    def __init__(self, N, L, x, K=0.0):
        self.N, self.L = N, L
        self.circ = v1circuit.Circuit(N, L)
        self.model = ff.Model(N, x, K)
        self.modes = neutral_product_modes(N)
        self.rho0 = v1circuit.reference_rho(N, self.modes)
        self.n_params = self.circ.n_params
        self.n_cx = 2 * (2 * N - 1) * L

    def energy(self, theta):
        return self.circ.energy(theta, self.model, self.rho0)

    def energy_grad(self, theta):
        return self.circ.energy_grad(theta, self.model, self.rho0)

    def state(self, theta):
        U = np.eye(2 * self.N, dtype=complex)
        for g in self.circ._gates(theta):
            U = g @ U
        return ff.slater_state(U[:, self.modes], self.N)


# --- exact references and observables ----------------------------------------------

def neutral_ground_space(N, x, K, tol=1e-8, k=3):
    """(E0, G): lowest neutral-sector energy and an orthonormal basis (full space, columns)
    of every neutral eigenvector within tol * max(1, |E0|) of it (degeneracies included)."""
    found = []
    for s in lat.neutral_sectors(N):
        w, v = lat.lowest(lat.build_H_sector(N, x, s, K), k)
        for e, vec in zip(w, v.T):
            found.append((float(e), s, vec))
    E0 = min(e for e, _, _ in found)
    cols = []
    for e, s, vec in found:
        if e < E0 + tol * max(1.0, abs(E0)):
            full = np.zeros(4 ** N, complex)
            full[lat.sector_labels(N, s)] = vec
            cols.append(full)
    G, _ = np.linalg.qr(np.array(cols).T)
    return E0, G


def charge_sector_minima(N, x, K):
    """{Q_tot: lowest energy over all flavor sectors with that charge} (full Fock space)."""
    out = {}
    for s in lat.all_sectors(N):
        q = lat.q_tot(N, s)
        e = float(lat.lowest(lat.build_H_sector(N, x, s, K), 1)[0][0])
        out[q] = min(out.get(q, np.inf), e)
    return out


def penalty_threshold(N, x, K):
    """Exact gap condition for H + lam Q_tot^2: the global minimum is neutral iff
    lam > lam_c = max(0, max_{q != 0} (E0(0) - E0(q)) / q^2), since [H, Q_tot] = 0 makes the
    penalized minimum min_q (E0(q) + lam q^2)."""
    m = charge_sector_minima(N, x, K)
    cand = {q: (m[0] - e) / q ** 2 for q, e in m.items() if q != 0}
    q_star = max(cand, key=cand.get)
    return dict(lam_c=max(0.0, cand[q_star]), binding_charge=int(q_star), E0_by_charge={int(q): e for q, e in m.items()},
                raw=cand[q_star])


def observables(psi, N, G=None):
    """<Q_tot^2>, P(Q_tot != 0), <N0>, Var(N0), and the ground-space fidelity <psi|P_G|psi>."""
    p = np.abs(psi) ** 2
    q = lat.q_tot_diag(N)
    n0 = lat.number_diag(N, 0)
    N0 = float(p @ n0)
    out = dict(Q2=float(p @ q ** 2), leak=float(p[q != 0].sum()), N0=N0, varN0=float(p @ n0 ** 2 - N0 ** 2),
               norm=float(p.sum()))
    if G is not None:
        out["fidelity"] = float(np.sum(np.abs(G.conj().T @ psi) ** 2))
    return out
