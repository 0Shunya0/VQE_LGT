"""
Two-flavor staggered lattice Schwinger model: conventions and the single
Hamiltonian builder (v2).

Every v2 module gets H from `build_H` (full Fock space) or `build_H_sector`
(fixed flavor numbers).  `schwinger.core.build_H_full` / `build_H_subspace` are
thin wrappers that translate these into the v1 basis.

MODEL (dimensionless, open boundaries, massless, F = 2 flavors, n = 0..N-1)

    W = -x sum_{f} sum_{n=0}^{N-2} (c^dag_{n,f} c_{n+1,f} + h.c.)
        + sum_f nu_f N_f
        + sum_{n=0}^{N-2} ( sum_{k=0}^{n} Q_k )^2

    x = 1/(a g)^2,   nu_0 = 2 sqrt(x) K,   nu_1 = 0.

The chemical-potential term has no staggered sign.  The electric sum runs over
the N-1 links; in the neutral sector an (N-1)-th term would be Q_tot^2 = 0.

STAGGERED CHARGE AND SITE ORIGIN

    Q_n = sum_{f} [ c^dag_{n,f} c_{n,f} - (1 - (-1)^n)/2 ]
        = n_{n,0} + n_{n,1} - (1 - (-1)^n),        n = 0, 1, ..., N-1.

The background is per flavor, so with F = 2 it is 0 on even sites and 2 on odd
sites.  This is the definition of Melzer et al. (arXiv:2504.20824, Q_n with the
F/2 prefactor) with their site index n = 0, ..., N-1.  What fixes each choice:

  * Background 2 per odd site (not 1): the N = 2, x = 16 benchmark.  At K = -14 both
    flavor-0 modes are filled (chemical term -224) and E0 = -223 needs neutral
    filling 2.  Background 1 per odd site gives -127.508.
  * Origin n = 0 (first site has zero background): Melzer's definition, NOT the
    benchmark.  For even N, reflection plus neutrality makes the neutral spectrum
    identical for either origin, so E0 = -223, -30.5644, +1 cannot tell them apart.
    The origin does change (i) charged-sector energies, and so the global minimum:
    -237.570 (origin 0) vs -239.508 (origin 1) at N = 2, K = -14; and (ii) neutral
    energies at odd N when K != 0, because the neutral filling is N-1 vs N+1.

tests/test_foundations.py::test_site_origin_and_background checks these statements.
Consequence for the results: EVERY odd-N energy quoted at K != 0 depends on the
choice n = 0.  Odd-N energies at K = 0 and all even-N neutral energies do not.

MASS

The lattice mass term sum_n (-1)^n n_{n,f} is absent: m_lat = 0.  With the additive
mass shift m_lat = m - N_f g^2 a / 8 (Dempsey, Klebanov, Pufu, Zan, PRR 4, 043133;
N_f-flavor form in their discussion), N_f = 2 gives the continuum mass

    m/g = a g / 4 = 1 / (4 sqrt(x)),

i.e. 0.25 at x = 1 and 0.0442 at x = 32.  See `m_over_g`.

NEUTRAL SECTOR

    Q_tot = N_0 + N_1 - 2 floor(N/2).

Neutral filling is N_0 + N_1 = N for even N and N - 1 for odd N, so the neutral
dimension is C(2N, N) (even) or C(2N, N-1) (odd).  Half filling at odd N, which
v1 called neutral, has Q_tot = +1.

MODE / QUBIT ORDERING ("blocked", the v2 default)

    qubit(n, f) = f*N + n        all flavor-0 sites first, then all flavor-1.

Qubit q is bit q of the integer basis label (little-endian, as in Qiskit) and
bit = 1 means OCCUPIED: c^dag c = (1 - Z)/2.  Label s = s1 * 2^N + s0, where s_f
is the occupation bit string of flavor f.  Hops stay inside a flavor, so they are
nearest-neighbour on each chain and carry no Jordan-Wigner string.

Sector vectors are indexed as (i0, i1) -> i0 * dim1 + i1 over ascending bit
strings with N_f bits set.  This is ffsim's layout with flavor 0 = spin alpha and
flavor 1 = spin beta, nelec = (N_0, N_1) (checked in tests/test_phase1.py).

V1 ORDERING ("interleaved"): qubit p = 2n + f is bit (2N-1-p) of the label
(big-endian) and bit = 0 means occupied.  `interleaved_to_blocked` gives the exact
signed basis map between the two.
"""
from functools import lru_cache
from math import comb

import numpy as np
import scipy.sparse as sp

F = 2


# --- conventions -------------------------------------------------------------

def mode(n, f, N):
    """Blocked mode/qubit index of site n, flavor f."""
    return f * N + n


def background(N):
    """Background occupation subtracted on each site: 0 (even n), 2 (odd n)."""
    return np.array([F * (n % 2) for n in range(N)])


def neutral_filling(N):
    """Total fermion number N_0 + N_1 at which Q_tot = 0."""
    return int(background(N).sum())


def neutral_dim(N):
    """Counting formula: C(2N, N) for even N, C(2N, N-1) for odd N."""
    return comb(2 * N, N if N % 2 == 0 else N - 1)


def all_sectors(N):
    return [(N0, N1) for N0 in range(N + 1) for N1 in range(N + 1)]


def neutral_sectors(N):
    """Flavor sectors (N_0, N_1) with Q_tot = 0."""
    M = neutral_filling(N)
    return [(N0, M - N0) for N0 in range(N + 1) if 0 <= M - N0 <= N]


def q_tot(N, sector):
    return sum(sector) - neutral_filling(N)


def sector_dim(N, sector):
    return comb(N, sector[0]) * comb(N, sector[1])


def nu_of(K, x):
    """(nu_0, nu_1) = (2 sqrt(x) K, 0)."""
    return 2.0 * np.sqrt(x) * K, 0.0


def m_over_g(x):
    """Continuum mass m/g that the m_lat = 0 lattice model corresponds to."""
    return 1.0 / (4.0 * np.sqrt(x))


# --- single-flavor building blocks ---------------------------------------------

@lru_cache(maxsize=None)
def strings(N, Nf=None):
    """Ascending occupation bit strings of one flavor (all, or with Nf bits set)."""
    s = np.arange(2 ** N, dtype=np.int64)
    if Nf is None:
        return s
    return s[np.bitwise_count(s) == Nf]


def occupations(s, N):
    """Occupation array of shape (len(s), N); column n is site n."""
    return (np.asarray(s)[:, None] >> np.arange(N)) & 1


def _hopping(N, s):
    """sum_n (c^dag_n c_{n+1} + h.c.) on the single-flavor strings s.

    Adjacent modes of one chain: no Jordan-Wigner sign.
    """
    rows, cols = [], []
    for n in range(N - 1):
        i = np.flatnonzero(((s >> n) & 3) == 1)      # n occupied, n+1 empty
        j = np.searchsorted(s, s[i] ^ (3 << n))
        rows += [i, j]
        cols += [j, i]
    if not rows:
        return sp.csr_matrix((len(s), len(s)))
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    return sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(s), len(s)))


def _diagonal(N, x, K, nu, s0, s1):
    """Chemical + electric energy, shape (len(s0), len(s1))."""
    nu0, nu1 = nu_of(K, x) if nu is None else nu
    o0, o1 = occupations(s0, N), occupations(s1, N)
    # sum_{k<=n} Q_k on links n = 0..N-2, split into its two flavor parts
    L0 = np.cumsum(o0 - background(N), axis=1)[:, :-1]
    L1 = np.cumsum(o1, axis=1)[:, :-1]
    electric = (L0 ** 2).sum(1)[:, None] + (L1 ** 2).sum(1)[None, :] + 2 * L0 @ L1.T
    return electric + nu0 * o0.sum(1)[:, None] + nu1 * o1.sum(1)[None, :]


# --- the Hamiltonian -------------------------------------------------------------

def build_H(N, x, K=0.0, nu=None):
    """Sparse real-symmetric W on the full 2^(2N) Fock space, blocked ordering.

    `nu=(nu_0, nu_1)` overrides the default (2 sqrt(x) K, 0).
    """
    s = strings(N)
    I = sp.identity(len(s), format="csr")
    h = -x * _hopping(N, s)
    d = _diagonal(N, x, K, nu, s, s)                 # [s0, s1]
    # label = s1 * 2^N + s0, so flavor 1 is the left Kronecker factor
    return (sp.kron(I, h) + sp.kron(h, I) + sp.diags(d.T.ravel().astype(float))).tocsr()


def build_H_sector(N, x, sector, K=0.0, nu=None):
    """Sparse real-symmetric W restricted to fixed (N_0, N_1).

    Index (i0, i1) -> i0 * dim1 + i1; `sector_labels` gives full-space labels.
    """
    s0, s1 = strings(N, sector[0]), strings(N, sector[1])
    h0, h1 = -x * _hopping(N, s0), -x * _hopping(N, s1)
    d = _diagonal(N, x, K, nu, s0, s1)
    return (sp.kron(h0, sp.identity(len(s1))) + sp.kron(sp.identity(len(s0)), h1)
            + sp.diags(d.ravel().astype(float))).tocsr()


def sector_operator(N, x, sector, K=0.0, nu=None):
    """Matrix-free version of `build_H_sector` (same pieces, no Kronecker products)."""
    from scipy.sparse.linalg import LinearOperator
    s0, s1 = strings(N, sector[0]), strings(N, sector[1])
    h0, h1 = -x * _hopping(N, s0), -x * _hopping(N, s1)
    d = _diagonal(N, x, K, nu, s0, s1).astype(float)

    def matvec(v):
        P = v.reshape(d.shape)
        return (h0 @ P + (h1 @ P.T).T + d * P).ravel()

    n = d.size
    return LinearOperator((n, n), matvec=matvec, rmatvec=matvec, dtype=float)


def sector_labels(N, sector):
    """Full-space label of each sector basis state, in sector index order."""
    s0, s1 = strings(N, sector[0]), strings(N, sector[1])
    return (s0[:, None] + (s1[None, :] << N)).ravel()


# --- diagonal observables on the full space (returned as 1-D diagonals) ----------

def number_diag(N, f):
    s = np.arange(4 ** N, dtype=np.int64)
    return np.bitwise_count((s >> (f * N)) & (2 ** N - 1)).astype(np.int64)


def charge_diag(N, n):
    """Diagonal of the staggered charge Q_n."""
    s = np.arange(4 ** N, dtype=np.int64)
    return ((s >> n) & 1) + ((s >> (N + n)) & 1) - background(N)[n]


def q_tot_diag(N):
    return number_diag(N, 0) + number_diag(N, 1) - neutral_filling(N)


# --- ordering conversion -----------------------------------------------------------

@lru_cache(maxsize=None)
def interleaved_to_blocked(N):
    """Signed basis map (perm, sign): psi_blocked[perm[s]] = sign[s] * psi_interleaved[s].

    Maps the v1 basis (qubit 2n+f, big-endian, bit 0 = occupied) to the v2 basis.
    The sign has two parts:
      * moving flavor-0 creation operators past flavor-1 ones: (-1) per pair with
        flavor 1 on site m and flavor 0 on a later site n > m;
      * v1 uses Z = +1 for "occupied", so the string Z between the two ends of a hop
        is -(-1)^{n} and v1's hop is +x(c^dag c + h.c.); the gauge change
        c_n -> (-1)^n c_n restores -x.
    With this map v1's W and `build_H` are equal as matrices, not just isospectral.
    """
    s = np.arange(4 ** N, dtype=np.int64)
    occ = np.empty((len(s), N, F), dtype=np.int64)
    for n in range(N):
        for f in range(F):
            occ[:, n, f] = 1 - ((s >> (2 * N - 1 - (F * n + f))) & 1)
    perm = sum(occ[:, n, f] << mode(n, f, N) for n in range(N) for f in range(F))
    earlier_f1 = np.cumsum(occ[:, :, 1], axis=1) - occ[:, :, 1]
    swaps = (earlier_f1 * occ[:, :, 0]).sum(1)
    gauge = (occ.sum(2) * np.arange(N)).sum(1)
    return perm, 1 - 2 * ((swaps + gauge) % 2)


def state_to_blocked(psi_interleaved, N):
    perm, sign = interleaved_to_blocked(N)
    out = np.empty_like(psi_interleaved)
    out[perm] = sign * psi_interleaved
    return out


def state_to_interleaved(psi_blocked, N):
    perm, sign = interleaved_to_blocked(N)
    return sign * psi_blocked[perm]


def operator_to_interleaved(A, N):
    """Express a blocked-basis operator in the v1 interleaved basis."""
    perm, sign = interleaved_to_blocked(N)
    S = sp.diags(sign.astype(float))
    return (S @ sp.csr_matrix(A)[perm][:, perm] @ S).tocsr()


# --- exact diagonalization ----------------------------------------------------------

DENSE_MAX = 1500
EIGSH_SEED = 20260930


def lowest(H, k=2):
    """k lowest eigenpairs; dense below DENSE_MAX, else Lanczos with a fixed start.

    H is a sparse matrix or a LinearOperator (sector_operator)."""
    d = H.shape[0]
    k = min(k, d)
    if d <= DENSE_MAX:
        w, v = np.linalg.eigh(H.toarray() if sp.issparse(H) else H @ np.eye(d))
        return w[:k], v[:, :k]
    from scipy.sparse.linalg import eigsh
    v0 = np.random.default_rng(EIGSH_SEED).standard_normal(d)
    w, v = eigsh(H, k=k, which="SA", v0=v0, tol=0, ncv=max(30, 2 * k + 1))
    o = np.argsort(w)
    return w[o], v[:, o]


def spatial_entropy(psi_sector, N, sector, cut=None):
    """Von Neumann entropy (nats) of sites 0..cut-1, both flavors; cut = floor(N/2).

    The state is block diagonal in the flavor numbers (a0, a1) of the left part.
    Moving the left flavor-1 modes next to the left flavor-0 modes costs the sign
    (-1)^(a1 * (N_0 - a0)), constant within a block, so plain block SVDs suffice.
    For odd N the cut is between sites; v1 cut through the middle site.
    """
    cut = N // 2 if cut is None else cut
    psi = np.asarray(psi_sector).reshape(len(strings(N, sector[0])), -1)

    def split(Nf):
        s = strings(N, Nf)
        left, right = s & (2 ** cut - 1), s >> cut
        blocks = {}
        for a in range(max(0, Nf - (N - cut)), min(cut, Nf) + 1):
            idx = np.flatnonzero(np.bitwise_count(left) == a)
            # ascending s orders by right string, then left string
            blocks[a] = (idx, comb(N - cut, Nf - a), comb(cut, a))
        return blocks

    p = []
    for i0, r0, l0 in split(sector[0]).values():
        for i1, r1, l1 in split(sector[1]).values():
            m = psi[np.ix_(i0, i1)].reshape(r0, l0, r1, l1).transpose(1, 3, 0, 2)
            p.append(np.linalg.svd(m.reshape(l0 * l1, r0 * r1), compute_uv=False) ** 2)
    p = np.concatenate(p)
    p = p[p > 1e-30]
    return float(-(p * np.log(p)).sum())
