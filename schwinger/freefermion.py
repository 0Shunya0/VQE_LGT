"""
Free-fermion (Slater determinant) tools for the two-flavor model: Wick energies,
1-RDMs of state vectors, and Hartree-Fock at three levels.

MODES AND 1-RDM

Modes are the blocked qubits of `lattice`: p = f*N + n.  The 1-RDM is
rho[p, q] = <c^dag_q c_p>, so a Slater determinant with orbitals in the columns of
C (2N x N_e) has rho = C C^dag.  Jordan-Wigner signs follow `lattice`: basis state
s = c^dag_{p1} c^dag_{p2} ... |0> with p1 < p2 < ..., and c_p carries (-1) per
occupied mode below p.

ENERGY OF A SLATER DETERMINANT

With n_k = n_{k,0} + n_{k,1} and B_n = sum_{k<=n} background_k, the electric term is

    sum_{n=0}^{N-2} (sum_{k<=n} n_k - B_n)^2
        = sum_{pq} V_pq n_p n_q - 2 sum_p w_p n_p + sum_n B_n^2,
    V_pq = max(0, N - 1 - max(site_p, site_q)),   w_p = sum_{n=site_p}^{N-2} B_n,

so W = sum_pq h_pq c^dag_p c_q + sum_pq V_pq n_p n_q + const with h the hopping,
chemical potential and -2 w.  Wick's theorem gives
<n_p n_q> = delta_pq rho_pp + rho_pp rho_qq - |rho_pq|^2, hence

    E[rho] = Tr(h rho) + sum_p V_pp rho_pp + sum_pq V_pq (rho_pp rho_qq - |rho_pq|^2) + const,

Hartree plus Fock exchange.  Exchange runs over every pair of modes the orbitals mix,
so within each flavor for fixed (N_0, N_1) and also across flavors for GHF.

HARTREE-FOCK LEVELS  (orbitals may be complex; each level contains the next)

    GHF  one set of 2N x 2N orbitals mixing the flavors; fixes N_0 + N_1 only.
    UHF  fixed (N_0, N_1): separate orbitals for each flavor.
    RHF  N_0 = N_1: the same orbitals for both flavors.

so E_GHF <= E_UHF <= E_RHF at equal total number.  `hartree_fock` runs SCF with
aufbau occupation from several starts (non-interacting, strong-coupling
product state, random unitaries, plus any seeds passed in) and keeps the lowest;
see `scf` for the iteration (optimal damping, then DIIS); starts that do not
converge that way get a second-order polish (`newton_polish`).
"""
import numpy as np
from scipy.linalg import expm

from . import lattice as lat


# --- the model in one-body / density-density form -------------------------------

def sites(N):
    """Site of each blocked mode."""
    return np.tile(np.arange(N), 2)


def interaction(N):
    s = sites(N)
    return np.maximum(0, N - 1 - np.maximum.outer(s, s)).astype(float)


def one_body(N, x, K=0.0, nu=None, interacting=True):
    """(h, const): one-body matrix (2N x 2N) including -2 w from the electric term."""
    nu0, nu1 = lat.nu_of(K, x) if nu is None else nu
    h = np.zeros((2 * N, 2 * N))
    for f, nuf in ((0, nu0), (1, nu1)):
        for n in range(N - 1):
            p, q = lat.mode(n, f, N), lat.mode(n + 1, f, N)
            h[p, q] = h[q, p] = -x
        h[f * N:(f + 1) * N, f * N:(f + 1) * N] += nuf * np.eye(N)
    if not interacting:
        return h, 0.0
    B = np.cumsum(lat.background(N))[:-1]                   # links n = 0..N-2
    w = np.array([B[n:].sum() for n in range(N)])
    h -= 2 * np.diag(w[sites(N)])
    return h, float((B ** 2).sum())


class Model:
    """h, V, const for one (N, x, K); `interacting=False` drops the electric term."""

    def __init__(self, N, x, K=0.0, nu=None, interacting=True):
        self.N, self.x, self.K, self.nu = N, x, K, nu
        self.h, self.const = one_body(N, x, K, nu, interacting)
        self.V = interaction(N) if interacting else np.zeros((2 * N, 2 * N))

    def energy(self, rho):
        d = np.real(np.diag(rho))
        V = self.V
        return float(np.real(np.trace(self.h @ rho)) + V.diagonal() @ d + d @ V @ d
                     - np.sum(V * np.abs(rho) ** 2) + self.const)

    def fock(self, rho):
        """F with dE = Tr(F d rho) for Hermitian variations."""
        d = np.real(np.diag(rho))
        return self.h + np.diag(self.V.diagonal() + 2 * self.V @ d) - 2 * self.V * rho


# --- 1-RDM of a state vector -------------------------------------------------------

def rdm(psi, N):
    """rho[p, q] = <c^dag_q c_p> of a full-space state vector (blocked basis)."""
    psi = np.asarray(psi)
    s = np.arange(len(psi), dtype=np.int64)
    rho = np.zeros((2 * N, 2 * N), complex)
    for p in range(2 * N):
        rho[p, p] = np.sum(np.abs(psi[((s >> p) & 1) == 1]) ** 2)
        for q in range(p):
            # c^dag_q c_p |s>: needs p occupied, q empty
            i = s[(((s >> p) & 1) == 1) & (((s >> q) & 1) == 0)]
            j = i ^ (1 << p) ^ (1 << q)
            between = np.bitwise_count(i & (((1 << p) - 1) ^ ((1 << (q + 1)) - 1))).astype(np.int64)
            sign = 1 - 2 * (between % 2)
            rho[p, q] = np.sum(np.conj(psi[j]) * sign * psi[i])
            rho[q, p] = np.conj(rho[p, q])
    return rho


def slater_state(C, N):
    """Full-space state vector of the Slater determinant with orbitals C (2N x N_e)."""
    from itertools import combinations
    C = np.asarray(C)
    psi = np.zeros(4 ** N, complex)
    for occ in combinations(range(2 * N), C.shape[1]):
        psi[sum(1 << p for p in occ)] = np.linalg.det(C[list(occ), :])
    return psi


def natural_occupations(rho):
    return np.sort(np.linalg.eigvalsh((rho + rho.conj().T) / 2))[::-1]


# --- Hartree-Fock ------------------------------------------------------------------

def _blocks(N, kind, nelec):
    """[(modes, n_occ)] for the orbital blocks of each level."""
    allm, f0, f1 = np.arange(2 * N), np.arange(N), np.arange(N, 2 * N)
    if kind == "G":
        return [(allm, int(nelec))]
    n0, n1 = nelec
    if kind == "U":
        return [(f0, n0), (f1, n1)]
    if kind == "R":
        if n0 != n1:
            raise ValueError("RHF here means N_0 = N_1")
        return [(f0, n0), (f1, n1)]
    raise ValueError(kind)


def _aufbau(F, N, kind, nelec):
    """Idempotent rho from the lowest orbitals of F; returns (rho, homo-lumo gaps, orbitals)."""
    rho = np.zeros((2 * N, 2 * N), complex)
    gaps, orbs = [], []
    if kind == "R":
        n = nelec[0]
        e, U = np.linalg.eigh((F[:N, :N] + F[N:, N:]) / 2)
        P = U[:, :n] @ U[:, :n].conj().T
        rho[:N, :N] = rho[N:, N:] = P
        gaps.append(e[n] - e[n - 1] if 0 < n < N else np.inf)
        orbs.append(U)
        return rho, gaps, orbs
    for m, n in _blocks(N, kind, nelec):
        e, U = np.linalg.eigh(F[np.ix_(m, m)])
        rho[np.ix_(m, m)] = U[:, :n] @ U[:, :n].conj().T
        gaps.append(e[n] - e[n - 1] if 0 < n < len(m) else np.inf)
        orbs.append(U)
    return rho, gaps, orbs


def _effective_fock(model, rho, kind):
    F = model.fock(rho)
    N = model.N
    if kind == "G":
        return F
    Fe = np.zeros_like(F)
    if kind == "U":
        Fe[:N, :N], Fe[N:, N:] = F[:N, :N], F[N:, N:]
    else:
        Fe[:N, :N] = Fe[N:, N:] = (F[:N, :N] + F[N:, N:]) / 2
    return Fe


# A run counts as converged when ||[F, rho]|| < CONVERGED.  The energy error is then of order
# residual^2 / (orbital Hessian), below 1e-15 here; rounding in F limits the residual to
# about 1e-10..1e-9 at N = 60.
CONVERGED = 1e-8


def _quadratic(model, D):
    """Interaction energy as a quadratic form: E(rho + l D) - E(rho) = l Tr(F D) + l^2 Q(D)."""
    d = np.real(np.diag(D))
    return float(d @ model.V @ d - np.sum(model.V * np.abs(D) ** 2))


def _diis_step(Fs, errs):
    k = len(Fs)
    Bm = -np.ones((k + 1, k + 1))
    Bm[k, k] = 0
    for a in range(k):
        for b in range(k):
            Bm[a, b] = np.real(np.vdot(errs[a], errs[b]))
    rhs = np.zeros(k + 1)
    rhs[k] = -1
    c = np.linalg.lstsq(Bm, rhs, rcond=None)[0][:k]
    return sum(ci * Fi for ci, Fi in zip(c, Fs))


def scf(model, kind, nelec, rho0, tol=1e-10, maxiter=2000, diis_size=8, oda_tol=1e-4, stage=200):
    """One SCF run from rho0.

    Stage A, optimal damping (Cances-Le Bris ODA): rho <- rho + l (sigma - rho), sigma the
    aufbau density of F(rho), with l in [0, 1] minimizing the energy, which is exactly
    quadratic in l.  The energy never rises, so this converges from any start.
    Stage B, DIIS on the commutator [F, rho] from the aufbau density, kept only while the
    energy does not rise.  The stages alternate until ||[F, rho]|| < tol or maxiter.
    """
    N = model.N
    rho, it, mode = rho0.copy(), 0, "oda"
    while it < maxiter:
        if mode == "oda":
            for _ in range(stage):
                it += 1
                F = _effective_fock(model, rho, kind)
                sigma, _, _ = _aufbau(F, N, kind, nelec)
                D = sigma - rho
                a, b = float(np.real(np.trace(F @ D))), _quadratic(model, D)
                lam = 1.0 if b <= 0 else min(1.0, max(0.0, -a / (2 * b)))
                rho = rho + lam * D
                if np.linalg.norm(D) < oda_tol or it >= maxiter:
                    break
            mode = "diis"
            continue
        rho, _, _ = _aufbau(_effective_fock(model, rho, kind), N, kind, nelec)
        start, E_start = rho, model.energy(rho)
        Fs, errs = [], []
        for _ in range(stage):
            it += 1
            F = _effective_fock(model, rho, kind)
            err = F @ rho - rho @ F
            if np.linalg.norm(err) < tol:
                break
            Fs, errs = (Fs + [F])[-diis_size:], (errs + [err])[-diis_size:]
            rho, _, _ = _aufbau(_diis_step(Fs, errs), N, kind, nelec)
            if it >= maxiter:
                break
        F = _effective_fock(model, rho, kind)
        if np.linalg.norm(F @ rho - rho @ F) < tol:
            break
        if model.energy(rho) > E_start:                       # DIIS went uphill: back to ODA
            rho = start
        mode = "oda"
    # final: idempotent rho consistent with its own Fock matrix
    F = _effective_fock(model, rho, kind)
    rho_f, gaps, orbs = _aufbau(F, N, kind, nelec)
    Ff = _effective_fock(model, rho_f, kind)
    res = float(np.linalg.norm(Ff @ rho_f - rho_f @ Ff))
    return dict(E=model.energy(rho_f), rho=rho_f, residual=res, converged=res < CONVERGED,
                iterations=it, homo_lumo_gaps=[float(g) for g in gaps], orbitals=orbs)


def _orbital_split(rho, N, kind, nelec):
    """Occupied / virtual orbitals of each block of an idempotent rho."""
    out = []
    for m, n in _blocks(N, kind, nelec):
        w, C = np.linalg.eigh(rho[np.ix_(m, m)])
        out.append((m, C[:, ::-1][:, :n], C[:, ::-1][:, n:]))
    return out


def _orbital_gradient(model, kind, split):
    """dE/d(Re Z, Im Z) for rho -> e^K rho e^-K, K = C_v Z C_o^dag - h.c. in each block."""
    N = model.N
    rho = np.zeros((2 * N, 2 * N), complex)
    for m, Co, _ in split:
        rho[np.ix_(m, m)] = Co @ Co.conj().T
    F = _effective_fock(model, rho, kind)
    g = []
    for m, Co, Cv in split:
        Fov = Co.conj().T @ F[np.ix_(m, m)] @ Cv
        g += [2 * Fov.T.real.ravel(), -2 * Fov.T.imag.ravel()]
    return np.concatenate(g), rho


def _rotate(split, z):
    out, k = [], 0
    for m, Co, Cv in split:
        nv, no = Cv.shape[1], Co.shape[1]
        Z = z[k:k + nv * no].reshape(nv, no) + 1j * z[k + nv * no:k + 2 * nv * no].reshape(nv, no)
        k += 2 * nv * no
        Kg = Cv @ Z @ Co.conj().T
        U = expm(Kg - Kg.conj().T)
        out.append((m, U @ Co, U @ Cv))
    return out


def newton_polish(model, kind, nelec, rho, tol=1e-10, maxit=60, eps=1e-5):
    """Second-order polish of an SCF solution (UHF or GHF): Newton steps on the orbital
    rotation, Hessian-vector products by finite differences of the exact gradient,
    solved with conjugate gradients, with a backtracking line search on the energy.
    For flat directions where damping and DIIS crawl."""
    from scipy.sparse.linalg import LinearOperator, cg
    N = model.N
    split = _orbital_split(rho, N, kind, nelec)
    E = model.energy(rho)
    for it in range(1, maxit + 1):
        g, r = _orbital_gradient(model, kind, split)
        F = _effective_fock(model, r, kind)
        if np.linalg.norm(F @ r - r @ F) < tol:
            break
        hv = LinearOperator((len(g), len(g)), matvec=lambda v: (
            _orbital_gradient(model, kind, _rotate(split, eps * v))[0]
            - _orbital_gradient(model, kind, _rotate(split, -eps * v))[0]) / (2 * eps), dtype=float)
        step, _ = cg(hv, -g, maxiter=200, rtol=1e-6)
        if g @ step >= 0:                                 # not a descent direction
            step = -g
        a = 1.0
        while a > 1e-6:
            trial = _rotate(split, a * step)
            r_t = np.zeros_like(r)
            for m, Co, _ in trial:
                r_t[np.ix_(m, m)] = Co @ Co.conj().T
            E_t = model.energy(r_t)
            if E_t <= E + 1e-14 * max(1.0, abs(E)):
                split, E = trial, E_t
                break
            a /= 2
        else:
            break
    rho = np.zeros((2 * N, 2 * N), complex)
    for m, Co, _ in split:
        rho[np.ix_(m, m)] = Co @ Co.conj().T
    return rho


def _random_rho(N, kind, nelec, rng):
    def haar(n):
        z = (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))) / np.sqrt(2)
        q, r = np.linalg.qr(z)
        return q * (np.diag(r) / np.abs(np.diag(r)))
    rho = np.zeros((2 * N, 2 * N), complex)
    if kind == "R":
        U = haar(N)[:, :nelec[0]]
        rho[:N, :N] = rho[N:, N:] = U @ U.conj().T
        return rho
    for m, n in _blocks(N, kind, nelec):
        U = haar(len(m))[:, :n]
        rho[np.ix_(m, m)] = U @ U.conj().T
    return rho


def _product_rho(N, kind, nelec):
    """Strong-coupling start: odd sites first (they carry the background), then even."""
    order = [n for n in range(N) if n % 2] + [n for n in range(N) if n % 2 == 0]
    occ = np.zeros(2 * N)
    if kind == "G":
        modes = [lat.mode(n, f, N) for n in order for f in (0, 1)]
        occ[modes[:nelec]] = 1
    else:
        for f, n in enumerate(nelec):
            occ[[lat.mode(k, f, N) for k in order[:n]]] = 1
    return np.diag(occ).astype(complex)


def hartree_fock(model, kind, nelec, n_random=8, seed=0, seeds=(), tol=1e-10, maxiter=2000, n_polish=2):
    """Lowest SCF solution over the starts; `seeds` are extra starting 1-RDMs.

    Starts that do not converge by `scf` are polished with `newton_polish`, the
    `n_polish` lowest of them (UHF and GHF).

    Returns the best run plus a record of every start (energy, converged, label).
    """
    N = model.N
    rng = np.random.default_rng(seed)
    hop = Model(N, model.x, model.K, nu=model.nu, interacting=False).h
    free, _, _ = _aufbau(hop.astype(complex), N, kind, nelec)
    starts = [("non-interacting", free), ("product", _product_rho(N, kind, nelec))]
    starts += [(f"random{i}", _random_rho(N, kind, nelec, rng)) for i in range(n_random)]
    starts += [(f"seed{i}", np.asarray(r, complex)) for i, r in enumerate(seeds)]
    runs = []
    for label, r0 in starts:
        out = scf(model, kind, nelec, r0, tol=tol, maxiter=maxiter)
        out["start"] = label
        runs.append(out)
    # second-order polish of the n_polish lowest starts that did not converge
    todo = sorted((i for i, r in enumerate(runs) if not r["converged"]), key=lambda i: runs[i]["E"])[:n_polish]
    for i in todo if kind != "R" else ():
        out = runs[i]
        pol = scf(model, kind, nelec, newton_polish(model, kind, nelec, out["rho"], tol=tol), tol=tol, maxiter=50)
        if pol["E"] <= out["E"] + 1e-12 * max(1.0, abs(out["E"])):
            pol["iterations"] += out["iterations"]
            pol["start"] = out["start"]
            out = pol
        out["polished"] = True
        runs[i] = out
    ok = [r for r in runs if r["converged"]] or runs
    best = min(ok, key=lambda r: r["E"])
    best = dict(best)
    best["starts"] = [dict(start=r["start"], E=r["E"], converged=r["converged"], residual=r["residual"],
                           iterations=r["iterations"], polished=r.get("polished", False)) for r in runs]
    best["n_converged"] = sum(r["converged"] for r in runs)
    random_ok = [r["E"] for r in runs if r["converged"] and not r["start"].startswith("seed")]
    best["E_best_unseeded"] = min(random_ok) if random_ok else None
    return best


def flavor_numbers(rho, N):
    d = np.real(np.diag(rho))
    return float(d[:N].sum()), float(d[N:].sum())


def entropy(rho, N, cut=None):
    """Von Neumann entropy (nats) of sites 0..cut-1 (both flavors) of a Slater determinant,
    from the eigenvalues of its correlation matrix restricted to those modes; cut = floor(N/2)."""
    cut = N // 2 if cut is None else cut
    m = [lat.mode(n, f, N) for f in (0, 1) for n in range(cut)]
    v = np.clip(np.linalg.eigvalsh(rho[np.ix_(m, m)]), 0, 1)
    v = v[(v > 1e-15) & (v < 1 - 1e-15)]
    return float(-np.sum(v * np.log(v) + (1 - v) * np.log(1 - v)))


def hopping_energy(rho, N, x):
    """<-x sum (c^dag c + h.c.)>: the kinetic part of E; E minus this (and minus the chemical
    term) is the electric-term expectation, Hartree + exchange + background terms."""
    hop = Model(N, x, nu=(0.0, 0.0), interacting=False).h
    return float(np.real(np.trace(hop @ rho)))


def flavor_spin(rho, N):
    """<S_x>, <S_y>, <S_z> of the flavor SU(2): S_+ = sum_n c^dag_{n,0} c_{n,1}, S_z = (N_0 - N_1)/2."""
    sp_ = sum(rho[lat.mode(n, 1, N), lat.mode(n, 0, N)] for n in range(N))      # <c^dag_{n0} c_{n1}>
    n0, n1 = flavor_numbers(rho, N)
    return float(sp_.real), float(sp_.imag), (n0 - n1) / 2
