"""
DMRG for the two-flavor Schwinger chain (TeNPy), with N_0 and N_1 conserved.

The MPO is written mode by mode, ordered (n=0,f=0), (n=0,f=1), (n=1,f=0), ..., and
the two modes of each lattice site are then grouped, so one MPS site is one staggered
site (d = 4).  Optimizing the d = 2 chain directly is not safe: a two-site update then
never contains a hop, and at N = 30, x = 32 it stalled 1.3e-5 above the d = 4 energy
while consecutive bond dimensions agreed to 2e-7.  For that reason every run also
records the energy variance, an error measure that does not rely on comparing runs:
E - E_0 <= var / (E_1 - E) for a state whose energy is below the next level E_1 of the
same sector.

MPO.  With one flavor's charge q_j = n_j - (1 - (-1)^n)/2 on mode j, the electric
term is a sum over links of squared running charges,

    sum_{l=0}^{N-2} (sum_{j on sites <= l} q_j)^2
        = sum_j w_j q_j^2 + 2 sum_{i<j} w_j q_i q_j ,     w_j = N - 1 - site(j),

because q_i q_j appears on every link to the right of max(i, j).  The weight of a
pair depends only on its right end, so one automaton state ("some q_i so far") is
enough.  With two hopping terms per flavor the MPO bond dimension is at most 7 for
any N, and the long-range coupling is exact (nothing is fitted or truncated).
"""
import os
import pickle
import time
import warnings

import numpy as np
import tenpy.linalg.np_conserved as npc
from tenpy.algorithms import dmrg
from tenpy.models.lattice import Chain
from tenpy.models.model import MPOModel
from tenpy.networks.mpo import MPO
from tenpy.networks.mps import MPS
from tenpy.networks.site import Site

import schwinger.lattice as lat

warnings.filterwarnings("ignore", message="unit_cell_width")


def mode_sites(N):
    """MPS sites (n, f) with charges (N_0, N_1); states 'empty', 'full'."""
    chinfo = npc.ChargeInfo([1, 1], ["N0", "N1"])
    ops = dict(N=np.diag([0.0, 1.0]), JW=np.diag([1.0, -1.0]),
               C=np.array([[0.0, 1.0], [0.0, 0.0]]), Cd=np.array([[0.0, 0.0], [1.0, 0.0]]))
    pair = [Site(npc.LegCharge.from_qflat(chinfo, [[0, 0], q]), ["empty", "full"],
                 sort_charge=False, **ops) for q in ([1, 0], [0, 1])]
    return pair * N


def _prune(grids, start, done):
    """Keep only automaton states reachable from `start` and able to reach `done`
    (hops cannot begin on the last site or end on the first)."""
    M, D = len(grids), len(grids[0])
    fwd, bwd = [{start}], [{done}]
    for g in grids:
        fwd.append({c for r in fwd[-1] for c in range(D) if g[r][c] is not None})
    for g in reversed(grids):
        bwd.append({r for r in range(D) if any(g[r][c] is not None for c in bwd[-1])})
    keep = [sorted(a & b) for a, b in zip(fwd, reversed(bwd))]
    return [[[grids[j][r][c] for c in keep[j + 1]] for r in keep[j]] for j in range(M)]


def build_mpo(N, x, K=0.0):
    sites = mode_sites(N)
    nu = lat.nu_of(K, x)
    grids = []
    for n, b in enumerate(lat.background(N) / lat.F):  # background per flavor: 0 or 1
        w = float(N - 1 - n)                           # links to the right of site n
        for f in (0, 1):
            q = [("N", 1.0), ("Id", -b)]
            # rows/columns: start, c0^dag, c0, c1^dag, c1, running charge, done
            g = [[None] * 7 for _ in range(7)]
            own, other = 1 + 2 * f, 3 - 2 * f
            g[0][0] = g[5][5] = g[6][6] = "Id"
            g[0][own], g[0][own + 1] = "Cd JW", "C JW"
            g[own][6] = [("C", -x)]
            g[own + 1][6] = [("Cd", x)]                # c_i c^dag_j = -c^dag_j c_i
            g[other][other] = g[other + 1][other + 1] = "JW"
            g[0][5] = q
            g[5][6] = [(op, 2.0 * w * c) for op, c in q]
            g[0][6] = [("N", w * (1.0 - 2.0 * b) + nu[f]), ("Id", w * b * b)]
            grids.append(g)
    grids = _prune(grids, start=0, done=6)
    return sites, MPO.from_grids(sites, grids, bc="finite", IdL=0, IdR=-1)


def product_state(N, sector):
    """Strong-coupling vacuum (odd sites full), with flavor-1 fermions turned into
    flavor-0 ones near the middle to reach `sector`."""
    flip = sector[0] - lat.neutral_filling(N) // 2
    assert sum(sector) == lat.neutral_filling(N) and flip >= 0
    occ = np.array([[n % 2, n % 2] for n in range(N)])
    odd = sorted(range(1, N, 2), key=lambda n: abs(n - N / 2))
    for n in odd[:flip]:                               # full,empty -> flavor 0 on both
        occ[n, 1], occ[n - 1, 0] = 0, 1
    return ["full" if o else "empty" for o in occ.ravel()]


def ground_state(N, x, sector, K=0.0, chis=(64, 128, 256, 512, 1024, 2048), tol=5e-9, seed=0,
                 checkpoint=None):
    """Two-site DMRG with increasing bond dimension; returns the per-chi records.

    Stops when two consecutive bond dimensions agree to `tol` in energy.  With
    `checkpoint` (a path) the state is saved after every bond dimension and a later call
    continues from it, possibly with more entries in `chis`.
    """
    np.random.seed(seed)
    sites, H = build_mpo(N, x, K)
    psi, records = MPS.from_product_state(sites, product_state(N, sector), bc="finite"), []
    H.group_sites(2)
    psi.group_sites(2)
    cell = H.sites[0]                                  # all grouped sites are identical;
    for s in H.sites + psi.sites:                      # TeNPy wants one shared object
        s.leg.test_equal(cell.leg)
    H.sites = psi.sites = [cell] * N
    if checkpoint and os.path.exists(checkpoint):
        with open(checkpoint, "rb") as f:
            records, psi = pickle.load(f)
        psi.sites = [cell] * N
    model = MPOModel(Chain(N, cell, bc="open", bc_MPS="finite"), H)

    def done():
        return len(records) > 1 and abs(records[-1]["E"] - records[-2]["E"]) < tol

    for chi in chis:
        if done() or (records and chi <= records[-1]["chi_max"]):
            continue
        t = time.time()
        mix = 6 if chi <= 256 else 2                   # sweeps with the mixer on
        eng = dmrg.TwoSiteDMRGEngine(psi, model, dict(
            trunc_params=dict(chi_max=chi, svd_min=1e-10), combine=True,
            mixer=True, mixer_params=dict(amplitude=1e-5, decay=2.0, disable_after=mix),
            max_sweeps=30, min_sweeps=mix + 2, N_sweeps_check=1, max_E_err=1e-12, max_S_err=1e-6,
            norm_tol=None, lanczos_params=dict(N_min=2, N_max=20, P_tol=1e-14, E_tol=1e-13)))
        E, psi = eng.run()
        records.append(dict(
            chi_max=chi, chi=int(max(psi.chi)), E=float(E), variance=float(np.real(H.variance(psi))),
            max_trunc_err=float(eng.sweep_stats["max_trunc_err"][-1]),
            sweeps=int(eng.sweep_stats["sweep"][-1]),
            entropy_nats=float(psi.entanglement_entropy()[N // 2 - 1]), seconds=round(time.time() - t, 1)))
        if checkpoint:
            with open(checkpoint + ".tmp", "wb") as f:
                pickle.dump((records, psi), f)
            os.replace(checkpoint + ".tmp", checkpoint)
    return records
