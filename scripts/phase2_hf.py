"""
Phase 2, Hartree-Fock at three levels (schwinger/freefermion.py).

(a) K = 0, every (N, x) of Phase 1 (N = 2..12, 14, 16, 20, ..., 60; x = 1..32):
    UHF in the neutral flavor sectors with N_0 >= N_1 (the others follow by flavor
    symmetry): all of them for N <= 12; for N > 12 only the central sector (M/2, M/2)
    and the triplet sector (M/2+1, M/2-1), which is all K_c needs (`reduced_scan`).
    RHF in the central sector, GHF at the neutral total number.  For the central UHF
    determinant: half-system entanglement entropy (left floor(N/2) sites, both flavors,
    from the correlation matrix) and the electric-term expectation E - <hopping>.
(a') Fidelity |<UHF|GS>|^2 with the ED ground state (central sector) for N <= 14, every
    x; N = 14 runs with two workers (memory).
    Starts: non-interacting, product state, 8 random unitaries (4 for N > 14); the central UHF also
    starts from the RHF solution and GHF from the lowest UHF solution, and
    `E_best_unseeded` records what the unseeded starts alone reach.
(b) GHF on a K grid, N = 2..6, x = 16.  UHF needs no K grid: inside a flavor sector
    the chemical-potential term is the constant 2 sqrt(x) K N_0.

Run in the v2 environment:  python scripts/phase2_hf.py [--workers 16]
Output: results/v2/phase2_hf.json
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import schwinger.freefermion as ff
import schwinger.lattice as lat
from schwinger.results_io import cached, save_v2

XS = (1, 2, 4, 8, 16, 32)
NS = tuple(range(2, 13)) + (14, 16, 20, 24, 30, 40, 50, 60)
K_GRID = np.round(np.arange(-8, 8 + 1e-9, 0.1), 10)
N_RANDOM, N_RANDOM_LARGE, SEED, TOL = 8, 4, 20261218, 1e-10
HIER_TOL = 1e-9


def summary(out):
    rho, N = out["rho"], out["rho"].shape[0] // 2
    P0 = rho[:N, :N]
    return dict(E=out["E"], converged=out["converged"], residual=out["residual"], n_converged=out["n_converged"],
                n_starts=len(out["starts"]), E_best_unseeded=out["E_best_unseeded"],
                E_spread_converged=float(np.ptp([s["E"] for s in out["starts"] if s["converged"]] or [np.nan])),
                homo_lumo_gaps=out["homo_lumo_gaps"], N0=float(np.trace(P0).real), N1=float(np.trace(rho[N:, N:]).real),
                var_N0=float(np.trace(P0).real - np.sum(np.abs(P0) ** 2)),
                flavor_mixing=float(np.linalg.norm(rho[:N, N:])))


def point(job):
    N, x = job
    t = time.time()
    model = ff.Model(N, x)
    M = lat.neutral_filling(N)
    c = (M // 2, M // 2)
    nr = N_RANDOM if N <= 14 else N_RANDOM_LARGE
    R = ff.hartree_fock(model, "R", c, n_random=nr, seed=SEED, tol=TOL)
    uhf, rhos = {}, {}
    secs = [s for s in lat.neutral_sectors(N) if s[0] >= s[1]]
    if N > 12:
        secs = [s for s in secs if s[0] - s[1] <= 2]
    for s in secs:
        out = ff.hartree_fock(model, "U", s, n_random=nr, seed=SEED, tol=TOL,
                              seeds=[R["rho"]] if s == c else ())
        uhf[f"{s[0]},{s[1]}"], rhos[s] = summary(out), out["rho"]
    rc = rhos[c]
    hop = ff.hopping_energy(rc, N, x)
    central = dict(entropy_nats=ff.entropy(rc, N), hopping_energy=hop,
                   electric_energy=uhf[f"{c[0]},{c[1]}"]["E"] - hop)
    low = min(rhos, key=lambda s: uhf[f"{s[0]},{s[1]}"]["E"])
    G = ff.hartree_fock(model, "G", M, n_random=nr, seed=SEED, tol=TOL, seeds=[rhos[low]])
    E_uhf = uhf[f"{low[0]},{low[1]}"]["E"]
    return dict(N=N, x=x, K=0.0, M=M, central=list(c), n_random_starts=nr, reduced_scan=N > 12, RHF=summary(R), UHF=uhf,
                UHF_central=central, UHF_lowest_sector=list(low),
                E_UHF_min=E_uhf, GHF=summary(G),
                GHF_minus_UHF=G["E"] - E_uhf, UHF_minus_RHF=uhf[f"{c[0]},{c[1]}"]["E"] - R["E"],
                hierarchy_ok=bool(G["E"] <= E_uhf + HIER_TOL and uhf[f"{c[0]},{c[1]}"]["E"] <= R["E"] + HIER_TOL),
                seconds=round(time.time() - t, 1))


def ksweep(N, x=16.0):
    """GHF on K_GRID, seeded by the UHF solution of every neutral sector."""
    M = lat.neutral_filling(N)
    base = ff.Model(N, x)
    seeds = []
    for s in [s for s in lat.neutral_sectors(N) if s[0] >= s[1]]:
        r = ff.hartree_fock(base, "U", s, n_random=N_RANDOM, seed=SEED, tol=TOL)["rho"]
        seeds.append(r)
        if s[0] != s[1]:                                    # flavor mirror
            m = np.zeros_like(r)
            m[:N, :N], m[N:, N:] = r[N:, N:], r[:N, :N]
            seeds.append(m)
    rows = []
    for K in K_GRID:
        G = ff.hartree_fock(ff.Model(N, x, K), "G", M, n_random=N_RANDOM, seed=SEED, tol=TOL, seeds=seeds)
        rows.append(dict(K=float(K), **summary(G)))
    return dict(N=N, x=x, rows=rows)


def fidelity(N, x):
    """|<UHF|GS>|^2 in the central sector, UHF state built with ffsim (same layout as lattice)."""
    import ffsim
    M = lat.neutral_filling(N)
    c = (M // 2, M // 2)
    model = ff.Model(N, x)
    nr = N_RANDOM if N <= 14 else N_RANDOM_LARGE
    R = ff.hartree_fock(model, "R", c, n_random=nr, seed=SEED, tol=TOL)
    U = ff.hartree_fock(model, "U", c, n_random=nr, seed=SEED, tol=TOL, seeds=[R["rho"]])
    vec = ffsim.slater_determinant(N, (range(c[0]), range(c[1])), orbital_rotation=tuple(U["orbitals"]))
    H = lat.sector_operator(N, x, c) if N > 12 else lat.build_H_sector(N, x, c)
    w, v = lat.lowest(H, 1)
    F = float(abs(np.vdot(v[:, 0], vec)) ** 2)
    return dict(N=N, x=x, E_UHF=U["E"], E_GS=float(w[0]), fidelity=F, minus_log_F_per_site=float(-np.log(F) / N),
                uhf_vector_energy=float(np.vdot(vec, H @ vec).real))


def run(job):
    if job[0] == "fid":
        return cached("phase2_hf", __file__, f"fid_N{job[1]}_x{job[2]}", lambda: fidelity(job[1], job[2]))
    if job[0] == "point":
        return cached("phase2_hf", __file__, f"N{job[1]}_x{job[2]}", lambda: point(job[1:]))
    return cached("phase2_hf", __file__, f"ksweep_N{job[1]}", lambda: ksweep(job[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    jobs = sorted([("point", N, x) for N in NS for x in XS], key=lambda j: -j[1]) + [("ksweep", N) for N in range(2, 7)]
    t0 = time.time()
    jobs += [("fid", N, x) for N in NS if N <= 12 for x in XS]
    with ProcessPoolExecutor(a.workers) as pool:
        res = list(pool.map(run, jobs))
    big = [("fid", 14, x) for x in XS]
    with ProcessPoolExecutor(2) as pool:
        res += list(pool.map(run, big))
    jobs += big
    fids = sorted([r for j, r in zip(jobs, res) if j[0] == "fid"], key=lambda r: (r["x"], r["N"]))
    points = [r for j, r in zip(jobs, res) if j[0] == "point"]
    points.sort(key=lambda r: (r["x"], r["N"]))
    sweeps = [r for j, r in zip(jobs, res) if j[0] == "ksweep"]
    save_v2("phase2_hf", __file__,
            dict(xs=XS, Ns=NS, K_grid=[float(k) for k in K_GRID], n_random_starts=N_RANDOM,
                 n_random_starts_N_above_14=N_RANDOM_LARGE, scf_tol=TOL,
                 hierarchy_tolerance=HIER_TOL),
            dict(points=points, ghf_ksweep=sweeps, fidelity=fids), seeds=dict(numpy=SEED),
            uncertainty="none statistical: converged means ||[F, rho]|| < 1e-8 (freefermion.CONVERGED); lowest of all starts kept")
    bad = [(r["N"], r["x"]) for r in points if not r["hierarchy_ok"]]
    nconv = [(r["N"], r["x"]) for r in points if not (r["GHF"]["converged"] and r["RHF"]["converged"]
                                                      and all(u["converged"] for u in r["UHF"].values()))]
    print(f"{len(points)} points in {time.time() - t0:.0f}s; hierarchy violated at {bad}; not converged at {nconv}")
    print(f"{'x':>3} {'N':>3} {'E_GHF':>16} {'GHF-UHF':>10} {'UHF-RHF':>10} {'low':>7} {'mix':>8} {'unseeded G-best':>15}")
    for r in points:
        print(f"{r['x']:>3} {r['N']:>3} {r['GHF']['E']:>16.9f} {r['GHF_minus_UHF']:>10.2e} {r['UHF_minus_RHF']:>10.2e} "
              f"{str(tuple(r['UHF_lowest_sector'])):>7} {r['GHF']['flavor_mixing']:>8.2e} "
              f"{r['GHF']['E_best_unseeded'] - r['GHF']['E']:>15.2e}")


if __name__ == "__main__":
    main()
