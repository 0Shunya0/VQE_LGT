"""
Phase 1 exact diagonalization.

(a) K = 0, N = 2..12 (and N = 14, matrix-free), x in {1,2,4,8,16,32}: E0, gap, sector
    labels, half-system entropy, Lg and the continuum mass m/g.
(b) K sweeps for N = 2..6 at x = 16 with level crossings in closed form.

Run in the v2 environment:  python scripts/phase1_ed.py [--workers 6] [--nmax 14]
Output: results/v2/phase1_ed.json, results/v2/phase1_ksweep.json
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "2")
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import schwinger.lattice as lat
from schwinger.results_io import cached, save_v2

XS = (1, 2, 4, 8, 16, 32)
DEG_TOL = 1e-7
K_GRID = np.round(np.arange(-16, 16 + 1e-9, 0.05), 10)
UNCERTAINTY = ("none statistical: exact diagonalization. `residual` is ||H v - E v|| for the "
               "ground vector; the eigenvalue error is at most residual (and ~residual^2/gap)")


def point(args):
    """One (N, x) at K = 0.  W is flavor symmetric there, so N_0 >= N_1 suffices."""
    N, x = args
    t = time.time()
    M = lat.neutral_filling(N)
    levels, res, S = [], None, None
    sectors = [s for s in lat.neutral_sectors(N) if s[0] >= s[1]]
    if N > 12:                                         # largest sectors only
        sectors = [s for s in sectors if s[0] - s[1] <= 2]
    for s in sectors:
        H = lat.sector_operator(N, x, s)
        w, v = lat.lowest(H, 3 if s[0] == s[1] else 1)
        levels += [(float(e), s) for e in w]
        if s == (M // 2, M // 2):
            res = float(np.linalg.norm(H @ v[:, 0] - w[0] * v[:, 0]))
            S = lat.spatial_entropy(v[:, 0], N, s)
    levels.sort()
    E0, s0 = levels[0]
    central = [e for e, s in levels if s[0] == s[1]]
    E1 = min(e for e in central if e - E0 > DEG_TOL)
    triplet = min(e for e, s in levels if s[0] - s[1] == 2)
    return dict(N=N, x=x, K=0.0, Lg=N / np.sqrt(x), m_over_g=lat.m_over_g(x), E0=E0, E0_per_site=E0 / N,
                sector=list(s0), degeneracy=sum((1 if s[0] == s[1] else 2) for e, s in levels if e - E0 < DEG_TOL),
                gap=E1 - E0, E_flavor_triplet=triplet, gap_is_flavor_triplet=bool(abs(triplet - E1) < DEG_TOL),
                entropy_nats=S, entropy_cut_sites=N // 2, residual=res,
                sector_energies={f"{a},{b}": min(e for e, s in levels if s == (a, b)) for a, b in sectors},
                all_neutral_sectors_computed=N <= 12, seconds=round(time.time() - t, 1))


def cached_point(a):
    return cached("phase1_ed", __file__, f"N{a[0]}_x{a[1]}", lambda: point(a))


def ksweep(N, x=16):
    """E_{(N0,N1)}(K) = g_{(N0,N1)} + 2 sqrt(x) N0 K with K-independent eigenvectors, so
    everything follows from the K = 0 sector levels and crossings are exact."""
    slope = 2 * np.sqrt(x)
    g, g1, S = {}, {}, {}
    for s in lat.neutral_sectors(N):
        w, v = lat.lowest(lat.build_H_sector(N, x, s), 2)
        g[s], g1[s] = float(w[0]), (float(w[1]) if len(w) > 1 else np.inf)
        S[s] = lat.spatial_entropy(v[:, 0], N, s)
    secs = sorted(g, reverse=True)                     # large N0 first = small K first
    crossings, cur = [], secs[0]
    while cur != secs[-1]:
        K, nxt = min(((g[s] - g[cur]) / (slope * (cur[0] - s[0])), s) for s in secs if s[0] < cur[0])
        crossings.append(dict(K=K, sector_below=list(cur), sector_above=list(nxt),
                              slope_jump=-slope * (cur[0] - nxt[0])))
        cur = nxt
    rows = []
    for K in K_GRID:
        e = sorted([(g[s] + slope * s[0] * K, s, "ground") for s in secs]
                   + [(g1[s] + slope * s[0] * K, s, "excited") for s in secs])
        s = e[0][1]
        rows.append(dict(K=float(K), E0=e[0][0], sector=list(s), gap=e[1][0] - e[0][0], entropy_nats=S[s]))
    return dict(N=N, x=x, Lg=N / np.sqrt(x), m_over_g=lat.m_over_g(x), slope_per_N0=slope,
                depends_on_site_origin=bool(N % 2), crossings=crossings,
                sector_offsets={f"{a},{b}": g[a, b] for a, b in secs}, sweep=rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--nmax", type=int, default=14)
    a = ap.parse_args()
    Ns = [n for n in list(range(2, 13)) + [14] if n <= a.nmax]
    jobs = [(N, x) for N in reversed(Ns) for x in XS]
    small, big = [j for j in jobs if j[0] <= 12], [j for j in jobs if j[0] > 12]
    rows = []
    for batch, workers in ((small, a.workers), (big, min(a.workers, 2))):   # N=14: ~4 GB each
        if batch:
            with ProcessPoolExecutor(workers) as pool:
                rows += pool.map(cached_point, batch)
    rows.sort(key=lambda r: (r["x"], r["N"]))
    save_v2("phase1_ed", __file__, dict(xs=XS, Ns=Ns, K=0.0), rows, seeds=dict(lanczos_start=lat.EIGSH_SEED),
            uncertainty=UNCERTAINTY)
    sweeps = [ksweep(N) for N in range(2, 7)]
    save_v2("phase1_ksweep", __file__, dict(x=16, K_min=-16, K_max=16, dK=0.05), sweeps,
            seeds=None, uncertainty="none: exact dense diagonalization; crossings in closed form")

    for x in XS:
        print(f"\nx = {x}   m/g = {lat.m_over_g(x):.4f}")
        print(f"{'N':>3} {'Lg':>6} {'E0':>16} {'E0/N':>11} {'gap':>9} {'tripl':>5} {'S':>7} {'sector':>8} {'deg':>3} {'resid':>8} {'s':>6}")
        for r in (r for r in rows if r["x"] == x):
            print(f"{r['N']:>3} {r['Lg']:>6.2f} {r['E0']:>16.10f} {r['E0_per_site']:>11.6f} {r['gap']:>9.5f} {str(r['gap_is_flavor_triplet'])[0]:>5} "
                  f"{r['entropy_nats']:>7.4f} {str(tuple(r['sector'])):>8} {r['degeneracy']:>3} {r['residual']:>8.1e} {r['seconds']:>6}")
    print("\nLevel crossings, x = 16")
    for s in sweeps:
        print(f"N={s['N']}" + (" (depends on site origin)" if s["depends_on_site_origin"] else "") + ": "
              + "; ".join(f"K={c['K']:+.4f} {tuple(c['sector_below'])}->{tuple(c['sector_above'])}" for c in s["crossings"]))


if __name__ == "__main__":
    main()
