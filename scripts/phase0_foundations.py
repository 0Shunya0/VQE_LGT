"""
Phase 0 tables: model verification (Table I), exact ground states at K=0 (Table II),
global minima over all charge sectors at N=2, and neutral-sector dimensions.

Run from the repository root:  python scripts/phase0_foundations.py
Output: results/v2/phase0_foundations.json.  Everything is exact dense
diagonalization or direct counting: no random numbers and no statistical error.
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import schwinger.core as core
import schwinger.lattice as lat
from schwinger.results_io import save_v2

X = 16.0
DEG_TOL = 1e-8

# Published values: Melzer et al., arXiv:2504.20824, results table (row "W exact").
MELZER_EXACT = {-14.0: -223.0, 0.0: -30.7, 10.0: 1.0}


def sector_energies(N, K, sectors):
    return {s: float(lat.lowest(lat.build_H_sector(N, X, s, K), 1)[0][0]) for s in sectors}


def minimum(energies):
    """(E, list of degenerate sectors)"""
    E = min(energies.values())
    return E, [list(s) for s in energies if energies[s] - E < DEG_TOL]


def table1():
    rows = []
    for K, published in MELZER_EXACT.items():
        E, sec = minimum(sector_energies(2, K, lat.neutral_sectors(2)))
        Eg, secg = minimum(sector_energies(2, K, lat.all_sectors(2)))
        rows.append(dict(N=2, K=K, E0_neutral=E, sectors_neutral=sec, E0_published=published,
                         diff_from_published=E - published, E_global=Eg, sectors_global=secg,
                         Q_global=[lat.q_tot(2, s) for s in secg], gap_to_global=E - Eg))
    return rows


def table2():
    rows = []
    for N in range(2, 7):
        levels = []
        for s in lat.neutral_sectors(N):
            w, v = lat.lowest(lat.build_H_sector(N, X, s), 3)
            levels += [(float(e), s, v[:, i]) for i, e in enumerate(w)]
        levels.sort(key=lambda t: t[0])
        E0, s0, psi = levels[0]
        excited = [e for e, _, _ in levels if e - E0 > DEG_TOL]
        E_glob, sec_glob = minimum(sector_energies(N, 0.0, lat.all_sectors(N)))
        rows.append(dict(
            N=N, K=0.0, Lg=N / np.sqrt(X), neutral_dim=lat.neutral_dim(N), E0=E0, E0_per_site=E0 / N,
            sectors=[list(s) for e, s, _ in levels if e - E0 < DEG_TOL],
            degeneracy=sum(e - E0 < DEG_TOL for e, _, _ in levels),
            gap_neutral=excited[0] - E0,
            entropy_nats=lat.spatial_entropy(psi, N, s0), entropy_cut_sites=N // 2,
            E_global=E_glob, sectors_global=sec_glob,
            v1_E0=core.ground_state(X, 0.0, N)[0], v1_dim=core.sector_dim(N),
            v1_Q_tot=N - lat.neutral_filling(N), v1_entropy_nats=core.REF_S[N]))
    return rows


def dimensions():
    rows = []
    for N in range(2, 13):
        counted = int(np.count_nonzero(lat.q_tot_diag(N) == 0))
        rows.append(dict(N=N, filling=lat.neutral_filling(N), counted=counted, formula=lat.neutral_dim(N),
                         half_filling_dim=core.sector_dim(N),
                         sectors={f"{a},{b}": lat.sector_dim(N, (a, b)) for a, b in lat.neutral_sectors(N)}))
    return rows


def main():
    t1, t2, dims = table1(), table2(), dimensions()
    assert all(r["counted"] == r["formula"] for r in dims)
    path = save_v2("phase0_foundations", __file__, dict(x=X, F=2, mass=0.0),
                   dict(table1=t1, table2=t2, neutral_dimensions=dims), seeds=None,
                   uncertainty="none: exact dense diagonalization / counting")

    print("Table I (N=2, x=16)")
    print(f"{'K':>6} {'E0 neutral':>12} {'(N0,N1)':>9} {'Melzer':>8} {'diff':>8} {'global min':>12} {'sector':>8} {'Q':>3} {'gap':>8}")
    for r in t1:
        print(f"{r['K']:>6.0f} {r['E0_neutral']:>12.4f} {str(r['sectors_neutral'][0]):>9} {r['E0_published']:>8.1f} "
              f"{r['diff_from_published']:>8.4f} {r['E_global']:>12.4f} {str(r['sectors_global'][0]):>8} "
              f"{r['Q_global'][0]:>+3d} {r['gap_to_global']:>8.4f}")
    print("\nTable II (K=0, x=16)")
    print(f"{'N':>2} {'Lg':>5} {'dim':>5} {'E0':>12} {'E0/N':>10} {'gap':>8} {'S':>7} {'deg':>3} {'sectors':<18} | {'v1 E0':>10} {'v1 dim':>6} {'v1 Q':>4} {'v1 S':>6}")
    for r in t2:
        print(f"{r['N']:>2} {r['Lg']:>5.2f} {r['neutral_dim']:>5} {r['E0']:>12.6f} {r['E0_per_site']:>10.4f} {r['gap_neutral']:>8.4f} "
              f"{r['entropy_nats']:>7.4f} {r['degeneracy']:>3} {str(r['sectors']):<18} | {r['v1_E0']:>10.4f} {r['v1_dim']:>6} {r['v1_Q_tot']:>+4d} {r['v1_entropy_nats']:>6.3f}")
    print("\nNeutral-sector dimensions (counted over all 4^N states)")
    for r in dims:
        print(f"{r['N']:>2}  filling {r['filling']:>2}  dim {r['counted']:>8}  (v1 half filling {r['half_filling_dim']:>8})  largest sector "
              f"{max(r['sectors'], key=r['sectors'].get)}: {max(r['sectors'].values())}")
    print(f"\nSaved {os.path.relpath(path, ROOT)}")


if __name__ == "__main__":
    main()
