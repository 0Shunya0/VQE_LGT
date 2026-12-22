"""
Phase 2 analysis from results/v2/phase1_*.json and phase2_hf.json (no new simulation
except the slope check, which builds small sector Hamiltonians).

(4) HF error map: (E_UHF - E_exact)/|E_exact| and the correlation energy per site
    e_c = (E_exact - E_UHF)/N for every Phase 1 (N, x), with E_exact from ED for N <= 14
    and DMRG above.  Finite-N extrapolation per x: least-squares fit
    e_c(N) = e_inf + a/N + b/N^2 to even N >= N_min, reported for N_min = 8, 12, 16, 20;
    quoted value N_min = 12 with (i) the fit standard error and (ii) the largest shift
    over the other N_min as a systematic error.  Usability of each DMRG point:
    dmrg_error <= 1% of (E_UHF - E_DMRG).
    Also per point: half-system entropy of the UHF determinant against the exact one
    (same cut, left floor(N/2) sites), the fidelity |<UHF|GS>|^2 and -ln F / N for
    N <= 14, and the correlation energy as a fraction of the UHF electric-term
    expectation, (E_exact - E_UHF) / <V>_UHF with <V>_UHF = E_UHF - <hopping>_UHF
    (Hartree + exchange + background terms; K = 0, so no chemical term).
(5) Inner crossing K_c = (E_(M/2+1, M/2-1) - E_(M/2, M/2)) / s with the slope s per unit
    N_0 derived from the Hamiltonian (dW/dK restricted to a sector is s N_0).
    Exact from ED (N <= 14) and DMRG (above; error bar from the triplet run's last-chi
    energy change plus the singlet's dmrg_error, over s); UHF from the fixed-sector HF
    energies.  Outer crossings for N <= 6 at x = 16: lower envelope of the sector lines,
    exact (phase1_ksweep) against UHF.

Run:  python scripts/phase2_analysis.py
Output: results/v2/phase2_hf_error.json, results/v2/phase2_kc.json
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import schwinger.lattice as lat
from schwinger.results_io import V2_DIR, save_v2

N_MINS, N_MIN_QUOTED, USABLE_FRACTION = (8, 12, 16, 20), 12, 0.01


def load(name):
    with open(os.path.join(V2_DIR, name + ".json"), encoding="utf-8") as f:
        return json.load(f)


def derived_slope(x):
    """Slope per unit N_0 of the sector energy, read off the Hamiltonian: W(K=1) - W(K=0)."""
    vals = []
    for N, s in ((3, (1, 1)), (3, (2, 0)), (4, (3, 1)), (4, (2, 2))):
        D = (lat.build_H_sector(N, x, s, K=1.0) - lat.build_H_sector(N, x, s, K=0.0)).toarray()
        assert np.abs(D - np.diag(np.diag(D))).max() == 0
        assert np.ptp(np.diag(D)) < 1e-12
        vals.append(np.diag(D)[0] / s[0])
    assert np.ptp(vals) < 1e-12
    return float(vals[0])


def envelope(lines, slope):
    """Crossings of the lower envelope of E_s(K) = e_s + slope * N0_s * K, K from -inf to +inf.

    lines: {(N0, N1): e_s}.  Returns [(K, sector_below, sector_above)]."""
    secs = sorted(lines, key=lambda s: (-s[0], lines[s]))
    cur, K, out = secs[0], -np.inf, []
    while True:
        best = None
        for s in lines:
            if s[0] >= cur[0]:
                continue
            Kx = (lines[s] - lines[cur]) / (slope * (cur[0] - s[0]))
            if Kx > K - 1e-12 and (best is None or Kx < best[0] - 1e-12 or (abs(Kx - best[0]) <= 1e-12 and s[0] < best[1][0])):
                best = (Kx, s)
        if best is None:
            return out
        out.append((float(best[0]), list(cur), list(best[1])))
        K, cur = best


def fit(Ns, ec):
    A = np.vstack([np.ones_like(Ns), 1 / Ns, 1 / Ns ** 2]).T
    coef, res, rank, _ = np.linalg.lstsq(A, ec, rcond=None)
    dof = len(Ns) - 3
    s2 = float(res[0]) / dof if dof > 0 and len(res) else 0.0
    cov = s2 * np.linalg.inv(A.T @ A)
    return float(coef[0]), float(np.sqrt(cov[0, 0])), [float(c) for c in coef], dof


def main():
    ed = {(r["N"], r["x"]): r for r in load("phase1_ed")["data"]}
    dm = {(r["N"], r["x"]): r for r in load("phase1_dmrg")["data"]}
    val = {(r["N"], r["x"]): r for r in load("phase1_validation")["data"]}
    hf2 = load("phase2_hf")["data"]
    hf = {(r["N"], r["x"]): r for r in hf2["points"]}
    fid = {(r["N"], r["x"]): r for r in hf2["fidelity"]}
    ks = {r["N"]: r for r in load("phase1_ksweep")["data"]}
    xs = sorted({x for _, x in hf})

    # (4) HF error map --------------------------------------------------------------------
    rows = []
    for (N, x), h in sorted(hf.items(), key=lambda t: (t[0][1], t[0][0])):
        src = "ED" if (N, x) in ed else "DMRG"
        E_ex = ed[N, x]["E0"] if src == "ED" else dm[N, x]["E0"]
        c = h["central"]
        E_u, E_g, E_r = h["E_UHF_min"], h["GHF"]["E"], h["RHF"]["E"]
        row = dict(N=N, x=x, Lg=N / np.sqrt(x), m_over_g=lat.m_over_g(x), exact_source=src, E_exact=E_ex,
                   E_UHF=E_u, E_GHF=E_g, E_RHF=E_r, UHF_sector=h["UHF_lowest_sector"],
                   rel_err_UHF=(E_u - E_ex) / abs(E_ex), rel_err_GHF=(E_g - E_ex) / abs(E_ex),
                   e_corr_per_site=(E_ex - E_u) / N, hf_converged=h["UHF"][f"{c[0]},{c[1]}"]["converged"])
        S_ex = ed[N, x]["entropy_nats"] if src == "ED" else dm[N, x]["entropy_nats"]
        S_hf = h["UHF_central"]["entropy_nats"]
        V = h["UHF_central"]["electric_energy"]
        row.update(S_UHF=S_hf, S_exact=S_ex, S_ratio=S_hf / S_ex, electric_energy_UHF=V,
                   e_corr_fraction_of_electric=(E_ex - E_u) / V)
        if (N, x) in fid:
            row.update(fidelity=fid[N, x]["fidelity"], minus_log_F_per_site=fid[N, x]["minus_log_F_per_site"],
                       fidelity_E_UHF_check=fid[N, x]["E_UHF"] - E_u)
        if (N, x) in dm:
            err = val[N, x]["dmrg_error"]
            row.update(dmrg_error=err, E_UHF_minus_E_DMRG=E_u - dm[N, x]["E0"],
                       dmrg_error_fraction=err / (E_u - dm[N, x]["E0"]),
                       dmrg_usable=bool(err <= USABLE_FRACTION * (E_u - dm[N, x]["E0"])))
        rows.append(row)
    extrap = []
    for x in xs:
        ev = sorted((r["N"], r["e_corr_per_site"]) for r in rows if r["x"] == x and r["N"] % 2 == 0)
        fits = {}
        for nmin in N_MINS:
            sel = np.array([(n, e) for n, e in ev if n >= nmin])
            e0, se, coef, dof = fit(sel[:, 0].astype(float), sel[:, 1])
            fits[nmin] = dict(e_inf=e0, fit_stderr=se, coef=coef, dof=dof, Ns=[int(n) for n in sel[:, 0]])
        q = fits[N_MIN_QUOTED]
        syst = max(abs(f["e_inf"] - q["e_inf"]) for f in fits.values())
        extrap.append(dict(x=x, m_over_g=lat.m_over_g(x), e_corr_inf=q["e_inf"], fit_stderr=q["fit_stderr"],
                           systematic=syst, N_min_quoted=N_MIN_QUOTED, fits={str(k): v for k, v in fits.items()},
                           e_corr_N60=next(r["e_corr_per_site"] for r in rows if r["x"] == x and r["N"] == 60),
                           rel_err_N60=next(r["rel_err_UHF"] for r in rows if r["x"] == x and r["N"] == 60)))
    save_v2("phase2_hf_error", __file__,
            dict(N_mins=N_MINS, N_min_quoted=N_MIN_QUOTED, fit="e_c(N) = e_inf + a/N + b/N^2, even N",
                 usable_fraction=USABLE_FRACTION, E_HF="UHF, lowest neutral flavor sector"),
            dict(points=rows, extrapolation=extrap), seeds=None,
            uncertainty="fit_stderr: least-squares standard error of e_inf (residual variance scaled); "
                        "systematic: largest change of e_inf over N_min in N_mins")

    # (5) K_c --------------------------------------------------------------------------------
    slopes = {x: derived_slope(x) for x in xs}
    kc = []
    for (N, x), h in sorted(hf.items(), key=lambda t: (t[0][1], t[0][0])):
        M = lat.neutral_filling(N)
        a, b = M // 2 + 1, M // 2 - 1
        if b < 0:
            continue
        s = slopes[x]
        if (N, x) in ed:
            e = ed[N, x]
            gap, gap_err, src = e["sector_energies"][f"{a},{b}"] - e["E0"], e["residual"], "ED"
        else:
            d = dm[N, x]
            gap, src = d["E_triplet"] - d["E0"], "DMRG"
            gap_err = abs(d["dE_last_two_chi_triplet"]) + val[N, x]["dmrg_error"]
        u = h["UHF"].get(f"{a},{b}")
        gap_u = u["E"] - h["UHF"][f"{M // 2},{M // 2}"]["E"]
        kc.append(dict(N=N, x=x, Lg=N / np.sqrt(x), m_over_g=lat.m_over_g(x), slope=s, source=src,
                       K_c_exact=gap / s, K_c_exact_err=gap_err / s, K_c_UHF=gap_u / s, ratio_UHF_exact=gap_u / gap,
                       UHF_sector_converged=u["converged"], UHF_sector_residual=u["residual"]))
    outer = []
    for N in range(2, 7):
        x = 16
        h = hf[N, x]
        lines = {}
        for k, u in h["UHF"].items():
            n0, n1 = map(int, k.split(","))
            lines[(n0, n1)] = lines[(n1, n0)] = u["E"]
        ex_lines = {tuple(map(int, k.split(","))): v for k, v in ks[N]["sector_offsets"].items()
                    if lat.q_tot(N, tuple(map(int, k.split(",")))) == 0}
        cr_ex, cr_u = envelope(ex_lines, slopes[x]), envelope(lines, slopes[x])
        ref = [(c["K"], c["sector_below"], c["sector_above"]) for c in ks[N]["crossings"]]
        assert len(ref) == len(cr_ex) and all(abs(p[0] - q[0]) < 1e-9 and list(p[1:]) == list(q[1:]) for p, q in zip(cr_ex, ref))
        outer.append(dict(N=N, x=x, exact=[dict(K=k, below=b_, above=a_) for k, b_, a_ in cr_ex],
                          UHF=[dict(K=k, below=b_, above=a_) for k, b_, a_ in cr_u]))
    save_v2("phase2_kc", __file__, dict(slopes_derived={str(x): s for x, s in slopes.items()},
                                         slope_formula="2 sqrt(x)"),
            dict(inner=kc, outer_x16=outer), seeds=None,
            uncertainty="K_c_exact_err: ED eigen-residual, or for DMRG the triplet's last-chi energy change plus "
                        "the singlet dmrg_error, divided by the slope")

    print("slopes:", {x: round(s, 12) for x, s in slopes.items()}, " 2 sqrt(x):", {x: 2 * np.sqrt(x) for x in xs})
    print("\n(4) extrapolated correlation energy per site (N_min = 12)")
    for e in extrap:
        print(f"  x={e['x']:>2} m/g={e['m_over_g']:.4f}  e_c(inf) = {e['e_corr_inf']:.6f} +- {e['fit_stderr']:.1e} (fit) "
              f"+- {e['systematic']:.1e} (N_min)   e_c(60) = {e['e_corr_N60']:.6f}  rel err N=60 {e['rel_err_N60']:.2e}")
    bad = [(r["N"], r["x"], round(r["dmrg_error_fraction"], 4)) for r in rows if "dmrg_usable" in r and not r["dmrg_usable"]]
    worst = max((r["dmrg_error_fraction"], r["N"], r["x"]) for r in rows if "dmrg_usable" in r)
    print(f"  DMRG usable: {sum(r.get('dmrg_usable', False) for r in rows)}/{sum('dmrg_usable' in r for r in rows)}; "
          f"not usable {bad}; worst fraction {worst}")
    print("\n(4b) entropy, fidelity, correlation fraction")
    for r in rows:
        f = f"F={r['fidelity']:.6f} -lnF/N={r['minus_log_F_per_site']:.2e}" if "fidelity" in r else ""
        print(f"  x={r['x']:>2} N={r['N']:>2} S_HF {r['S_UHF']:.4f} S_ex {r['S_exact']:.4f} ratio {r['S_ratio']:.4f}  "
              f"E_c/<V> {r['e_corr_fraction_of_electric']:.3e}  rel err {r['rel_err_UHF']:.2e} {f}")
    print("\n(5) K_c")
    for r in kc:
        print(f"  x={r['x']:>2} N={r['N']:>2} K_c exact {r['K_c_exact']:.6f} +- {r['K_c_exact_err']:.1e} ({r['source']})  "
              f"UHF {r['K_c_UHF']:.6f}  ratio {r['ratio_UHF_exact']:.4f}" + ("" if r["UHF_sector_converged"] else
                                                                              f"  UHF residual {r['UHF_sector_residual']:.1e}"))
    for o in outer:
        print(f"  N={o['N']} exact", [(round(c["K"], 4), tuple(c["below"]), tuple(c["above"])) for c in o["exact"]])
        print(f"      UHF  ", [(round(c["K"], 4), tuple(c["below"]), tuple(c["above"])) for c in o["UHF"]])


if __name__ == "__main__":
    main()
