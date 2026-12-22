"""
Phase 1 per-point validation table, built only from results/v2/phase1_*.json.

For every DMRG point (N, x): energy, variance, variance bound, energy change between the
two largest bond dimensions, and the difference from exact diagonalization where it exists.

Variance bound (Temple's inequality): if E = <H> lies below the first excited energy E1 of
the same symmetry sector, then  E - var/(E1 - E) <= E0 <= E.
E1 is taken as the DMRG flavor-triplet energy, see E1_NOTE.

A point that misses any target at its largest bond dimension also gets E extrapolated
linearly in the variance (least squares over the last three bond dimensions, or two if
there are only two) with error |E_extrap - E_last|.  `dmrg_error` is that error for such
points and max(|dE(chi)|, |var/(E1 - E)|) for the others.

Run in the v2 environment, after phase1_ed.py and phase1_dmrg.py:
    python scripts/phase1_report.py
Output: results/v2/phase1_validation.json, results/v2/phase1_validation.md
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from schwinger.results_io import V2_DIR, save_v2

CHI_TARGET, ED_TARGET, VAR_TARGET = 1e-8, 1e-9, 1e-8
FLAGS = {"CHI": f"|dE| between the two largest chi >= {CHI_TARGET:.0e}",
         "ED": f"|E - E_ED| >= {ED_TARGET:.0e}",
         "VAR": f"|var/(E1 - E)| >= {VAR_TARGET:.0e} (a tiny negative variance is rounding)",
         "OUTSIDE": "E_ED lies outside [E - var/(E1 - E), E] by more than the ED target"}

E1_NOTE = ("E1 in var/(E1 - E) is the flavor-triplet energy. At K = 0 the Hamiltonian has flavor SU(2) symmetry, so the "
           "m = 0 member of the triplet lies in the central sector (M/2, M/2) and the triplet energy is an excited level "
           "of that sector. That it is the first excitation there is verified by ED at every N computed up to 14 and is "
           "an assumption above N = 14: a lower flavor singlet would make E1 - E smaller and the bound larger.")


def extrapolate(records, n=3):
    """E at zero variance from a straight-line fit E(var) over the last n bond dimensions."""
    last = records[-n:]
    v, E = (np.array([c[k] for c in last]) for k in ("variance", "E"))
    shift = np.polyfit(v / v.max(), E - E[-1], 1)[1]        # scaled and shifted for conditioning
    return dict(E_extrap=float(E[-1] + shift), error=float(abs(shift)), chis=[c["chi_max"] for c in last],
                well_behaved=bool(np.all(np.diff(v) < 0) and np.all(np.diff(E) < 0) and shift <= 0))


def check(r):
    """One validated row from one phase1_dmrg.json row."""
    chi1, chi2 = (c["chi_max"] for c in r["records_singlet"][-2:])
    gap = r["E_triplet"] - r["E0"]
    bound = r["variance"] / gap if gap > 0 else float("inf")
    d = r["E_minus_ED"]
    flags = []
    if abs(r["dE_last_two_chi"]) >= CHI_TARGET:
        flags.append("CHI")
    if d is not None and abs(d) >= ED_TARGET:
        flags.append("ED")
    if abs(bound) >= VAR_TARGET:
        flags.append("VAR")
    if d is not None and not -ED_TARGET <= d <= max(bound, 0) + ED_TARGET:
        flags.append("OUTSIDE")
    ext = extrapolate(r["records_singlet"]) if flags else None
    error = ext["error"] if ext else max(abs(r["dE_last_two_chi"]), abs(bound))
    return dict(N=r["N"], x=r["x"], Lg=r["Lg"], m_over_g=r["m_over_g"], E=r["E0"], variance=r["variance"],
                E1_minus_E=gap, variance_bound=bound, chi_pair=[chi1, chi2], dE_last_two_chi=r["dE_last_two_chi"],
                E_minus_ED=d, gap_minus_ED=r["gap_minus_ED"], dE_last_two_chi_triplet=r["dE_last_two_chi_triplet"],
                entropy_nats=r["entropy_nats"], misses=flags, extrapolation=ext, dmrg_error=error)


def table(rows):
    head = ["x", "m/g", "N", "Lg", "E", "var", "E1-E", "var/(E1-E)", "chi pair", "dE(chi)", "E-E_ED", "miss", "E extrap", "DMRG error"]
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        ed = "-" if r["E_minus_ED"] is None else f"{r['E_minus_ED']:.1e}"
        e = r["extrapolation"]
        ext = "-" if e is None else f"{e['E_extrap']:.9f}" + ("" if e["well_behaved"] else " (not monotone)")
        out.append(f"| {r['x']} | {r['m_over_g']:.4f} | {r['N']} | {r['Lg']:.2f} | {r['E']:.9f} | {r['variance']:.1e} | "
                   f"{r['E1_minus_E']:.5f} | {r['variance_bound']:.1e} | {r['chi_pair'][0]}/{r['chi_pair'][1]} | "
                   f"{r['dE_last_two_chi']:.1e} | {ed} | {' '.join(r['misses'])} | {ext} | {r['dmrg_error']:.1e} |")
    return out


def summary(rows):
    out = []
    for f, text in FLAGS.items():
        n = len([r for r in rows if r["E_minus_ED"] is not None]) if f in ("ED", "OUTSIDE") else len(rows)
        bad = [(r["N"], r["x"]) for r in rows if f in r["misses"]]
        out.append(f"- {f}: {len(bad)} of {n} points ({text})" + (f": (N, x) = {bad}" if bad else ""))
    return out


def main():
    with open(os.path.join(V2_DIR, "phase1_dmrg.json"), encoding="utf-8") as f:
        src = json.load(f)
    with open(os.path.join(V2_DIR, "phase1_ed.json"), encoding="utf-8") as f:
        ed = json.load(f)["data"]
    rows = [check(r) for r in src["data"]]
    not_triplet = [(r["N"], r["x"]) for r in ed if not r["gap_is_flavor_triplet"]]
    text = ["# Phase 1: DMRG validation, K = 0", ""] + table(rows) + ["", "Misses:"] + summary(rows) + [
        "", E1_NOTE, "", f"ED points whose first excitation is not the flavor triplet: {not_triplet or 'none'}"]
    save_v2("phase1_validation", __file__,
            dict(chi_target=CHI_TARGET, ed_target=ED_TARGET, variance_bound_target=VAR_TARGET, flags=FLAGS, E1_note=E1_NOTE,
                 source="results/v2/phase1_dmrg.json", source_code_sha256=src["meta"]["code_sha256"]),
            rows, seeds=src["meta"]["seeds"],
            uncertainty="none statistical: variance_bound is Temple's bound on E - E0 with E1 = flavor-triplet energy; points with "
                        "a miss carry a linear-in-variance extrapolation with error |E_extrap - E_last|")
    with open(os.path.join(V2_DIR, "phase1_validation.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(text) + "\n")
    print("\n".join(text))


if __name__ == "__main__":
    main()
