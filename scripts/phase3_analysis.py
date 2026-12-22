"""
Phase 3 analysis, from results/v2/phase3_lucj.json, phase3_gates.json and phase2_kc.json
(no new simulation).

Per (N, x, pattern) and L = 0 (the UHF determinant) .. L_stop, per sector (central
(M/2, M/2), triplet (M/2+1, M/2-1)):
  rel_error      (E_L - E_exact) / |E_exact|      (absolute error where E_exact = 0)
  corr_fraction  (E_UHF - E_L) / (E_UHF - E_exact)
  fidelity       |<GS|psi_L>|^2,  entropy ratio S(psi_L) / S(GS)  (left floor(N/2) sites)
  spread         the screened energies of all starts minus the best: min / median / max,
                 and the number of starts that end within 1e-6 (relative) of the best
and the inner crossing
  K_c(L) = (E_L(triplet) - E_L(central)) / s,  s = 2 sqrt(x)  (phase2_kc's derived slope)
against K_c(exact) and K_c(UHF) = K_c(L = 0).  Each E_L is a variational upper bound with
known error dE >= 0, so K_c(L) - K_c(exact) = (dE_trip - dE_cent) / s lies in
[-dE_cent, dE_trip] / s; that interval is reported.
Thresholds: smallest L with |K_c(L)/K_c(exact) - 1| <= 1%, and smallest L with
corr_fraction >= 0.99 in both sectors (also per sector).
Costs from phase3_gates.json: parameters and CX (line, all-to-all, ladder) at each L.

Run:  python scripts/phase3_analysis.py
Output: results/v2/phase3_summary.json
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from schwinger.results_io import V2_DIR, save_v2

KC_TOL, CORR_TARGET, SAME_TOL = 0.01, 0.99, 1e-6


def load(name):
    with open(os.path.join(V2_DIR, name + ".json"), encoding="utf-8") as f:
        return json.load(f)


def key(s):
    return f"{s[0]},{s[1]}"


def spread(rec, E_best, E_ex):
    E = np.array([q["E"] for q in rec["screens"]])
    d = E - E_best
    scale = abs(E_ex) if abs(E_ex) > 1e-8 else 1.0
    return dict(n_starts=len(E), kinds=sorted({q["kind"] for q in rec["screens"]}),
                screened_minus_best_min=float(d.min()), screened_minus_best_median=float(np.median(d)),
                screened_minus_best_max=float(d.max()),
                n_screened_within_tol=int(np.sum(d <= SAME_TOL * scale)),
                rel_spread_of_screened=float(np.ptp(E) / scale),
                best_from=rec["from_kind"])


def main():
    lu = load("phase3_lucj")
    gates = {(r["N"], r["pattern"]): r for r in load("phase3_gates")["data"]}
    p2 = {(r["N"], float(r["x"])): r for r in load("phase2_kc")["data"]["inner"]}
    slopes = load("phase2_kc")["meta"]["parameters"]["slopes_derived"]
    tiers = lu["meta"]["parameters"]["tiers"]
    out, checks = [], []
    for ch in lu["data"]:
        N, x, pat = ch["N"], float(ch["x"]), ch["pattern"]
        c, t = tuple(ch["central"]), tuple(ch["triplet"])
        s = slopes[f"{x:g}"]
        assert abs(s - 2 * np.sqrt(x)) < 1e-12
        ex = ch["exact"]
        Kc_ex = (ex[key(t)]["E"] - ex[key(c)]["E"]) / s
        Kc_hf = (ex[key(t)]["E_UHF"] - ex[key(c)]["E_UHF"]) / s
        ref = p2[N, x]
        checks.append(dict(N=N, x=x, pattern=pat, Kc_exact_minus_phase2=Kc_ex - ref["K_c_exact"],
                           Kc_UHF_minus_phase2=Kc_hf - ref["K_c_UHF"]))
        g = gates[N, pat]
        gL = {q["L"]: q for q in g["points"]}
        rows = []
        # L = 0: the UHF determinant
        r0 = dict(L=0, n_params=0, K_c=Kc_hf, K_c_ratio=Kc_hf / Kc_ex, K_c_rel_error=Kc_hf / Kc_ex - 1)
        for nm, sec in (("central", c), ("triplet", t)):
            e = ex[key(sec)]
            r0[nm] = dict(E=e["E_UHF"], rel_error=None if abs(e["E"]) < 1e-8 else (e["E_UHF"] - e["E"]) / abs(e["E"]),
                          abs_error=e["E_UHF"] - e["E"], corr_fraction=0.0 if e["E_UHF"] - e["E"] > 1e-12 else None)
        r0["cx"] = {m: gL[0][m]["cx"] for m in ("all_to_all", "line", "ladder")} if 0 in gL else None
        rows.append(r0)
        for row in ch["rows"]:
            L = row["L"]
            rc, rt = row["sectors"][key(c)], row["sectors"][key(t)]
            Kc = (rt["E"] - rc["E"]) / s
            dEc, dEt = rc["abs_error"], rt["abs_error"]
            r = dict(L=L, n_params=rc["n_params"], K_c=Kc, K_c_ratio=Kc / Kc_ex, K_c_rel_error=Kc / Kc_ex - 1,
                     K_c_error_interval=[-dEc / s, dEt / s])
            for nm, rec in (("central", rc), ("triplet", rt)):
                r[nm] = dict(E=rec["E"], rel_error=rec["rel_error"], abs_error=rec["abs_error"],
                             corr_fraction=rec["corr_fraction"], fidelity=rec["fidelity"],
                             entropy=rec["entropy"], entropy_ratio=rec["entropy_ratio"],
                             nit_total=rec["nit_total"], grad_norm=rec["grad_norm"],
                             converged=bool(rec["success"]), hit_iteration_cap=rec["nit_total"] >= tiers[str(N)]["cap"],
                             spread=spread(rec, rec["E"], ex[key(sec)]["E"]))
            r["cx"] = {m: gL[L][m]["cx"] for m in ("all_to_all", "line", "ladder")} if L in gL else None
            r["cx_depth_line"] = gL[L]["line"]["cx_depth"] if L in gL else None
            rows.append(r)

        def first(pred):
            return next((r["L"] for r in rows if pred(r)), None)

        def corr_ok(r, nm):
            f = r[nm]["corr_fraction"]
            return f is None or f >= CORR_TARGET            # None: UHF already exact in this sector
        out.append(dict(N=N, x=x, pattern=pat, central=list(c), triplet=list(t), slope=s,
                        K_c_exact=Kc_ex, K_c_UHF=Kc_hf, K_c_UHF_rel_error=Kc_hf / Kc_ex - 1,
                        L_stop=ch["rows"][-1]["L"], stop_reason=ch["stop_reason"],
                        L_max_tier=tiers[str(N)]["L_max"],
                        L_Kc_1pct=first(lambda r: abs(r["K_c_rel_error"]) <= KC_TOL),
                        L_corr99_both=first(lambda r: corr_ok(r, "central") and corr_ok(r, "triplet")),
                        L_corr99_central=first(lambda r: corr_ok(r, "central")),
                        L_corr99_triplet=first(lambda r: corr_ok(r, "triplet")),
                        n_params_per_layer=ch["n_params_per_layer"], n_params_final_rotation=ch["n_params_final_rotation"],
                        cx_per_layer=g["cx_per_layer"], rows=rows))
    worst = max(max(abs(c["Kc_exact_minus_phase2"]), abs(c["Kc_UHF_minus_phase2"])) for c in checks)
    if worst > 1e-8:
        raise RuntimeError(f"K_c disagrees with phase2_kc.json by {worst}")
    gate_rows = []
    for (N, p), g in sorted(gates.items()):
        P = {q["L"]: q for q in g["points"]}
        gate_rows.append(dict(N=N, pattern=p, n_params_per_layer=g["n_params_per_layer"],
                              cx_UHF_prep={m: P[0][m]["cx"] for m in ("all_to_all", "line", "ladder")},
                              cx_L1={m: P[1][m]["cx"] for m in ("all_to_all", "line", "ladder")},
                              cx_per_layer_L1_to_L2={m: P[2][m]["cx"] - P[1][m]["cx"] for m in ("all_to_all", "line", "ladder")} if 2 in P else None,
                              cx_per_layer_all=g["cx_per_layer"],
                              swap_free_line=P[1].get("swap_free_line"), swap_free_ladder=P[1].get("swap_free_ladder"),
                              statevector_overlap_min=min((P[L][m]["overlap_with_lucj_state"] for L in P if L > 0
                                                           for m in ("all_to_all", "line", "ladder")
                                                           if "overlap_with_lucj_state" in P[L][m]), default=None)))
    save_v2("phase3_summary", __file__,
            dict(kc_tolerance=KC_TOL, corr_target=CORR_TARGET, same_minimum_tol=SAME_TOL,
                 sources=["phase3_lucj.json", "phase3_gates.json", "phase2_kc.json"]),
            dict(chains=out, gates=gate_rows, phase2_consistency=dict(worst_abs_difference=worst, rows=checks)),
            seeds=None,
            uncertainty="derived from deterministic optimizations: K_c(L) error interval from the known "
                        "variational energy errors; restart spread from the screened starts")
    # console table: the headline numbers
    print(f"{'N':>3} {'x':>4} {'pat':>5} {'Kc_ex':>8} {'UHF%':>7}  K_c(L) % error L=1..   | L(1%) L(99%) stop")
    for r in out:
        errs = " ".join(f"{100 * q['K_c_rel_error']:+.2f}" for q in r["rows"][1:7])
        print(f"{r['N']:>3} {r['x']:>4g} {r['pattern']:>5} {r['K_c_exact']:8.5f} {100 * r['K_c_UHF_rel_error']:+7.2f}  {errs:<40} |"
              f" {r['L_Kc_1pct']} {r['L_corr99_both']} {r['stop_reason']}@{r['L_stop']}")


if __name__ == "__main__":
    main()
