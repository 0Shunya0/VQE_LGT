"""
Phase 5b.1: K_c error of UHF against the predicted K_c error of noisy LUCJ, versus N.

  HF      |K_c(UHF) / K_c(exact) - 1|, phase2_kc.json, N = 2..60 (classical, no noise).
  LUCJ    e(N) = |ansatz error| + noise error, for N = 2..12:
          ansatz error  noiseless K_c(L) / K_c(exact) - 1 (phase3_summary local, phase5b_lucj heavyhex);
          noise error   min(1, a (p_eff n_CX)^b), n_CX = compiled CX count of the N-site circuit.
          Magnitudes are added, so an accidental cancellation of the two never counts as a crossing.
Noise law: a, b are fitted (least squares in logs) to the infinite-shot Phase 5 errors
rel_err_inf_vs_noiseless at N = 3, 4, L = 1, 2, x = 1, 16, both patterns, readout perfectly
mitigated, per (family, ZNE, postselection).  dep: p_eff = p.  thermal: p_eff = p + p0, with p0 (the
relaxation per CX) fitted per device.
Test: the law, fitted on N = 3, 4 only, is compared with exact simulations at N = 5, 6 (phase5b_holdout).  It gives the
scale of the error, not its value: the signed error passes through zero as N, L and the sector vary, which no function of
n_CX alone can follow.  The fit was not changed after this test.  The band was: it now spans the 5th to 95th percentiles of
observed / predicted, the wider of the fitted points and the held-out points on each side.
n_CX: ladder (square lattice) for local, heavy-hex map for heavyhex (phase3_gates, phase4_gates).
Window: the longest run of consecutive N (2..12) with e < HF error, for the central law and for both band edges; the noise
error can overtake HF again at larger N, so a window can end below 12.  `simulated`: the same comparison at the exactly
simulated points (N = 3..6, x = 1, 16), with no noise law.  Points where p_eff n_CX is outside the fitted range are flagged.
N > 12: no LUCJ optimum exists, so only a lower bound is given: the noise error alone, with n_CX from
a quadratic fit in N (N = 6..12), against the HF error.

Run:  python scripts/phase5b_crossover.py     (after phase5b_lucj.py, phase5b_holdout.py)
Output: results/v2/phase5b_crossover.json
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from schwinger.results_io import V2_DIR, save_v2

XS, LS, PATTERNS = (1.0, 2.0, 16.0), (1, 2), ("local", "heavyhex")
PS, ZNES, POSTSEL = (1e-3, 3e-3, 1e-2), ("none", "fold"), ("none", "full")
P0_GRID = np.concatenate([[0.0], np.geomspace(1e-5, 1e-2, 121)])
NS = tuple(range(2, 13))


def load(name):
    with open(os.path.join(V2_DIR, name + ".json"), encoding="utf-8") as f:
        return json.load(f)["data"]


def cx_counts():
    out = {}
    for g in load("phase3_gates"):
        if g["pattern"] == "local":
            out.update({("local", g["N"], q["L"]): q["ladder"]["cx"] for q in g["points"]})
    for r in load("phase4_gates")["lucj"]:
        if r["pattern"] == "heavyhex":
            out["heavyhex", r["N"], r["L"]] = r["heavy_hex"]["cx"]
    return out


def ansatz_errors():
    out = {}
    for c in load("phase3_summary")["chains"]:
        if c["pattern"] == "local":
            by = {r["L"]: r["K_c_rel_error"] for r in c["rows"]}
            for L in LS:                    # a chain stops once both sectors are within 1e-6: reuse its last L
                out["local", c["N"], float(c["x"]), L] = by.get(L, by[max(by)])
    for r in load("phase5b_lucj")["kc"]:
        out["heavyhex", r["N"], float(r["x"]), r["L"]] = r["rel_error"]
    return out


def linfit(n, p, e):
    X = np.vstack([np.ones(len(n)), np.log(n * p)]).T
    y = np.log(e)
    c, *_ = np.linalg.lstsq(X, y, rcond=None)
    return c, y - X @ c


def fit_law(rows, family):
    n, e = np.array([r["n"] for r in rows], float), np.array([abs(r["err"]) for r in rows])
    p, hh = np.array([r["p"] for r in rows]), np.array([r["pattern"] == "heavyhex" for r in rows])
    if family == "dep":
        p0 = dict(local=0.0, heavyhex=0.0)
        c, res = linfit(n, p, e)
    else:
        best = None
        for a in P0_GRID:
            for b in P0_GRID:
                c, res = linfit(n, p + np.where(hh, b, a), e)
                if best is None or res @ res < best[0]:
                    best = (res @ res, a, b, c, res)
        _, a, b, c, res = best
        p0 = dict(local=float(a), heavyhex=float(b))
    k = 2 if family == "dep" else 4
    z = n * (p + np.where(hh, p0["heavyhex"], p0["local"]))
    return dict(a=float(np.exp(c[0])), b=float(c[1]), p0=p0, sd_log=float(np.sqrt(res @ res / (len(n) - k))), n_points=len(n),
                range=[float(z.min()), float(z.max())], max_factor_miss=float(np.exp(np.abs(res).max())), fit_ratios=np.exp(res))


def law(f, n, p, pattern, factor=1.0):
    z = n * (p + f["p0"][pattern])
    return min(1.0, f["a"] * z ** f["b"] * factor), z


def window(Ns, below):
    """Longest run of consecutive tabulated N with below = True, as [first, last] (the later one if tied), or None."""
    best, start = None, None
    for i, b in enumerate(list(below) + [False]):
        if b and start is None:
            start = i
        if not b and start is not None:
            if best is None or i - start >= best[1] - best[0] + 1:
                best = (start, i - 1)
            start = None
    return None if best is None else [Ns[best[0]], Ns[best[1]]]


def main():
    cx, ans = cx_counts(), ansatz_errors()
    hf = {(r["N"], float(r["x"])): abs(r["ratio_UHF_exact"] - 1) for r in load("phase2_kc")["inner"]}
    p5 = [r for r in load("phase5_kc")["rows"] if r["RO"] == 1 and r["TW"] == 0 and r["DD"] == 0 and r["L"] >= 1]
    laws, hold = {}, []
    for fam in ("dep", "thermal"):
        for z in ZNES:
            for ps in POSTSEL:
                sel = [dict(n=cx[r["pattern"], r["N"], r["L"]], p=float(r["model"][len(fam):]), pattern=r["pattern"],
                            err=r["rel_err_inf_vs_noiseless"]) for r in p5
                       if r["model"].startswith(fam) and r["ZNE"] == z and r["postsel"] == ps]
                laws[fam, z, ps] = fit_law(sel, fam)
    H = load("phase5b_holdout")
    for r in H["rows"]:
        fam = "dep" if r["model"].startswith("dep") else "thermal"
        f = laws[fam, r["ZNE"], r["postsel"]]
        pr, z = law(f, r["cz_z"], float(r["model"][len(fam):]), r["pattern"])
        ob = abs(r["rel_err_vs_noiseless"])
        hold.append(dict({k: r[k] for k in ("N", "x", "pattern", "L", "model", "ZNE", "postsel", "cz_z")}, observed=ob,
                         observed_signed=r["rel_err_vs_noiseless"], predicted=pr, ratio=ob / pr, p_n=z,
                         in_fit_range=bool(f["range"][0] <= z <= f["range"][1]), in_fit_scatter=bool(abs(np.log(ob / pr)) <= 1.96 * f["sd_log"])))
    hsum = []
    for fam, z, ps in laws:
        q = [h for h in hold if h["model"].startswith(fam) and h["ZNE"] == z and h["postsel"] == ps]
        lr = np.log([h["ratio"] for h in q])
        hsum.append(dict(family=fam, ZNE=z, postsel=ps, n=len(q), median_ratio=float(np.exp(np.median(lr))),
                         min_ratio=float(np.exp(lr.min())), max_ratio=float(np.exp(lr.max())), fraction_in_fit_scatter=float(np.mean([h["in_fit_scatter"] for h in q]))))
        f = laws[fam, z, ps]
        q5 = [np.percentile(v, [5, 95]) for v in (f.pop("fit_ratios"), np.exp(lr))]
        f["band"] = [float(min(v[0] for v in q5)), float(max(v[1] for v in q5))]
    simulated = [dict(N=r["N"], x=r["x"], pattern=r["pattern"], L=r["L"], model=r["model"], ZNE=r["ZNE"], postsel=r["postsel"], noise_signed=e)
                 for rows, key in ((p5, "rel_err_inf_vs_noiseless"), (H["rows"], "rel_err_vs_noiseless")) for r in rows for e in [r[key]]
                 if r["model"].startswith(("dep", "thermal"))]
    for r in simulated:
        r["ansatz_error"], r["hf_error"] = abs(ans[r["pattern"], r["N"], r["x"], r["L"]]), hf[r["N"], r["x"]]
        r["total"] = r["ansatz_error"] + abs(r["noise_signed"])
        r["below_hf"] = bool(r["total"] < r["hf_error"])
    curves = []
    for (fam, z, ps), f in laws.items():
        for p in PS:
            for pat in PATTERNS:
                for L in LS:
                    qn = np.arange(6, 13)
                    quad = np.polyfit(qn, [cx[pat, n, L] for n in qn], 2)
                    for x in XS:
                        pts = []
                        for N in NS:
                            n = cx[pat, N, L]
                            mid, zz = law(f, n, p, pat)
                            e_a = abs(ans[pat, N, x, L])
                            pts.append(dict(N=N, n_cx=n, p_n=zz, ansatz_error=e_a, noise_error=mid, total=e_a + mid,
                                            total_lo=e_a + law(f, n, p, pat, f["band"][0])[0], total_hi=e_a + law(f, n, p, pat, f["band"][1])[0],
                                            hf_error=hf[N, x], in_fit_range=bool(f["range"][0] <= zz <= f["range"][1])))
                        far = [dict(N=N, n_cx_fit=float(np.polyval(quad, N)), noise_only=law(f, np.polyval(quad, N), p, pat)[0], hf_error=h)
                               for (N, xx), h in sorted(hf.items()) if xx == x and N > 12]
                        q = dict(family=fam, p=p, ZNE=z, postsel=ps, pattern=pat, L=L, x=x, points=pts, beyond_12_noise_only=far)
                        for k, nm in (("total", "window"), ("total_lo", "window_optimistic"), ("total_hi", "window_pessimistic")):
                            q[nm] = window(NS, [t[k] < t["hf_error"] for t in pts])
                        q["N_below"] = [t["N"] for t in pts if t["total"] < t["hf_error"]]
                        q["N_gt12_noise_only_below_hf"] = [t["N"] for t in far if t["noise_only"] < t["hf_error"]]
                        # largest p_eff at which the N = 12 point would still beat HF (null: ansatz error alone is too large)
                        t = pts[-1]
                        gap = t["hf_error"] - t["ansatz_error"]
                        q["p_eff_needed_N12"] = None if gap <= 0 else float((gap / f["a"]) ** (1 / f["b"]) / t["n_cx"])
                        curves.append(q)
    save_v2("phase5b_crossover", __file__,
            dict(ps=list(PS), xs=list(XS), Ls=list(LS), stacks="readout perfectly mitigated; ZNE none or gate folding 1, 3, 5; "
                 "postselection none or full (N0, N1)", shots="infinite", noise_law="|dK_c/K_c| = min(1, a (p_eff n_CX)^b)",
                 total="|ansatz error| + noise error", sources=["phase2_kc", "phase3_summary", "phase3_gates", "phase4_gates",
                                                                "phase5_kc", "phase5b_lucj", "phase5b_holdout"]),
            dict(laws=[dict(family=k[0], ZNE=k[1], postsel=k[2], **v) for k, v in laws.items()], holdout=hold, holdout_summary=hsum, simulated=simulated,
                 holdout_skipped=H["skipped"], curves=curves,
                 hf=[dict(N=N, x=x, error=e) for (N, x), e in sorted(hf.items(), key=lambda t: (t[0][1], t[0][0])) if x in XS]),
            seeds=None, uncertainty="band: 5-95% range of observed / predicted, fitted (N = 3, 4) or held-out (N = 5, 6) points, whichever is "
                                    "wider; the noise law is untested above N = 6 and, for heavyhex, above N = 4")
    for k, f in laws.items():
        print(k, "a %.3f b %.2f band x%.2f..%.2f" % (f["a"], f["b"], *f["band"]))
    for h in hsum:
        print(h)
    print("family p ZNE postsel x pattern L: window (optimistic; pessimistic) | N > 12 where noise alone is below HF")
    for q in curves:
        print(q["family"], q["p"], q["ZNE"], q["postsel"], q["x"], q["pattern"], q["L"], ":", q["window"], "(", q["window_optimistic"], ";",
              q["window_pessimistic"], ") |", q["N_gt12_noise_only_below_hf"])


if __name__ == "__main__":
    main()
