"""
Phase 6 analysis: K_c with confidence intervals from a run directory of ibm_plan_a.py / ibm_plan_b.py.  Hardware and
dry-run outputs are read by the same code.  No network access.

Estimators: schwinger/estimators.py, as in Phase 5.
  Plan B  readout mitigation off / on (tensored inversion with the run's own calibration), folding ZNE off / on, postselection
          none / total / full.  95% CI: bootstrap over the shots of every data and calibration circuit.
  Plan A  exponential ZNE of <z>, <even>, <odd>, <N0> over the noise factors; no postselection.  95% CI: parametric bootstrap,
          normal errors with the reported standard errors, treated as independent between observables and noise factors.  The
          same estimate without ZNE is reported too, and K_c from the service's own extrapolated values.
The CIs cover statistical error only, not the error of the extrapolation model.
Checks: a Pauli term reported as exactly 0 +/- 0, or summed observables that disagree with their terms, mark the run invalid
(v1's Estimator runs failed in this way); calibration and data must finish on the same UTC day; mirror-circuit return probability.

Run:  python scripts/ibm_analyze.py RUN_ID [RUN_ID ...]
Output: results/v2/ibm/<run_id>/analysis.json
"""
import json
import os
import sys

import numpy as np

import ibm_common as ic
import schwinger.estimators as est
import schwinger.noisesim as ns
from schwinger.results_io import V2_DIR, save_v2
from phase5_analysis import mitigate_batch

B, SEED = 1000, 20270101


def probs(row):
    n = len(next(iter(row["counts"])))
    p = np.zeros(2 ** n)
    for k, v in row["counts"].items():
        p[int(k, 2)] += v
    return p / p.sum()


def marginals(row):
    """P(1) of each clbit."""
    bits = np.array([[int(c) for c in reversed(k)] for k in row["counts"]])
    w = np.array(list(row["counts"].values()), float)
    return w @ bits / w.sum()


def readout(man, counts, rng):
    """{physical qubit: (B + 1, 2) array of P(1|0), P(0|1)}: observed first, then binomial resamples."""
    q = next(c for c in man["sampler_circuits"] if c["name"] == "cal0")["measured_qubits"]
    S = counts["cal0"]["shots"]
    obs = np.stack([marginals(counts["cal0"]), 1 - marginals(counts["cal1"])], 1)
    boot = np.concatenate([obs[None], rng.binomial(S, obs, (B,) + obs.shape) / S])
    return {p: boot[:, i] for i, p in enumerate(q)}


def reference(N, x):
    with open(os.path.join(V2_DIR, "phase2_kc.json"), encoding="utf-8") as f:
        r = next(r for r in json.load(f)["data"]["inner"] if r["N"] == N and r["x"] == x)
    return dict(K_c_exact=r["K_c_exact"], K_c_UHF=r["K_c_UHF"])


def result(K, ref, **info):
    ci = [float(np.nanpercentile(K[1:], q)) for q in (2.5, 97.5)]
    ex = ref["K_c_exact"]
    return dict(info, K_c=float(K[0]), ci95=ci, boot_std=float(np.nanstd(K[1:])), rel_error=float(K[0] / ex - 1),
                rel_ci95=[c / ex - 1 for c in ci], exact_in_ci=bool(ci[0] <= ex <= ci[1]))


def plan_b(man, counts, rng):
    ro = readout(man, counts, rng)
    x, data = man["x"], [c for c in man["sampler_circuits"] if c["kind"] == "data"]
    rows = []
    for N in sorted({c["N"] for c in data}):
        ref, tab, dist, sector = reference(N, x), ns.tables(N, x), {}, {}
        for c in (c for c in data if c["N"] == N):
            p = est.bootstrap(probs(counts[c["name"]]), counts[c["name"]]["shots"], rng, B)
            cal = np.stack([ro[q] for q in c["measured_qubits"]], 1)
            k = (c["role"], c["basis"], c["alpha"])
            dist[k + (0,)], dist[k + (1,)] = p, mitigate_batch(p, cal)
            sector[c["role"]] = c["sector"]
        alphas = sorted({c["alpha"] for c in data})
        for RO in (0, 1):
            for ps in est.POSTSEL:
                raw, asym = {}, {}
                for r in "AB":
                    m = ns.masks(N, sector[r])[ps]
                    raw[r] = [est.raw_components({b: dist[r, b, al, RO] for b in ns.BASES}, tab, m) for al in alphas]
                    asym[r] = est.mixed_raw(tab, m)
                kept = {f"kept_{r}": float(raw[r][0]["w_z"][0]) for r in "AB"}
                rows.append(result(est.kc(*[est.from_raw(raw[r][0]) for r in "AB"], x), ref, N=N, RO=RO, ZNE="none", postsel=ps, **kept))
                z = {r: est.zne(alphas, raw[r], asym[r]) for r in "AB"}
                rows.append(result(est.kc(*[est.from_raw(z[r][0]) for r in "AB"], x), ref, N=N, RO=RO, ZNE="fold", postsel=ps, **kept,
                                   linear_fallbacks=int(z["A"][2] + z["B"][2])))
    return rows, []


def plan_a(man, res, rng):
    x, f = man["x"], res["noise_factors"]
    by, info = {p["name"]: p for p in res["pubs"]}, {p["name"]: p for p in man["estimator_pubs"]}
    rows, problems = [], []
    for N in sorted({p["N"] for p in info.values()}):
        P, ref = ic.pauli_pieces(N, x), reference(N, x)
        _, labels = ic.observables(N, x)
        const = {k: P[k][1] for k in ic.PIECES}
        at, server = {}, {}
        for r in "AB":
            d = by[f"N{N}_{r}"]
            ev, sd = np.array(d["evs_noise_factors"]), np.array(d["stds_noise_factors"])
            dead = [l for i, l in enumerate(labels) if np.any((ev[4 + i] == 0) & (sd[4 + i] == 0))]
            if dead:
                problems.append(f"N{N}_{r}: exactly 0 +/- 0 for {dead}")
            for i, k in enumerate(ic.PIECES):
                s = sum(c * ev[4 + labels.index(l)] for l, c in zip(P[k][0].paulis.to_labels(), P[k][0].coeffs.real))
                if np.any(np.abs(s - ev[i]) > 5 * sd[i] + 1e-9):
                    problems.append(f"N{N}_{r}: '{k}' disagrees with the sum of its Pauli terms")
            draw = np.concatenate([ev[None, :4], ev[:4] + sd[:4] * rng.standard_normal((B, 4, len(f)))])          # (B+1, piece, factor)
            at[r] = [{k: const[k] + draw[:, i, j] for i, k in enumerate(ic.PIECES)} for j in range(len(f))]
            server[r] = {k: const[k] + d["evs"][i] for i, k in enumerate(ic.PIECES)}
        rows.append(result(est.kc(at["A"][0], at["B"][0], x), ref, N=N, RO=1, ZNE="none", postsel="none"))
        z = {r: est.zne(f, at[r], const) for r in "AB"}
        rows.append(result(est.kc(z["A"][0], z["B"][0], x), ref, N=N, RO=1, ZNE="pea", postsel="none", linear_fallbacks=int(z["A"][2] + z["B"][2]),
                           K_c_service_extrapolation=float(est.kc(server["A"], server["B"], x))))
    return rows, problems


def analyze(run_id):
    run_dir = os.path.join(ic.IBM_DIR, run_id)
    man = ic.read_json(run_dir, "manifest.json")
    if man["status"] != "complete":
        raise SystemExit(f"{run_id}: status is {man['status']}, not complete")
    counts = {c["name"]: c for c in ic.read_json(run_dir, "sampler_counts.json")["circuits"]}
    rng = np.random.default_rng(SEED)
    rows, problems = plan_a(man, ic.read_json(run_dir, "estimator_results.json"), rng) if man["plan"] == "A" else plan_b(man, counts, rng)
    days = {str(j["finished"])[:10] for j in man["jobs"]}
    if len(days) != 1:
        problems.append(f"calibration and data finished on different UTC days: {sorted(days)}")
    ro = readout(man, counts, rng)
    mirrors = []
    for c in (c for c in man["sampler_circuits"] if c["kind"] == "mirror"):
        p = probs(counts[c["name"]])
        q = ns.mitigate_readout(p, np.array([ro[k][0] for k in c["measured_qubits"]]))
        mirrors.append(dict(name=c["name"], cz=c["cz"], p_all_zero=float(p[0]), p_all_zero_readout_mitigated=float(q[0])))
    Ns = sorted({r["N"] for r in rows})
    out = dict(run_id=run_id, plan=man["plan"], mode=man["mode"], backend=man["backend"], x=man["x"], valid=not problems, problems=problems,
               K_c=rows, references={str(N): reference(N, man["x"]) for N in Ns}, mirrors=mirrors,
               readout={str(q): dict(p1_given_0=float(v[0, 0]), p0_given_1=float(v[0, 1])) for q, v in ro.items()})
    path = save_v2(f"ibm/{run_id}/analysis", __file__, dict(run_id=run_id, bootstrap=B), out, seeds=dict(bootstrap=SEED),
                   uncertainty="95% bootstrap intervals, statistical error only")
    tag = "SIMULATED (dry run)" if man["mode"] == "dry-run" else "HARDWARE"
    print(f"\n{run_id}: {tag}, {man['backend']}, x = {man['x']:g}, {'valid' if not problems else 'INVALID: ' + '; '.join(problems)}")
    for m in mirrors:
        print(f"  {m['name']}: P(all zero) = {m['p_all_zero']:.3f}, {m['p_all_zero_readout_mitigated']:.3f} after readout mitigation ({m['cz']} cz)")
    for N in Ns:
        v = reference(N, man["x"])
        print(f"  N = {N}: exact K_c {v['K_c_exact']:.4f}, UHF {v['K_c_UHF']:.4f} ({100 * (v['K_c_UHF'] / v['K_c_exact'] - 1):+.3f}%)")
    for r in rows:
        print(f"  N={r['N']} RO={r['RO']} ZNE={r['ZNE']:<4} postsel={r['postsel']:<5} K_c = {r['K_c']:.4f} [{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}]"
              f"  {100 * r['rel_error']:+.2f}%")
    return path, out


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    for rid in sys.argv[1:]:
        analyze(rid)
