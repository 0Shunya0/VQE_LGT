"""
Phase 5.3-5.5, 5.7: K_c from noisy sector energies, mitigation table, shot budget, QPU time.

Inputs: phase5_circuits.json, phase5_noise.json, phase5_distributions.npz, phase2_kc.json.
Cases: N in {3, 4} x x in {1, 16} x (pattern, L) in {local, heavyhex} x {0, 1, 2}.
For every case, noise model, mitigation combination and postselection level:
  readout  per-qubit asymmetric error applied to the exact distributions; 'RO' mitigation =
           tensored confusion-matrix inversion (M3-style, full distribution, so it composes with
           postselection) calibrated from |0..0> and |1..1> with the same shot count.  TREX is
           not used: it corrects Pauli expectation values, not postselected distributions.
  twirl    'TW' = exact Pauli twirl of the cz error channels (noisesim)
  dd       'DD' = X-X dynamical decoupling
  zne      'none', 'scale' (noise amplification alpha = 1, 3, 5) or 'fold' (cz folding
           1, 3, 5), exponential extrapolation per component (schwinger/estimators.py) with a
           delete-one jackknife
  postsel  none / total (N0 + N1 = neutral) / full (N0, N1) = sector
'dep' models: TW and DD are identical to the base model by construction and are not listed.
K_c errors are relative to the exact K_c (phase2_kc) and, separately, to the noiseless value
of the same circuits (ansatz error removed).  Statistics: S = 1e5 shots per circuit, 200
bootstrap resamples (shots and calibration), plus the infinite-shot value.

5.5: the best stack (lowest median |K_c error| at infinite shots over the realistic models,
x = 16, L >= 1) at S = 1e3..1e6, 200 independent repetitions each.
5.7: QPU seconds for the planned experiment from the measured rate of the v1 hardware jobs
(results/ibm_N3_L2_K0_sampler_counts.json: 13 s QPU for 5 circuits x 8192 shots on
ibm_marrakesh).

Run:  python scripts/phase5_analysis.py [--workers 16]
Output: results/v2/phase5_kc.json, phase5_shots.json, phase5_qpu.json
"""
import argparse
import itertools
import json
import zlib
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import schwinger.estimators as est
import schwinger.lattice as lat
import schwinger.noisesim as ns
from schwinger.results_io import V2_DIR, save_v2

SEED = 20261228
S_TABLE, B = 100_000, 200
SHOTS = (1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000)
R_SHOTS = 200
ALPHAS = (1, 3, 5)
DEP = ("dep0.001", "dep0.003", "dep0.01")
RELAX = ("thermal0.001", "thermal0.003", "thermal0.01", "device")
REALISTIC = ("device", "thermal0.003")
V1_QPU_S, V1_SHOTS, V1_CIRCUITS = 13.0, 5 * 8192, 5


def load(name):
    with open(os.path.join(V2_DIR, name + ".json"), encoding="utf-8") as f:
        return json.load(f)["data"]


@lru_cache(maxsize=1)
def context():
    circs = load("phase5_circuits")
    idx = load("phase5_noise")["index"]
    ro = {(r["tag"], r["basis"]): r["readout"] for r in idx}
    D = dict(np.load(os.path.join(V2_DIR, "phase5_distributions.npz")))
    kc = {(r["N"], float(r["x"])): r["K_c_exact"] for r in load("phase2_kc")["inner"]}
    by = {(c["N"], c["x"], c["pattern"], c["L"], c["role"]): c for c in circs["circuits"]}
    E = {}
    for e in circs["energies"]:
        E[e["N"], e["x"], e["pattern"], tuple(e["sector"]), e["L"]] = e["E"]
    return dict(D=D, ro=ro, kc=kc, by=by, E=E)


@lru_cache(maxsize=4)
def tables(N, x):
    return ns.tables(N, x)


def noiseless_kc(N, x, p, L):
    c = context()
    M = lat.neutral_filling(N)
    A_s, T_s = (M // 2, M // 2), (M // 2 + 1, M // 2 - 1)
    pat = "any" if L == 0 else p
    return (c["E"][N, x, pat, T_s, L] - c["E"][N, x, pat, A_s, L]) / (2 * np.sqrt(x))


def combos(model):
    zs = ("none", "scale", "fold")
    if model in DEP:
        return [dict(RO=ro, TW=0, DD=0, ZNE=z) for ro in (0, 1) for z in zs]
    out = []
    for ro, tw, dd in itertools.product((0, 1), repeat=3):
        for z in zs:
            if z == "fold" and (tw or dd):
                continue
            out.append(dict(RO=ro, TW=tw, DD=dd, ZNE=z))
    return out


def keys_for(combo):
    v = f"tw{combo['TW']}dd{combo['DD']}"
    if combo["ZNE"] == "none":
        return [f"{v}|a1"]
    if combo["ZNE"] == "scale":
        return [f"{v}|a{a}" for a in ALPHAS]
    return ["tw0dd0|a1", "fold|a3", "fold|a5"]


def mitigate_batch(p, ro_est):
    """Tensored readout inversion with per-replicate calibrations: p (R, dim), ro_est (R, n, 2)."""
    R, n = ro_est.shape[0], ro_est.shape[1]
    e01, e10 = ro_est[..., 0], ro_est[..., 1]
    det = (1 - e01) * (1 - e10) - e01 * e10
    inv = np.empty((R, n, 2, 2))
    inv[..., 0, 0], inv[..., 0, 1] = (1 - e10) / det, -e10 / det
    inv[..., 1, 0], inv[..., 1, 1] = -e01 / det, (1 - e01) / det
    t = p.reshape((R,) + (2,) * n)
    for i in range(n):
        ax = n - i
        t = np.moveaxis(t, ax, -1)
        t = np.einsum("b...j,bij->b...i", t, inv[:, i])
        t = np.moveaxis(t, -1, ax)
    return t.reshape(p.shape)


class Data:
    """Distributions of one case and model: exact, sampled (+bootstrap), RO-mitigated."""

    def __init__(self, N, x, p, L, model, shots, n_rep, seed, bootstrap=True):
        c = context()
        self.N, self.x, self.model = N, x, model
        self.tags = {r: c["by"][N, x, p, L, r]["tag"] for r in ("A", "B")}
        self.sector = {r: tuple(c["by"][N, x, p, L, r]["sector"]) for r in ("A", "B")}
        self.shots, self.n_rep, self.seed, self.boot = shots, n_rep, seed, bootstrap
        self._cache = {}

    def get(self, role, basis, key, ro_mit, sampled):
        ck = (role, basis, key, ro_mit, sampled)
        if ck in self._cache:
            return self._cache[ck]
        c = context()
        tag = self.tags[role]
        p = c["D"][f"{tag}|{basis}|{self.model}|{key}"]
        ro = np.array(c["ro"][tag, basis][self.model])
        q = ns.apply_readout(p, ro)
        if not sampled:
            out = p if ro_mit else q
        else:
            rng = np.random.default_rng([*self.seed, zlib.crc32(f'{tag}|{basis}|{key}'.encode())])
            if self.boot:
                obs = est.sample(q, self.shots, rng)
                s = est.bootstrap(obs, self.shots, rng, self.n_rep)
                cal = est.calibrate_readout(ro, self.shots, rng, self.n_rep)
            else:
                s = est.sample(q, self.shots, rng, self.n_rep)
                cal = rng.binomial(self.shots, np.broadcast_to(ro, (self.n_rep,) + ro.shape)) / self.shots
            out = mitigate_batch(s, cal) if ro_mit else s
        self._cache[ck] = out
        return out


def evaluate(data, combo, postsel, sampled):
    """K_c (array over replicates if sampled), jackknife se, kept fractions, linear fallbacks."""
    N, x = data.N, data.x
    tab = tables(N, x)
    keys = keys_for(combo)
    comps, jks, n_lin, kept = {}, {}, 0, {}
    for role in ("A", "B"):
        mask = ns.masks(N, data.sector[role])[postsel]
        raw = [est.raw_components({b: data.get(role, b, k, combo["RO"], sampled) for b in ns.BASES}, tab, mask)
               for k in keys]
        kept[role] = float(np.atleast_1d(raw[0]["w_z"])[0])
        if combo["ZNE"] == "none":
            comps[role] = est.from_raw(raw[0])
        else:
            r, jk, nl = est.zne(list(ALPHAS), raw, est.mixed_raw(tab, mask))
            comps[role], jks[role] = est.from_raw(r), [est.from_raw(j) for j in jk]
            n_lin += nl
    K = est.kc(comps["A"], comps["B"], x)
    se = None
    if jks:
        se = est.jackknife_se([est.kc(jks["A"][i], jks["B"][i], x) for i in range(len(ALPHAS))])
    return K, se, kept, n_lin, comps


def case_task(args):
    N, x, p, L, model = args
    c = context()
    K_ex = c["kc"][N, x]
    K_nl = noiseless_kc(N, x, p, L)
    seed = [SEED, N, int(4 * x), ("local", "heavyhex").index(p), L, (DEP + RELAX).index(model)]
    data = Data(N, x, p, L, model, S_TABLE, B, seed)
    rows = []
    for combo in combos(model):
        for ps in est.POSTSEL:
            Ki, sei, kept_i, nlin, comps = evaluate(data, combo, ps, False)
            Ks, _, kept_s, _, _ = evaluate(data, combo, ps, True)
            Ks = np.asarray(Ks)
            Ki = float(Ki)
            rows.append(dict(N=N, x=x, pattern=p, L=L, model=model, **combo, postsel=ps,
                             K_c_exact=K_ex, K_c_noiseless=K_nl, K_c_inf=Ki, rel_err_inf=(Ki - K_ex) / K_ex,
                             rel_err_inf_vs_noiseless=(Ki - K_nl) / K_nl,
                             K_c_obs=float(Ks[0]), rel_err_obs=float((Ks[0] - K_ex) / K_ex),
                             ci95=[float(np.nanpercentile(Ks[1:], 2.5)), float(np.nanpercentile(Ks[1:], 97.5))],
                             boot_std=float(np.nanstd(Ks[1:])), zne_jackknife_se=None if sei is None else float(sei),
                             zne_linear_fallbacks=nlin, kept_A=kept_i["A"], kept_B=kept_i["B"],
                             N0_A=float(comps["A"]["n0"]), N0_B=float(comps["B"]["n0"])))
    return rows


def cases():
    return [(N, x, p, L) for N in (3, 4) for x in (1.0, 16.0) for p in ("local", "heavyhex") for L in (0, 1, 2)]


def combo_label(r):
    return f"RO{r['RO']}-TW{r['TW']}-DD{r['DD']}-ZNE:{r['ZNE']}"


def best_stack(rows, zne_allowed):
    sel = [r for r in rows if r["model"] in REALISTIC and r["x"] == 16.0 and r["L"] >= 1 and r["ZNE"] in zne_allowed]
    groups = {}
    for r in sel:
        groups.setdefault((combo_label(r), r["postsel"]), []).append(abs(r["rel_err_inf"]))
    return sorted(((float(np.median(v)), k) for k, v in groups.items()))


STACKS = {"ideal": ("none", "scale", "fold"),          # noise-scale amplification needs a learned noise model on hardware
          "sampler": ("none", "fold")}                 # realizable with Sampler + gate folding, no noise learning


def qpu_seconds(Ns, shots, n_scales, ro, rate):
    return sum((2 * 3 * n_scales + (2 * 2 * 3 if ro else 0)) * shots * rate for _ in Ns)


def shots_task(args):
    N, p, L, model, combo, ps = args
    out = []
    for S in SHOTS:
        data = Data(N, 16.0, p, L, model, S, R_SHOTS, [SEED, 7, N, L, S, REALISTIC.index(model)], bootstrap=False)
        K = np.asarray(evaluate(data, combo, ps, True)[0])
        K_ex = context()["kc"][N, 16.0]
        rel = (K - K_ex) / K_ex
        out.append(dict(shots=S, bias=float(np.nanmean(rel)), std=float(np.nanstd(rel)),
                        rmse=float(np.sqrt(np.nanmean(rel ** 2))), median_abs=float(np.nanmedian(np.abs(rel)))))
    return dict(N=N, pattern=p, L=L, model=model, points=out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    tasks = [(*cs, m) for cs in cases() for m in DEP + RELAX]
    with ProcessPoolExecutor(a.workers) as pool:
        rows = [r for rr in pool.map(case_task, tasks) for r in rr]
    best = {}
    for name, allowed in STACKS.items():
        ranked = best_stack(rows, allowed)
        err, (label, ps) = ranked[0]
        combo = next(dict(RO=r["RO"], TW=r["TW"], DD=r["DD"], ZNE=r["ZNE"]) for r in rows if combo_label(r) == label)
        best[name] = dict(combo=combo, label=label, postsel=ps, median_abs_rel_err=err,
                          ranking=[dict(median_abs_rel_err=e, combo=k[0], postsel=k[1]) for e, k in ranked])
    table = {}
    for r in rows:
        table.setdefault((r["model"], combo_label(r), r["postsel"]), []).append(r)
    summary = [dict(model=m, combo=cl, postsel=ps, median_abs_rel_err_inf=float(np.median([abs(q["rel_err_inf"]) for q in v])),
                    median_abs_rel_err_inf_vs_noiseless=float(np.median([abs(q["rel_err_inf_vs_noiseless"]) for q in v])),
                    median_abs_rel_err_obs=float(np.median([abs(q["rel_err_obs"]) for q in v])),
                    median_kept_A=float(np.median([q["kept_A"] for q in v])), n_cases=len(v))
               for (m, cl, ps), v in table.items()]
    save_v2("phase5_kc", __file__,
            dict(shots_per_circuit=S_TABLE, bootstrap=B, alphas=list(ALPHAS), models=list(DEP + RELAX),
                 realistic_models=list(REALISTIC), stacks=STACKS,
                 readout_mitigation="tensored confusion inversion (M3-style), calibrated with |0..0>, |1..1>",
                 circuits_per_energy=3, best_stack_rule="lowest median |rel_err_inf| over realistic models, x = 16, L >= 1"),
            dict(rows=rows, summary=summary, best=best),
            seeds=dict(base=SEED), uncertainty="bootstrap over shots and readout calibration (200), ZNE delete-one jackknife")
    stasks = [(N, "heavyhex", L, m, best[st]["combo"], best[st]["postsel"]) for st in STACKS
              for N in (3, 4) for L in (1, 2) for m in REALISTIC]
    with ProcessPoolExecutor(min(a.workers, len(stasks))) as pool:
        shot_rows = list(pool.map(shots_task, stasks))
    rec = {}
    for st, srow in zip([st for st in STACKS for _ in range(8)], shot_rows):
        srow["stack"] = st
        floor = abs(srow["points"][-1]["bias"])
        ok = [q["shots"] for q in srow["points"] if q["std"] <= max(0.01, floor)]
        srow["recommended_shots"] = ok[0] if ok else None
        rec[st] = max(rec.get(st, 0), srow["recommended_shots"] or SHOTS[-1])
    save_v2("phase5_shots", __file__,
            dict(shots=list(SHOTS), repetitions=R_SHOTS, stacks={k: dict(combo=v["combo"], postsel=v["postsel"]) for k, v in best.items()},
                 x=16.0, rule="smallest S with statistical std of K_c/K_c_exact <= max(1%, |bias at 1e6|); per stack the "
                              "maximum over the 8 series"),
            dict(series=shot_rows, recommended_shots_per_circuit=rec),
            seeds=dict(base=SEED), uncertainty="200 independent shot samplings per S")
    # 5.7 QPU time
    rate = V1_QPU_S / V1_SHOTS
    plans, scen = {}, []
    for st, b in best.items():
        n_scales = 1 if b["combo"]["ZNE"] == "none" else len(ALPHAS)
        ro = bool(b["combo"]["RO"])
        plans[st] = dict(Ns=[3, 4], x=16.0, pattern="heavyhex", circuits_per_N=2 * 3 * n_scales,
                         calibration_circuits_per_N=12 if ro else 0, shots_per_circuit=rec[st],
                         qpu_seconds=qpu_seconds((3, 4), rec[st], n_scales, ro, rate))
        for Ns, S in (((3, 4), rec[st]), ((3,), rec[st]), ((3, 4), 100_000), ((3,), 100_000), ((3,), 30_000), ((3, 4), 30_000)):
            scen.append(dict(stack=st, Ns=list(Ns), shots=S, n_scales=n_scales, readout_calibration=ro,
                             qpu_seconds=qpu_seconds(Ns, S, n_scales, ro, rate)))
        scen.append(dict(stack=st + " without ZNE", Ns=[3, 4], shots=rec[st], n_scales=1, readout_calibration=ro,
                         qpu_seconds=qpu_seconds((3, 4), rec[st], 1, ro, rate)))
    for q in scen:
        q["fits_28_day_window"] = bool(q["qpu_seconds"] <= 600)
        q["fits_total"] = bool(q["qpu_seconds"] <= 10800)
    save_v2("phase5_qpu", __file__,
            dict(rate_s_per_shot=rate, rate_source="v1 SamplerV2 jobs on ibm_marrakesh: 13 s QPU for 5 circuits x 8192 "
                                                    "shots (results/ibm_N3_L2_K0_sampler_counts.json)",
                 budgets_s=dict(per_28_days=600, total=10800),
                 circuits="per N: 2 sectors x 3 measurement circuits x ZNE scales, + 2 readout-calibration circuits per "
                          "measurement layout (6 layouts) if readout mitigation is on",
                 caveats=["the rate is all-in at 5 circuits per job; per-circuit overhead was not measured separately",
                          "folded circuits (x3, x5 cz) are longer; the rate assumes per-shot time is dominated by reset "
                          "and readout, as in the measured job",
                          "Pauli twirling on hardware means many randomized circuit instances with the shots split "
                          "between them: same shot total, more circuits; per-circuit overhead not in the repo",
                          "noise-scale amplification (PEA) on hardware needs noise learning, not estimated here; "
                          "gate folding needs none"]),
            dict(plans=plans, scenarios=scen),
            seeds=None, uncertainty="estimate from one measured rate; see caveats")


if __name__ == "__main__":
    main()
