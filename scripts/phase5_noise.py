"""
Phase 5.1 / 5.4 simulations: exact output distributions (density matrix, Aer) of every
measurement circuit of phase5_circuits under every noise model, variant and noise scale.

Models (schwinger/noisesim.py):  dep at p in {1e-3, 3e-3, 1e-2};  thermal = dep + T1/T2 of the
circuit's fake device (medians) at the same p;  device = the circuit's fake device
(FakeMarrakesh for heavy-hex circuits, FakeNighthawk for square-lattice circuits).
Per model and circuit:
  scale  alpha in {1, 3, 5} (noise-scale amplification), for twirl in {0, 1} x dd in {0, 1}
         (dep: twirl and dd are identical to the base by construction, so only tw0dd0)
  fold   cz -> cz^alpha, alpha in {3, 5}, tw0dd0 (gate-folding cross-check)
plus the noiseless distribution.  Readout error is not in these distributions; the analysis
applies it (per-qubit asymmetric, recorded here per clbit).
Validation (5.1): no published two-site device data is in the repository (Melzer et al.'s
hardware numbers are not here), so the model is not validated against experiment.  As an
internal check, the 'device' model is compared with Aer's own NoiseModel.from_backend on one
circuit (total-variation distance of the distributions).

Run:  python scripts/phase5_noise.py [--workers 12]
Output: results/v2/phase5_noise.json (index, readout, timings, check), phase5_distributions.npz
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import schwinger.noisesim as ns
from schwinger.results_io import V2_DIR, cached, save_v2

NAME = "phase5_noise"
PS = (1e-3, 3e-3, 1e-2)
ALPHAS = (1, 3, 5)
FOLDS = (3, 5)


def models():
    return [("dep", p) for p in PS] + [("thermal", p) for p in PS] + [("device", None)]


def model_name(kind, p):
    return kind if p is None else f"{kind}{p:g}"


def load_qpy(rel):
    from qiskit import qpy
    with open(os.path.join(V2_DIR, rel), "rb") as f:
        return qpy.load(f)[0]


def job(args):
    tag, basis, rel, device = args

    def compute():
        t0 = time.time()
        be = ns.backend(device)
        cq, phys, meas = ns.compact(load_qpy(rel))
        out = {"noiseless": ns.simulate(cq, meas).tolist()}
        ro = {}
        for kind, p in models():
            m = model_name(kind, p)
            relax_kind = kind != "dep"
            _, _, r = ns.noise_model(kind, cq, phys, 1, False, p=p, be=be)
            ro[m] = [list(r[q]) for q in meas]
            for tw in ((0, 1) if relax_kind else (0,)):
                for dd in ((0, 1) if relax_kind else (0,)):
                    c = ns.schedule(cq, phys, be, dd=bool(dd)) if relax_kind else cq
                    for al in ALPHAS:
                        nm, relax, _ = ns.noise_model(kind, cq, phys, al, bool(tw), p=p, be=be)
                        out[f"{m}|tw{tw}dd{dd}|a{al}"] = ns.simulate(c, meas, nm, relax, be.dt).tolist()
            nm, relax, _ = ns.noise_model(kind, cq, phys, 1, False, p=p, be=be)
            for al in FOLDS:
                c = ns.fold(cq, al)
                if relax_kind:
                    c = ns.schedule(c, phys, be)
                out[f"{m}|fold|a{al}"] = ns.simulate(c, meas, nm, relax, be.dt).tolist()
        return dict(dists=out, readout=ro, n_active=len(phys), seconds=round(time.time() - t0, 1))
    return cached(NAME, __file__, f"{tag}_{basis}", compute)


def aer_check(rel, device):
    """TVD between our 'device' model and Aer's NoiseModel.from_backend (no idle noise, no readout)."""
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel
    be = ns.backend(device)
    t = load_qpy(rel)
    cq, phys, meas = ns.compact(t)
    nm, _, _ = ns.noise_model("device", cq, phys, 1, False, be=be)
    ours = ns.simulate(cq, meas, nm)
    full = ns.strip_measure(t, [phys[q] for q in meas])
    aer_nm = NoiseModel.from_backend(be, thermal_relaxation=True, readout_error=False)
    res = AerSimulator(method="density_matrix", noise_model=aer_nm).run(full, shots=1).result()
    p = np.asarray(res.data(0)["p"], float)
    ideal = ns.simulate(cq, meas)
    return dict(circuit=rel, tvd=float(0.5 * np.abs(ours - p / p.sum()).sum()),
                tvd_ours_vs_noiseless=float(0.5 * np.abs(ours - ideal).sum()),
                tvd_aer_vs_noiseless=float(0.5 * np.abs(p / p.sum() - ideal).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    with open(os.path.join(V2_DIR, "phase5_circuits.json"), encoding="utf-8") as f:
        circs = json.load(f)["data"]["circuits"]
    jobs = [(c["tag"], b, c["bases"][b]["file"], c["device"]) for c in circs for b in ns.BASES]
    size = {c["tag"]: max(r["n_active"] for r in c["bases"].values()) for c in circs}
    jobs.sort(key=lambda j: -size[j[0]])
    with ProcessPoolExecutor(a.workers) as pool:
        res = list(pool.map(job, jobs))
    npz, index = {}, []
    for (tag, b, rel, dev), r in zip(jobs, res):
        for k, v in r["dists"].items():
            npz[f"{tag}|{b}|{k}"] = np.array(v)
        index.append(dict(tag=tag, basis=b, file=rel, device=dev, n_active=r["n_active"], readout=r["readout"],
                          seconds=r["seconds"]))
    np.savez_compressed(os.path.join(V2_DIR, "phase5_distributions.npz"), **npz)
    check_circ = next(c for c in circs if c["pattern"] == "heavyhex" and c["N"] == 3 and c["L"] == 1)
    try:
        check = aer_check(check_circ["bases"]["z"]["file"], check_circ["device"])
    except Exception as e:                                   # reported, not hidden
        check = dict(error=repr(e))
    save_v2(NAME, __file__,
            dict(models=[model_name(*m) for m in models()], ps=list(PS), alphas=list(ALPHAS), folds=list(FOLDS),
                 dep_readout=dict(p1_given_0=ns.DEP_READOUT[0], p0_given_1=ns.DEP_READOUT[1]),
                 dep_definition="Aer depolarizing_error(p, 2) on cz, depolarizing_error(p/10, 1) on sx and x",
                 thermal="dep + thermal_relaxation_error at the device median T1, T2 (T2 <= 2 T1) on sx, x, cz and on "
                         "scheduled idle delays (ALAP, RelaxationNoisePass)",
                 device="per-qubit/pair: depolarizing part as Aer from_backend + thermal relaxation, per-qubit readout",
                 scaling="alpha: depolarizing parameters x alpha, T1 and T2 / alpha",
                 twirl="exact Pauli twirl of each cz error channel",
                 dd="X-X dynamical decoupling, PadDynamicalDecoupling after ALAP scheduling",
                 validation_against_experiment="not done: no published two-site hardware data in the repository"),
            dict(index=index, aer_from_backend_check=check, keys_file="phase5_distributions.npz"),
            seeds=None, uncertainty="exact distributions (no shot noise); shots are sampled in phase5_analysis")


if __name__ == "__main__":
    main()
