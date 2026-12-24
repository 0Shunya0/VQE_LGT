"""
Phase 5.6: one in-loop noisy optimization, as a comparison with fixed noiseless parameters.

N = 3, x = 16, LUCJ local L = 1, square lattice (FakeNighthawk layout), noise model dep at
p = 1e-2 with the dep readout error.  Objective: the noisy K = 0 energy with no postselection
and no mitigation, at infinite shots (exact density matrix), for each sector state separately
(A = (1,1); B = (0,2) as the flavor-exchanged (2,0) circuit).  COBYLA, maxiter 400,
rhobeg 0.05, from the noiseless optimum (phase5_params.npz).
Each evaluation transpiles with the layout of the noiseless optimum's opt-level-3 compilation
fixed and optimization level 1 (seconds instead of minutes); both parameter sets are then
scored through this same pipeline, at all three postselection levels, without and with
readout mitigation.

Run:  python scripts/phase5_inloop.py
Output: results/v2/phase5_inloop.json
"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import schwinger.ansatze as az
import schwinger.estimators as est
import schwinger.noisesim as ns
from schwinger.results_io import V2_DIR, cached, save_v2
from phase3_lucj import reference, sectors  # noqa: E402

NAME = "phase5_inloop"
N, X, L, PAT, P = 3, 16.0, 1, "local", 1e-2
DEVICE = "FakeNighthawk"
MAXITER, RHOBEG = 400, 0.05


@lru_cache(maxsize=2)
def setup(role):
    A_s, T_s = sectors(N)
    s = A_s if role == "A" else T_s
    th0 = np.load(os.path.join(V2_DIR, "phase5_params.npz"))[f"N{N}_x{X:g}_{PAT}_s{s[0]}-{s[1]}_L{L}"]
    A = az.LUCJPairs(N, X, s, L, PAT, reference(N, X, s)["orbitals"])
    be = ns.backend(DEVICE)
    st = ns.state_circuit(N, s, A.ref_orbitals, A.ffsim_operator(th0), swap=(role == "B"))
    t = ns.transpile_to(ns.measurement_circuit(st, N, "z"), be)
    layout = t.layout.initial_index_layout()[:2 * N]
    sector = s if role == "A" else (s[1], s[0])
    return A, be, layout, th0, sector


def dists(role, theta):
    import ffsim
    from qiskit.transpiler import generate_preset_pass_manager
    A, be, layout, _, _ = setup(role)
    st = ns.state_circuit(N, A.nelec, A.ref_orbitals, A.ffsim_operator(np.asarray(theta)), swap=(role == "B"))
    pm = generate_preset_pass_manager(1, target=be.target, initial_layout=layout, seed_transpiler=7)
    pm.pre_init = ffsim.qiskit.PRE_INIT
    out = {}
    for b in ns.BASES:
        cq, phys, meas = ns.compact(pm.run(ns.measurement_circuit(st, N, b)))
        nm, _, ro = ns.noise_model("dep", cq, phys, 1, False, p=P)
        out[b] = ns.apply_readout(ns.simulate(cq, meas, nm), [ro[q] for q in meas])
    return out


def noisy_energy(role, theta):
    _, _, _, _, sector = setup(role)
    c = est.components(dists(role, theta), ns.tables(N, X), ns.masks(N, sector)["none"])
    return float(est.energy(c))


def optimize(role):
    def compute():
        from scipy.optimize import minimize
        A, _, _, th0, _ = setup(role)
        t0 = time.time()
        trace = []

        def f(th):
            e = noisy_energy(role, th)
            trace.append(e)
            return e
        r = minimize(f, th0, method="COBYLA", options=dict(maxiter=MAXITER, rhobeg=RHOBEG))
        return dict(role=role, theta=r.x.tolist(), E_noisy=float(r.fun), E_noisy_start=trace[0], nfev=int(r.nfev),
                    E_noiseless_start=A.energy(th0), E_noiseless_end=A.energy(r.x), trace=trace,
                    seconds=round(time.time() - t0, 1))
    return cached(NAME, __file__, f"opt_{role}", compute)


def score(thetas):
    """K_c at the three postselection levels, raw and readout-mitigated, infinite shots."""
    tab = ns.tables(N, X)
    D = {r: dists(r, thetas[r]) for r in ("A", "B")}
    out = {}
    for ro_mit in (0, 1):
        for ps in est.POSTSEL:
            c = {}
            for r in ("A", "B"):
                _, _, _, _, sector = setup(r)
                d = D[r]
                if ro_mit:
                    d = {b: ns.mitigate_readout(d[b], [ns.DEP_READOUT] * (2 * N)) for b in ns.BASES}
                c[r] = est.components(d, tab, ns.masks(N, sector)[ps])
            out[f"RO{ro_mit}_{ps}"] = dict(K_c=float(est.kc(c["A"], c["B"], X)), E_A=float(est.energy(c["A"])),
                                           E_B=float(est.energy(c["B"])), N0_A=float(c["A"]["n0"]), N0_B=float(c["B"]["n0"]))
    return out


def main():
    import json
    with ProcessPoolExecutor(2) as pool:
        opt = dict(zip(("A", "B"), pool.map(optimize, ("A", "B"))))
    fixed = {r: setup(r)[3] for r in ("A", "B")}
    inloop = {r: np.array(opt[r]["theta"]) for r in ("A", "B")}
    with open(os.path.join(V2_DIR, "phase2_kc.json"), encoding="utf-8") as f:
        K_ex = next(r["K_c_exact"] for r in json.load(f)["data"]["inner"] if r["N"] == N and float(r["x"]) == X)
    sf, si = score(fixed), score(inloop)
    E_nl = {k: {r: setup(r)[0].energy(v[r]) for r in ("A", "B")} for k, v in (("fixed", fixed), ("inloop", inloop))}
    save_v2(NAME, __file__,
            dict(N=N, x=X, L=L, pattern=PAT, device_layout=DEVICE, noise=f"dep p = {P}", maxiter=MAXITER, rhobeg=RHOBEG,
                 objective="noisy K = 0 energy, no postselection, no mitigation, infinite shots",
                 transpile="opt level 1 with the opt-3 layout of the noiseless optimum fixed"),
            dict(K_c_exact=K_ex, fixed=sf, inloop=si,
                 rel_err=dict(fixed={k: (v["K_c"] - K_ex) / K_ex for k, v in sf.items()},
                              inloop={k: (v["K_c"] - K_ex) / K_ex for k, v in si.items()}),
                 noiseless_energies=E_nl,
                 K_c_noiseless=dict(fixed=(E_nl["fixed"]["B"] - E_nl["fixed"]["A"]) / 8,
                                    inloop=(E_nl["inloop"]["B"] - E_nl["inloop"]["A"]) / 8),
                 optimization={r: {k: v for k, v in opt[r].items() if k != "theta"} for r in ("A", "B")}),
            seeds=dict(transpiler=7), uncertainty="none: exact density matrices; COBYLA is deterministic")


if __name__ == "__main__":
    main()
