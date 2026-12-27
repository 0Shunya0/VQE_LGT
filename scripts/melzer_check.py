"""
Two-site validation against published hardware data (Melzer et al., arXiv:2504.20824).

Needs docs/melzer_hardware.md, which is not in the repository; without it the script says so and exits with code 0.
Nothing here contains or guesses a published number.

FORMAT of docs/melzer_hardware.md: free text plus one markdown table with exactly these column names,

    | quantity | x | K | value | error | source |

one row per published N = 2 data point.
  quantity   E   ground-state energy W in this repository's units (schwinger/lattice.py: hopping x, electric term with
                 coefficient 1, chemical term 2 sqrt(x) K N_0), all constants included
             dN  N_0 - N_1 in the ground state
  x, K       couplings; convert the paper's chemical potential first (nu_0 = 2 sqrt(x) K, nu_1 = 0)
  value      as measured on hardware;  error: one standard deviation, or empty if the paper gives none
  source     table or figure in the paper, and whether the point is raw or error-mitigated

For each row: the exact value, the noiseless UHF + LUCJ (L = 1) value in the ground state's flavor sector, and the prediction
of the Phase 5 'device' noise model on --device, raw and with readout mitigation, no postselection, infinite shots.  The
check passes for a row if the hardware value lies between the exact value and the raw prediction, widened by 2 errors.

Run:  python scripts/melzer_check.py [--file PATH] [--device FakeMarrakesh] [--no-save]
Output: results/v2/melzer_check.json
"""
import argparse
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import schwinger.ansatze as az
import schwinger.estimators as est
import schwinger.lattice as lat
import schwinger.noisesim as ns
from schwinger.results_io import save_v2
from phase3_lucj import LBFGS, reference  # noqa: E402

COLUMNS = ["quantity", "x", "K", "value", "error", "source"]
N, SEED = 2, 20270102


def parse(path):
    rows, header = [], False
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if not line.strip().startswith("|"):
                continue
            c = [q.strip() for q in line.strip().strip("|").split("|")]
            if c == COLUMNS:
                header = True
            elif header and not set("".join(c)) <= set("-: "):
                if len(c) != len(COLUMNS) or c[0] not in ("E", "dN"):
                    raise ValueError(f"{path}, line {i}: expected {COLUMNS} with quantity E or dN")
                rows.append(dict(quantity=c[0], x=float(c[1]), K=float(c[2]), value=float(c[3]), error=float(c[4]) if c[4] else None, source=c[5]))
    if not rows:
        raise ValueError(f"{path}: no table with the columns {COLUMNS}")
    return rows


def predict(x, K, device):
    """{'exact','noiseless','raw','readout_mitigated'}: dict(E, dN) of the neutral ground state."""
    from scipy.optimize import minimize
    E, s = min((float(lat.lowest(lat.build_H_sector(N, x, s, K), 1)[0][0]), s) for s in lat.neutral_sectors(N))
    swap = s[0] < s[1]
    sec = (s[1], s[0]) if swap else s
    U = reference(N, x, sec)["orbitals"]
    pattern = "local" if device == "FakeNighthawk" else "heavyhex"
    A = az.LUCJPairs(N, x, sec, 1, pattern, U)
    rng = np.random.default_rng(SEED)
    r = min((minimize(A.energy_grad, rng.normal(0, 1e-2, A.n_params), jac=True, method="L-BFGS-B", options=dict(maxiter=2000, **LBFGS))
             for _ in range(8)), key=lambda q: q.fun)
    shift = 2 * np.sqrt(x) * K
    out = dict(exact=dict(E=E, dN=s[0] - s[1]), noiseless=dict(E=float(r.fun) + shift * s[0], dN=s[0] - s[1]))
    st, be = ns.state_circuit(N, sec, U, A.ffsim_operator(r.x), swap=swap), ns.backend(device)
    tab, mask = ns.tables(N, x), np.ones(4 ** N, bool)
    d = dict(raw={}, readout_mitigated={})
    for b in ns.BASES:
        cq, phys, meas = ns.compact(ns.transpile_to(ns.measurement_circuit(st, N, b), be))
        nm, relax, ro = ns.noise_model("device", cq, phys, be=be)
        p = ns.simulate(ns.schedule(cq, phys, be), meas, nm, relax, be.dt)
        d["readout_mitigated"][b], d["raw"][b] = p, ns.apply_readout(p, [ro[q] for q in meas])
    for k, v in d.items():
        c = est.components(v, tab, mask)
        n1 = np.mean([v[b] @ tab["n1"] for b in ns.BASES])
        out[k] = dict(E=float(est.energy(c) + shift * c["n0"]), dN=float(c["n0"] - n1))
    return out


def check(rows, device):
    cache, out = {}, []
    for r in rows:
        k = r["x"], r["K"]
        if k not in cache:
            cache[k] = predict(*k, device)
        p = {m: v[r["quantity"]] for m, v in cache[k].items()}
        w = 2 * (r["error"] or 0.0)
        lo, hi = sorted((p["exact"], p["raw"]))
        out.append(dict(r, **p, consistent=bool(lo - w <= r["value"] <= hi + w)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default=os.path.join(ROOT, "docs", "melzer_hardware.md"))
    ap.add_argument("--device", default="FakeMarrakesh", choices=("FakeMarrakesh", "FakeNighthawk"))
    ap.add_argument("--no-save", action="store_true")
    a = ap.parse_args()
    if not os.path.exists(a.file):
        print(f"SKIPPED: {a.file} not found. The two-site hardware check needs the published values; the table format is in this script's docstring.")
        return
    out = check(parse(a.file), a.device)
    for r in out:
        print("{quantity:>2} x={x:g} K={K:g}: hardware {value:.4f} +- {error}, exact {exact:.4f}, noiseless {noiseless:.4f}, model raw {raw:.4f}, "
              "readout-mitigated {readout_mitigated:.4f}, consistent: {consistent}".format(**r))
    if not a.no_save:
        save_v2("melzer_check", __file__, dict(N=N, device=a.device, file=os.path.basename(a.file)), out, seeds=dict(starts=SEED),
                uncertainty="hardware errors as given in the file; model values are exact simulations")


if __name__ == "__main__":
    main()
