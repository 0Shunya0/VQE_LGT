"""
Phase 3: LUCJ correlation layers on the classically seeded UHF determinant.

Ansatz (schwinger/lucj.py): |UHF> (Phase 2 orbitals, compiled as in phase2_seeded)
followed by L layers of the spin-unbalanced UCJ operator of ffsim, flavor 0 = alpha,
flavor 1 = beta, with a final orbital rotation; two interaction patterns per layer:
  full  : all pairs (the electric term is all-to-all),
  local : same-site inter-flavor + nearest-neighbour same-flavor pairs.
Sectors: central (M/2, M/2) and flavor triplet (M/2+1, M/2-1), both at K = 0 (the
sector energies are exactly linear in K, so K = 0 fixes everything).

Optimization per (N, x, pattern, sector, L): L-BFGS (scipy L-BFGS-B, exact adjoint
gradient), starts
  cold r = 0..7 : all parameters N(0, NOISE^2), i.e. the UHF state plus small noise,
  warm          : the best L-1 optimum with a new zero layer (same state) plus
                  N(0, NOISE^2) noise on the new layer,
each run for `screen` iterations; the lowest is continued to `cap` iterations in all.
The best energy is kept; the spread of the screened energies is recorded.  A chain
(N, x, pattern) stops once both sectors have relative error < STOP_REL, or at L_max.

Compute tiers (the grid at full depth is ~1e4 core-hours here; see revision_notes):
  N <= 8   : L <= 12, all x, 8 cold + warm at every L, screen 200, cap 2000
  N = 9,10 : L <= 12, all x, 8 cold + warm at every L, screen 100, cap 1000
  N = 11   : L <= 8, x in {1, 2, 16}, cold starts at L <= 2 only, screen 100, cap 800
  N = 12   : L <= 4, x in {1, 2, 16}, cold starts at L <= 2 only, screen 100, cap 600

Exact references: ED of each sector (ground-state vector kept for the fidelity and the
half-system entropy), checked against phase1_ed.json.

Run:  python scripts/phase3_lucj.py [--workers 20]
Output: results/v2/phase3_lucj.json, results/v2/phase3_lucj_params.npz (best parameter
vector per N, x, pattern, sector, L, in ffsim's UCJOpSpinUnbalanced.from_parameters order)
"""
import argparse
import heapq
import json
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from functools import lru_cache

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from scipy.optimize import minimize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import schwinger.freefermion as ff
import schwinger.lattice as lat
import schwinger.lucj as lucj
from schwinger.results_io import V2_DIR, cache_dir, cached, save_v2

NAME = "phase3_lucj"
SEED = 20261221
HF_SEED, HF_RANDOM, HF_TOL = 20261218, 8, 1e-10          # as phase2_hf
XS = (1.0, 2.0, 4.0, 16.0)
NS = tuple(range(2, 13))
PATTERNS = lucj.PATTERNS
N_COLD, NOISE, STOP_REL = 8, 1e-2, 1e-6
LBFGS = dict(maxcor=50, gtol=1e-10, ftol=1e-15)
ED_CHECK = 1e-9
REL_UNDEFINED = 1e-8      # |E_exact| below this (N = 3, x = 1, sector (2, 0): E = 0): absolute error instead


def tier(N):
    if N <= 8:
        return dict(L_max=12, xs=XS, cold_L_max=12, screen=200, cap=2000)
    if N <= 10:
        return dict(L_max=12, xs=XS, cold_L_max=12, screen=100, cap=1000)
    if N == 11:
        return dict(L_max=8, xs=(1.0, 2.0, 16.0), cold_L_max=2, screen=100, cap=800)
    return dict(L_max=4, xs=(1.0, 2.0, 16.0), cold_L_max=2, screen=100, cap=600)


def sectors(N):
    M = lat.neutral_filling(N)
    return (M // 2, M // 2), (M // 2 + 1, M // 2 - 1)


def seed_of(N, x, sector, pattern, L, start):
    ent = [SEED, N, int(round(4 * x)), sector[0], sector[1], PATTERNS.index(pattern), L, start]
    return ent


# --- worker side ---------------------------------------------------------------------

@lru_cache(maxsize=None)
def reference(N, x, sector):
    """UHF determinant exactly as phase2_hf (central sector seeded with RHF)."""
    model = ff.Model(N, x)
    c = sectors(N)[0]
    seeds = ()
    if tuple(sector) == c:
        R = ff.hartree_fock(model, "R", c, n_random=HF_RANDOM, seed=HF_SEED, tol=HF_TOL)
        seeds = [R["rho"]]
    return ff.hartree_fock(model, "U", tuple(sector), n_random=HF_RANDOM, seed=HF_SEED, tol=HF_TOL, seeds=seeds)


@lru_cache(maxsize=3)
def ansatz(N, x, sector, L, pattern):
    return lucj.LUCJ(N, x, sector, L, pattern, reference(N, x, sector)["orbitals"])


def _vec_path(N, x, sector):
    return os.path.join(cache_dir(NAME, __file__), f"edvec_N{N}_x{x}_s{sector[0]}-{sector[1]}.npy")


def ed_task(N, x, sector):
    def compute():
        t = time.time()
        w, v = lat.lowest(lat.sector_operator(N, x, sector), 1)
        v = v[:, 0]
        np.save(_vec_path(N, x, sector), v)
        U = reference(N, x, sector)
        return dict(E=float(w[0]), entropy=lat.spatial_entropy(v, N, sector), E_UHF=float(U["E"]),
                    UHF_converged=bool(U["converged"]), UHF_residual=float(U["residual"]),
                    seconds=round(time.time() - t, 1))
    out = cached(NAME, __file__, f"ed_N{N}_x{x}_s{sector[0]}-{sector[1]}", compute)
    if not os.path.exists(_vec_path(N, x, sector)):          # cache entry without its vector
        w, v = lat.lowest(lat.sector_operator(N, x, sector), 1)
        np.save(_vec_path(N, x, sector), v[:, 0])
    return out


def _run(A, theta0, maxiter):
    t = time.time()
    r = minimize(A.energy_grad, theta0, jac=True, method="L-BFGS-B", options=dict(maxiter=maxiter, **LBFGS))
    return dict(E=float(r.fun), theta=r.x.tolist(), nit=int(r.nit), nfev=int(r.nfev),
                grad_norm=float(np.linalg.norm(r.jac)), message=str(r.message), success=bool(r.success),
                seconds=round(time.time() - t, 1))


def screen_task(N, x, sector, pattern, L, start, theta_prev, screen):
    """One start, `screen` iterations.  start = 0..7 cold, 8 warm."""
    def compute():
        A = ansatz(N, x, tuple(sector), L, pattern)
        ent = seed_of(N, x, sector, pattern, L, start)
        rng = np.random.default_rng(np.random.SeedSequence(ent))
        if start < N_COLD:
            theta0 = rng.normal(0.0, NOISE, A.n_params)
        else:
            theta0 = A.embed(theta_prev)
            i0 = (L - 1) * A.n_layer
            theta0[i0:i0 + A.n_layer] = rng.normal(0.0, NOISE, A.n_layer)
        E0 = A.energy(theta0)
        out = _run(A, theta0, screen)
        out.update(start=int(start), kind="cold" if start < N_COLD else "warm", seed_entropy=ent, E_start=E0)
        return out
    return cached(NAME, __file__, f"screen_N{N}_x{x}_s{sector[0]}-{sector[1]}_{pattern}_L{L}_r{start}", compute)


def refine_task(N, x, sector, pattern, L, best, cap):
    """Continue the best screened start to `cap` iterations in all; metrics of the result."""
    def compute():
        A = ansatz(N, x, tuple(sector), L, pattern)
        more = cap - best["nit"]
        if more > 0 and not best["success"]:
            out = _run(A, np.array(best["theta"]), more)
            out["nit_total"] = int(best["nit"] + out["nit"])
        else:
            out = {k: best[k] for k in ("E", "theta", "nit", "nfev", "grad_norm", "message", "success", "seconds")}
            out["nit_total"] = int(best["nit"])
        psi = A.state(np.array(out["theta"]))
        gs = np.load(_vec_path(N, x, tuple(sector)))
        out.update(fidelity=float(abs(np.vdot(gs, psi)) ** 2),
                   entropy=lat.spatial_entropy(psi, N, tuple(sector)),
                   norm_error=float(abs(np.vdot(psi, psi) - 1)), n_params=A.n_params,
                   from_start=int(best["start"]), from_kind=best["kind"])
        return out
    return cached(NAME, __file__, f"refine_N{N}_x{x}_s{sector[0]}-{sector[1]}_{pattern}_L{L}", compute)


def dispatch(job):
    kind, args = job
    return {"ed": ed_task, "screen": screen_task, "refine": refine_task}[kind](*args)


# --- driver ------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--log", default=None)
    ap.add_argument("--Nmax", type=int, default=max(NS), help="dry run below 12: nothing is written to results/v2")
    a = ap.parse_args()
    log = open(a.log, "a", encoding="utf-8") if a.log else sys.stdout

    def say(*m):
        print(time.strftime("%H:%M:%S"), *m, file=log, flush=True)

    ph1 = {(r["N"], float(r["x"])): r for r in json.load(open(os.path.join(V2_DIR, "phase1_ed.json")))["data"]}
    chains = [(N, x, p) for N in NS if N <= a.Nmax for x in tier(N)["xs"] for p in PATTERNS]
    ed_needed = sorted({(N, x, s) for N, x, _ in chains for s in sectors(N)})
    ed, st = {}, {}
    for ch in chains:
        st[ch] = dict(L=1, best={}, rows=[], done=False, screens={}, refined={})

    seq = [0]
    ready = []

    def push(prio, job, tag):
        seq[0] += 1
        heapq.heappush(ready, (prio, seq[0], job, tag))

    def prio(N, x, L, kind):
        return (-N, XS.index(x), {"ed": 0, "refine": 1, "screen": 2}[kind], L)

    for N, x, s in ed_needed:
        push(prio(N, x, 0, "ed"), ("ed", (N, x, s)), ("ed", (N, x, s)))

    def start_L(ch):
        N, x, p = ch
        S = st[ch]
        L, T = S["L"], tier(N)
        for s in sectors(N):
            starts = (list(range(N_COLD)) if L <= T["cold_L_max"] else []) + ([N_COLD] if L > 1 else [])
            S["screens"][s] = {}
            prev = S["best"].get(s)
            for r in starts:
                push(prio(N, x, L, "screen"), ("screen", (N, x, s, p, L, r, prev, T["screen"])), ("screen", ch, s, L, r, len(starts)))

    t0 = time.time()
    inflight, thetas = {}, {}
    with ProcessPoolExecutor(a.workers) as pool:
        while ready or inflight:
            while ready and len(inflight) < a.workers:
                _, _, job, tag = heapq.heappop(ready)
                inflight[pool.submit(dispatch, job)] = tag
            done, _ = wait(list(inflight), return_when=FIRST_COMPLETED)
            for fut in done:
                tag = inflight.pop(fut)
                res = fut.result()
                if tag[0] == "ed":
                    N, x, s = tag[1]
                    ed[N, x, s] = res
                    ref = ph1[N, x]["sector_energies"].get(f"{s[0]},{s[1]}")
                    res["E_minus_phase1"] = None if ref is None else res["E"] - ref
                    if ref is not None and abs(res["E"] - ref) > ED_CHECK * max(1, abs(ref)):
                        raise RuntimeError(f"ED mismatch with phase1 at {tag}: {res['E']} vs {ref}")
                    for ch in chains:
                        if ch[0] == N and ch[1] == x and all((N, x, q) in ed for q in sectors(N)) and not st[ch]["screens"]:
                            start_L(ch)
                    say("ed", tag[1], "E", res["E"])
                    continue
                if tag[0] == "screen":
                    _, ch, s, L, r, n = tag
                    S = st[ch]
                    S["screens"][s][r] = res
                    if len(S["screens"][s]) == n:
                        best = min(S["screens"][s].values(), key=lambda q: q["E"])
                        push(prio(ch[0], ch[1], L, "refine"), ("refine", (*ch[:2], s, ch[2], L, best, tier(ch[0])["cap"])),
                             ("refine", ch, s, L))
                    continue
                _, ch, s, L = tag
                S = st[ch]
                N, x, p = ch
                E_ex, E_hf = ed[N, x, s]["E"], ed[N, x, s]["E_UHF"]
                scr = S["screens"][s]
                rel = None if abs(E_ex) < REL_UNDEFINED else (res["E"] - E_ex) / abs(E_ex)
                res.update(sector=list(s), L=L, abs_error=res["E"] - E_ex, rel_error=rel,
                           stop_metric=rel if rel is not None else res["E"] - E_ex,
                           corr_fraction=None if E_hf - E_ex < 1e-12 else (E_hf - res["E"]) / (E_hf - E_ex),
                           entropy_ratio=None if ed[N, x, s]["entropy"] < 1e-12 else res["entropy"] / ed[N, x, s]["entropy"],
                           screens=[dict(start=q["start"], kind=q["kind"], E=q["E"], nit=q["nit"], E_start=q["E_start"],
                                         seed_entropy=q["seed_entropy"]) for q in sorted(scr.values(), key=lambda q: q["start"])])
                S["refined"][s] = res
                S["best"][s] = res["theta"]
                thetas[f"N{N}_x{x:g}_{p}_s{s[0]}-{s[1]}_L{L}"] = np.array(res["theta"])
                if len(S["refined"]) == 2:
                    row = {f"{q[0]},{q[1]}": {k: v for k, v in S["refined"][q].items() if k != "theta"} for q in sectors(N)}
                    S["rows"].append(dict(L=L, sectors=row))
                    rels = [S["refined"][q]["stop_metric"] for q in sectors(N)]
                    say("chain", ch, "L", L, "rel", ["%.2e" % r for r in rels],
                        "elapsed %.0f min" % ((time.time() - t0) / 60), "queue", len(ready), "inflight", len(inflight))
                    S["refined"] = {}
                    if max(rels) < STOP_REL or L >= tier(N)["L_max"]:
                        S["done"] = True
                        S["stop_reason"] = "rel_error" if max(rels) < STOP_REL else "L_max"
                    else:
                        S["L"] = L + 1
                        start_L(ch)

    data = []
    for ch in chains:
        N, x, p = ch
        c, t = sectors(N)
        data.append(dict(N=N, x=x, pattern=p, central=list(c), triplet=list(t), stop_reason=st[ch]["stop_reason"],
                         exact={f"{s[0]},{s[1]}": ed[N, x, s] for s in (c, t)}, rows=st[ch]["rows"],
                         n_params_per_layer=lucj.n_params(N, 1, p, final=False),
                         n_params_final_rotation=2 * N * N))
    if a.Nmax < max(NS):
        say("dry run done", "%.1f min" % ((time.time() - t0) / 60), "chains", len(data))
        return
    save_v2(NAME, __file__,
            dict(Ns=list(NS), xs=list(XS), patterns=list(PATTERNS), K=0.0, n_cold=N_COLD, noise_sigma=NOISE,
                 stop_rel_error=STOP_REL, rel_error_undefined_below=REL_UNDEFINED, lbfgs=LBFGS, tiers={N: tier(N) for N in NS},
                 hf=dict(seed=HF_SEED, n_random=HF_RANDOM, tol=HF_TOL),
                 note="cold start = UHF + N(0, sigma^2) on every parameter; warm start = L-1 optimum + zero "
                      "layer + N(0, sigma^2) on that layer; all starts screened for `screen` iterations, "
                      "the lowest continued to `cap` iterations in all"),
            data, seeds=dict(base=SEED, per_run="numpy SeedSequence(seed_entropy), recorded per start"),
            uncertainty="no statistical error: deterministic optimizations from seeded starts. Reported: best "
                        "over starts; spread = the screened energies of all starts (min/median/max in the "
                        "analysis); the exact error is known from ED.")
    np.savez_compressed(os.path.join(V2_DIR, NAME + "_params.npz"), **thetas)
    say("done", "%.1f h" % ((time.time() - t0) / 3600))


if __name__ == "__main__":
    main()
