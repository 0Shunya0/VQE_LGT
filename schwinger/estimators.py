"""
Phase 5 estimators: sector energies, <N0> and the crossing K_c from the three measurement
circuits of `noisesim`, with postselection, readout mitigation, ZNE and bootstrap.

All functions take distributions with arbitrary leading axes (bootstrap replicates first)
and the full-space label as the last axis.

K_c (revision_notes, Phase 5):  E(K) = E(0) + s <N0> K with s = 2 sqrt(x) for any state, so
    full (N0, N1) postselection:   K_c = (E_B - E_A) / s           (N0_A - N0_B = 1 exactly)
    none / total-number:           K_c = (E_B - E_A) / (s (<N0>_A - <N0>_B))
with measured <N0>.  `kc` uses the general form; under full postselection it reduces to the first.

ZNE: ln|<O> - O_inf| = c0 + c1 alpha, extrapolated to alpha = 0, for every raw kept sum
(`raw_components`: sum over kept labels of p times the diagonal energy / hop value / N0, and
the kept weight itself), per circuit and sector; conditional means are formed after the
extrapolation.  These sums are expectation values of fixed observables (value times kept
projector), which is what the exponential model describes; a postselected mean is a ratio of
two of them and is not itself exponential in alpha (a first version that fitted the ratio was
biased: 8.2 % K_c error at dep p = 1e-2 with full postselection, against 1.3 % without).
O_inf is the fully depolarized value (0 for the hop sums without postselection, so there this
is exactly ln|<O>| = c0 + c1 alpha).  If a component changes sign relative to O_inf across alpha, or comes
within 1e-12 of it, that point falls back to a linear fit (counted in `n_linear`).  Delete-one
jackknife over the alpha points gives the extrapolation's standard error.
"""
from __future__ import annotations

import numpy as np

from . import noisesim as ns

POSTSEL = ("none", "total", "full")


def raw_components(dists, tab, mask):
    """Unnormalized kept sums: s_b = sum_kept p_b tab_b and w_b = sum_kept p_b per circuit b,
    s_n0 / w_n0 pooled over the three circuits (each resolves the number).  These are
    expectation values of fixed observables (tab_b times the kept projector), so they are what
    ZNE extrapolates; conditional means are their ratios (`from_raw`)."""
    out = dict(s_n0=0.0, w_n0=0.0)
    for b in ns.BASES:
        p = dists[b] * mask
        out["w_" + b] = p.sum(-1)
        out["s_" + b] = p @ tab[b]
        out["s_n0"] = out["s_n0"] + p @ tab["n0"]
        out["w_n0"] = out["w_n0"] + out["w_" + b]
    return out


def from_raw(r):
    out = {b: r["s_" + b] / r["w_" + b] for b in ns.BASES}
    out.update({"kept_" + b: r["w_" + b] for b in ns.BASES})
    out["n0"] = r["s_n0"] / r["w_n0"]
    return out


def components(dists, tab, mask):
    """{'z','even','odd','n0','kept_*'}: conditional means over the kept labels."""
    return from_raw(raw_components(dists, tab, mask))


def mixed_raw(tab, mask):
    """Fully depolarized (uniform over all labels) value of each raw sum: the ZNE asymptote."""
    u = np.full(len(mask), 1.0 / len(mask))
    return {k: float(v) for k, v in raw_components({b: u for b in ns.BASES}, tab, mask).items()}


def energy(c):
    return c["z"] + c["even"] + c["odd"]


def kc(cA, cB, x):
    s = 2 * np.sqrt(x)
    return (energy(cB) - energy(cA)) / (s * (cA["n0"] - cB["n0"]))


# --- ZNE ---------------------------------------------------------------------------

def _fit_exp(alphas, y, asym):
    """Extrapolate y(alpha) (alpha on axis 0) to alpha = 0; returns (value, linear_flag)."""
    a = np.asarray(alphas, float)
    d = y - asym
    sgn = np.sign(d)
    ok = np.all(sgn == sgn[:1], axis=0) & np.all(np.abs(d) > 1e-12, axis=0)
    A = np.vstack([np.ones_like(a), a]).T
    pinv = np.linalg.pinv(A)
    with np.errstate(divide="ignore", invalid="ignore"):
        c = np.tensordot(pinv, np.log(np.abs(d)), axes=(1, 0))
    exp_val = asym + sgn[0] * np.exp(c[0])
    lin = np.tensordot(pinv, y, axes=(1, 0))[0]
    return np.where(ok, exp_val, lin), ~ok


def zne(alphas, comps, asym):
    """comps: list over alpha of dicts with the keys of `asym` (raw sums).  Each key is
    extrapolated with ln|y - asym| = c0 + c1 alpha; a key that is the same at every alpha (the
    kept weight without postselection, = 1) is carried through.  Returns (extrapolated dict,
    list of the delete-one extrapolations, number of linear fallbacks)."""
    n = len(alphas)
    out, jk, n_lin = {}, [dict() for _ in range(n)], 0
    for k in asym:
        y = np.stack([np.asarray(c[k], float) for c in comps])
        if np.all(np.abs(y - y[:1]) < 1e-14):
            out[k] = y[0]
            for i in range(n):
                jk[i][k] = y[0]
            continue
        v, flag = _fit_exp(alphas, y, asym[k])
        out[k] = v
        n_lin += int(np.sum(flag))
        for i in range(n):
            keep = [j for j in range(n) if j != i]
            jk[i][k] = _fit_exp([alphas[j] for j in keep], y[keep], asym[k])[0]
    return out, jk, n_lin


def jackknife_se(values):
    """Delete-one jackknife standard error from the list of delete-one estimates."""
    v = np.stack(values)
    n = len(values)
    return np.sqrt((n - 1) / n * np.sum((v - v.mean(0)) ** 2, axis=0))


# --- sampling ---------------------------------------------------------------------

def sample(p, shots, rng, reps=None):
    """Empirical distribution(s) of `shots` draws from p; reps adds a leading axis."""
    p = np.clip(p, 0, None)
    p = p / p.sum()
    size = None if reps is None else reps
    return rng.multinomial(shots, p, size=size) / shots


def bootstrap(p_obs, shots, rng, B):
    """Observed distribution first, then B multinomial resamples of it: shape (B + 1, dim)."""
    return np.vstack([p_obs[None], sample(p_obs, shots, rng, B)])


def calibrate_readout(ro, shots, rng, B=None):
    """Tensored readout calibration from |0...0> and |1...1> with `shots` each:
    per qubit (P(1|0), P(0|1)) estimates, shape (n, 2) or (B + 1, n, 2) with resamples."""
    ro = np.asarray(ro)
    obs = rng.binomial(shots, ro) / shots
    if B is None:
        return obs
    return np.concatenate([obs[None], rng.binomial(shots, np.broadcast_to(obs, (B,) + obs.shape)) / shots])


def mitigate(p, ro_est):
    """Readout mitigation of p[(B+1), dim] with per-replicate estimates ro_est[(B+1), n, 2]."""
    if ro_est.ndim == 2:
        return ns.mitigate_readout(p, ro_est)
    return np.stack([ns.mitigate_readout(p[i], ro_est[i]) for i in range(len(p))])
