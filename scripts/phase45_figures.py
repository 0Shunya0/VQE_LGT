"""
Phase 4/5 draft figures (results/v2/figures/), from the phase4_* and phase5_* JSON files only.

  phase4_restarts_x{1,16}  |relative energy error| of the 50 restarts per ansatz configuration
                           (par / CXline / CXhh: matched on parameters, line CX, heavy-hex CX),
                           rows K = 0 / K_c, columns N
  phase4_penalty           HW best-restart leakage P(Q != 0) and |energy error| vs lambda;
                           dashed: exact threshold lambda_c
  phase4_gradvar           Var[dE] vs N (raw, / Tr(H^2)/dim, / width^2), x = 16, with
                           1/dim(DLA) (scaled to the N = 2 point) as open markers
  phase5_kc_vs_p           |K_c error| (infinite shots) vs p, N = 3 and 4, x = 16, heavyhex L = 1,
                           per postselection level, without and with each mitigation
  phase5_shots             K_c error (RMSE, std) vs shots per circuit, best stack

Run:  python scripts/phase45_figures.py
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V2 = os.path.join(ROOT, "results", "v2")
OUT = os.path.join(V2, "figures")
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
ANS_COLORS = {"hw": "#c44e52", "v1": "#8c8c8c", "lucj_local": "#4c72b0", "lucj_heavyhex": "#55a868"}
MATCH = {"params": "par", "cx_line": "CXline", "cx_heavy_hex": "CXhh"}
PS_COLORS = {"none": "#c44e52", "total": "#dd8452", "full": "#4c72b0"}
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "lines.linewidth": 1.3, "lines.markersize": 4})


def load(name):
    p = os.path.join(V2, name + ".json")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)["data"]


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def restarts(d):
    for x in (1.0, 16.0):
        Ns = sorted({r["N"] for r in d})
        fig, axes = plt.subplots(2, len(Ns), figsize=(1.9 * len(Ns), 5.4), sharey=True, layout="constrained")
        for i, lab in enumerate(("K0", "Kc")):
            for j, N in enumerate(Ns):
                ax = axes[i, j]
                rows = [r for r in d if r["N"] == N and r["x"] == x and r["K_label"] == lab]
                rows.sort(key=lambda r: (list(ANS_COLORS).index(r["ansatz"]), r["init"], r["L"]))
                for k, r in enumerate(rows):
                    y = np.maximum(np.abs(r["per_restart"]["rel_error"]), 1e-12)
                    ax.scatter(np.full(len(y), k) + np.random.default_rng(k).uniform(-0.25, 0.25, len(y)), y, s=3,
                               color=ANS_COLORS[r["ansatz"]], alpha=0.5, lw=0)
                    ax.plot([k - 0.35, k + 0.35], [np.median(y)] * 2, color=INK, lw=1)
                ax.set_yscale("log")
                ax.axhline(1e-3, color=INK2, ls=":", lw=0.8)
                ax.set_xticks(range(len(rows)))
                ax.set_xticklabels([f"{r['ansatz'].replace('lucj_', '')} L{r['L']} {r['init'][:3]} {'/'.join(MATCH[m] for m in r['matched'])}"
                                    for r in rows], rotation=90, fontsize=5)
                ax.set_title(f"N = {N}, {'K = 0' if lab == 'K0' else 'K = K_c'}", fontsize=7)
        axes[0, 0].set_ylabel("|E - E0| / |E0|")
        axes[1, 0].set_ylabel("|E - E0| / |E0|")
        save(fig, f"phase4_restarts_x{x:g}")


def penalty(d):
    sw = d["sweeps"]
    Ns = sorted({s["N"] for s in sw})
    fig, axes = plt.subplots(2, len(Ns), figsize=(2.4 * len(Ns), 3.8), sharex=True)
    cols = plt.get_cmap("tab10")
    for j, N in enumerate(Ns):
        for k, s in enumerate([s for s in sw if s["N"] == N]):
            lam = np.array([max(r["lam"], 3e-3) for r in s["rows"]])
            c = cols(k)
            lab = f"x={s['x']:g}, {s['K_label']}"
            axes[0, j].plot(lam, [max(r["best"]["leak"], 1e-12) for r in s["rows"]], "o-", color=c, label=lab, ms=2.5)
            axes[1, j].plot(lam, [max(abs(r["best"]["rel_error"]), 1e-12) for r in s["rows"]], "o-", color=c, ms=2.5)
            for ax in axes[:, j]:
                ax.axvline(max(s["lam_c"], 3e-3), color=c, ls="--", lw=0.8)
        axes[0, j].set_title(f"N = {N}", fontsize=7)
        for ax in axes[:, j]:
            ax.set_xscale("log"); ax.set_yscale("log")
        axes[1, j].set_xlabel("lambda (0 plotted at 3e-3)")
    axes[0, 0].set_ylabel("P(Q_tot != 0), best restart")
    axes[1, 0].set_ylabel("|<H> - E0| / |E0|")
    axes[0, 0].legend(fontsize=5)   # N = 2 has every series, including v1's K = -14 point
    save(fig, "phase4_penalty")


def gradvar(d, dla):
    dims = {}
    if dla:
        for r in dla["dla"]:
            dims.setdefault(r["ansatz"], {})[r["N"]] = r["dla_dim"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4))
    keys = (("var_mean", "raw Var[dE]"), ("var_over_trH2", "Var / (Tr H^2 / dim)"), ("var_over_width2", "Var / width^2"))
    for ax, (k, lab) in zip(axes, keys):
        for s in d["series"]:
            if s["x"] != 16.0:
                continue
            pts = s["points"]
            Ns = [p["N"] for p in pts]
            scale = 1.0 if k == "var_mean" else np.array([p["var_mean"] / p[k] for p in pts])
            y = np.array([p[k] for p in pts])
            lo = np.array([p["ci95"][0] for p in pts]) / scale
            hi = np.array([p["ci95"][1] for p in pts]) / scale
            ls = "-" if s["depth_label"] == "L1" else "--"
            ax.errorbar(Ns, y, yerr=[y - lo, hi - y], color=ANS_COLORS[s["ansatz"]], ls=ls, marker="o", ms=2.5,
                        label=f"{s['ansatz']} {s['depth_label']}", capsize=1.5, lw=1)
            if s["depth_label"] == "L1" and s["ansatz"] in dims:
                dn = dims[s["ansatz"]]
                nn = [n for n in Ns if n in dn]
                if nn:
                    ax.plot(nn, [y[0] * dn[2] / dn[n] for n in nn], "x", color=ANS_COLORS[s["ansatz"]], ms=5)
        ax.set_yscale("log"); ax.set_xlabel("N"); ax.set_title(lab, fontsize=7)
    axes[0].legend(fontsize=5)
    save(fig, "phase4_gradvar")


def kc_vs_p(d):
    rows = d["rows"]
    panels = [("none", dict(RO=0, TW=0, DD=0, ZNE="none")), ("RO", dict(RO=1, TW=0, DD=0, ZNE="none")),
              ("ZNE scale", dict(RO=0, TW=0, DD=0, ZNE="scale")), ("RO + ZNE scale", dict(RO=1, TW=0, DD=0, ZNE="scale")),
              ("RO + ZNE fold", dict(RO=1, TW=0, DD=0, ZNE="fold")), ("RO + TW + ZNE", dict(RO=1, TW=1, DD=0, ZNE="scale")),
              ("RO + DD + ZNE", dict(RO=1, TW=0, DD=1, ZNE="scale"))]
    fig, axes = plt.subplots(2, len(panels), figsize=(1.6 * len(panels), 3.6), sharey=True, sharex=True)
    for i, fam in enumerate(("dep", "thermal")):
        for j, (title, cb) in enumerate(panels):
            ax = axes[i, j]
            for N, mk in ((3, "o"), (4, "s")):
                for ps in ("none", "total", "full"):
                    sel = [r for r in rows if r["model"].startswith(fam) and r["N"] == N and r["x"] == 16.0
                           and r["pattern"] == "heavyhex" and r["L"] == 1 and r["postsel"] == ps
                           and all(r[k] == v for k, v in cb.items())]
                    if not sel:
                        continue
                    sel.sort(key=lambda r: float(r["model"][len(fam):]))
                    ax.plot([float(r["model"][len(fam):]) for r in sel], [max(abs(r["rel_err_inf"]), 1e-6) for r in sel],
                            marker=mk, color=PS_COLORS[ps], ls="-" if N == 3 else "--", ms=2.5,
                            label=f"N={N} {ps}" if (i, j) == (0, 0) else None)
            ax.set_xscale("log"); ax.set_yscale("log")
            if i == 0:
                ax.set_title(title, fontsize=6)
            if i == 1:
                ax.set_xlabel("p")
        axes[i, 0].set_ylabel(f"{fam}: |K_c error|")
    axes[0, 0].legend(fontsize=4.5)
    save(fig, "phase5_kc_vs_p")


def shots(d):
    stacks = sorted({s["stack"] for s in d["series"]})
    fig, axes = plt.subplots(1, len(stacks), figsize=(3.2 * len(stacks), 2.4), sharey=True, squeeze=False)
    for ax, st in zip(axes[0], stacks):
        for k, s in enumerate([s for s in d["series"] if s["stack"] == st]):
            S = [p["shots"] for p in s["points"]]
            c = plt.get_cmap("tab10")(k)
            ax.plot(S, [p["rmse"] for p in s["points"]], "o-", color=c, ms=2.5, label=f"N={s['N']} L={s['L']} {s['model']}")
            ax.plot(S, [p["std"] for p in s["points"]], ":", color=c)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(f"stack: {st}", fontsize=7)
        ax.set_xlabel("shots per circuit")
    axes[0, 0].set_ylabel("K_c rel. error: RMSE (solid), std (dotted)")
    axes[0, 0].legend(fontsize=5)
    save(fig, "phase5_shots")


def main():
    d = load("phase4_ansatz")
    if d:
        restarts(d)
    d = load("phase4_penalty")
    if d:
        penalty(d)
    d = load("phase4_gradvar")
    if d:
        gradvar(d, load("phase4_dla"))
    d = load("phase5_kc")
    if d:
        kc_vs_p(d)
    d = load("phase5_shots")
    if d:
        shots(d)


if __name__ == "__main__":
    main()
