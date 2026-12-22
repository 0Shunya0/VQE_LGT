"""
Phase 3 draft figures, from results/v2/phase3_summary.json only.

    results/v2/figures/phase3_kc.{pdf,png}    K_c(L)/K_c(exact) - 1 vs L at x = 1, 2, both
                                              interaction patterns; L = 0 is the UHF value
    results/v2/figures/phase3_cost.{pdf,png}  correlation energy not recovered, 1 - f, vs the
                                              CX count on a line (central sector, x = 1, 2)

Run:  python scripts/phase3_figures.py
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from matplotlib.lines import Line2D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V2 = os.path.join(ROOT, "results", "v2")
OUT = os.path.join(V2, "figures")
INK, INK2, GRID, BAND = "#1f1f1f", "#6b6b6b", "#e6e6e6", "#eef3fa"
NS = tuple(range(2, 13))
# one ordinal blue ramp over N (light -> dark), the sequential hue of the Phase 2 figures
N_COLORS = {N: matplotlib.colors.to_hex(plt.get_cmap("Blues")(0.35 + 0.65 * i / (len(NS) - 1))) for i, N in enumerate(NS)}
PATTERN_STYLE = {"full": dict(ls="-", marker="o"), "local": dict(ls="--", marker="s")}

plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "lines.linewidth": 1.5, "lines.markersize": 4})


def load(name):
    with open(os.path.join(V2, name + ".json"), encoding="utf-8") as f:
        return json.load(f)["data"]


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def kc_figure(d):
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.6), sharex=True, sharey=True)
    Lmax = max(r["L_stop"] for r in d["chains"] if r["x"] in (1.0, 2.0))
    for i, pat in enumerate(("full", "local")):
        for j, x in enumerate((1.0, 2.0)):
            ax = axs[i, j]
            ax.axhspan(-1, 1, color=BAND, zorder=0, lw=0)
            ax.axhline(0, color=INK2, lw=0.6, zorder=1)
            for r in sorted((r for r in d["chains"] if r["x"] == x and r["pattern"] == pat), key=lambda r: r["N"]):
                L = [q["L"] for q in r["rows"]]
                y = [100 * q["K_c_rel_error"] for q in r["rows"]]
                ax.plot(L, y, color=N_COLORS[r["N"]], ls="-" if r["N"] % 2 == 0 else ":", marker="o",
                        ms=3.5 if r["N"] % 2 == 0 else 2.5, label=f"N = {r['N']}", zorder=3)
            ax.set_yscale("symlog", linthresh=0.1, linscale=0.6)
            ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([-10, -1, -0.1, 0, 0.1, 1, 10]))
            ax.yaxis.set_major_formatter(matplotlib.ticker.FixedFormatter(["-10", "-1", "-0.1", "0", "0.1", "1", "10"]))
            ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax.set_xticks(range(0, Lmax + 1))
            ax.set_xticklabels(["UHF"] + [str(k) for k in range(1, Lmax + 1)])
            ax.set_title(f"({'abcd'[2 * i + j]}) {pat} pattern, x = {x:g}", loc="left", fontsize=8, color=INK)
            if i == 1:
                ax.set_xlabel("LUCJ layers L  (L = 0: the UHF determinant)")
            if j == 0:
                ax.set_ylabel(r"$K_c^{(L)}/K_c^{\rm exact}-1$  (%)")
    axs[0, 1].legend(fontsize=6.5, ncol=2, loc="upper right", handlelength=1.8)
    fig.text(0.01, -0.01, "Shaded: within 1%. Dotted lines: odd N. Symmetric log axis, linear within 0.1%.",
             fontsize=7, color=INK2)
    fig.tight_layout()
    save(fig, "phase3_kc")


def cost_figure(d):
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.2), sharey=True)
    for j, x in enumerate((1.0, 2.0)):
        ax = axs[j]
        for r in sorted((r for r in d["chains"] if r["x"] == x and r["N"] % 2 == 0 and r["N"] >= 4), key=lambda r: r["N"]):
            pts = [(q["cx"]["line"], 1 - (q["central"]["corr_fraction"] if q["L"] > 0 else 0.0)) for q in r["rows"]
                   if q["cx"] is not None and q["central"]["corr_fraction"] is not None or q["L"] == 0]
            pts = [(c, max(v, 1e-7)) for c, v in pts]
            st = PATTERN_STYLE[r["pattern"]]
            ax.plot(*zip(*pts), color=N_COLORS[r["N"]], ls=st["ls"], marker=st["marker"], ms=3.5)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("CX count, line connectivity (UHF preparation + L layers)")
        ax.set_title(f"({'ab'[j]}) central sector, x = {x:g}", loc="left", fontsize=8, color=INK)
    axs[0].set_ylabel(r"correlation energy not recovered, $1-f$")
    handles = [Line2D([], [], color=N_COLORS[N], marker="o", ls="-", ms=3.5, label=f"N = {N}") for N in (4, 6, 8, 10, 12)]
    handles += [Line2D([], [], color=INK2, label=f"{p} pattern", **PATTERN_STYLE[p], ms=3.5) for p in ("full", "local")]
    axs[1].legend(handles=handles, fontsize=6.5, loc="lower left", ncol=2)
    fig.text(0.01, -0.03, r"$f=(E_{\rm UHF}-E_L)/(E_{\rm UHF}-E_{\rm exact})$; first point of each line: the UHF state "
             r"($1-f=1$); points below $10^{-7}$ drawn at $10^{-7}$.", fontsize=7, color=INK2)
    fig.tight_layout()
    save(fig, "phase3_cost")


def main():
    d = load("phase3_summary")
    kc_figure(d)
    cost_figure(d)


if __name__ == "__main__":
    main()
