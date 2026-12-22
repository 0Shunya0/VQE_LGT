"""
Phase 2 draft figures, from results/v2/phase2_*.json only.

    results/v2/figures/phase2_hf_error.{pdf,png}   HF error map and correlation energy vs 1/N
    results/v2/figures/phase2_kc.{pdf,png}         inner crossing K_c, exact vs UHF
    results/v2/figures/phase2_occupations.{pdf,png} natural occupations, v1 optimum vs exact

Run:  python scripts/phase2_figures.py
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V2 = os.path.join(ROOT, "results", "v2")
OUT = os.path.join(V2, "figures")
# ordinal blue ramp (steps 250..700 of the default sequential blue), one step per x
X_COLORS = {1: "#84b9f3", 2: "#519ced", 4: "#257de0", 8: "#1b64be", 16: "#0f4a96", 32: "#0e3d7e"}
SERIES = ("#257de0", "#f47230")             # categorical slots 1, 2
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"

plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "lines.linewidth": 1.5, "lines.markersize": 4})


def load(name):
    with open(os.path.join(V2, name + ".json"), encoding="utf-8") as f:
        return json.load(f)["data"]


def log_n_axis(ax, ticks=(2, 4, 8, 16, 30, 60)):
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter([str(t) for t in ticks]))
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def hf_error():
    d = load("phase2_hf_error")
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.4))
    (a, b), (c_, e_) = axs
    for x, c in X_COLORS.items():
        pts = sorted((r["N"], r) for r in d["points"] if r["x"] == x)
        ev = [r for n, r in pts if n % 2 == 0]
        N = [r["N"] for r in ev]
        a.plot(N, [r["rel_err_UHF"] for r in ev], "-o", color=c, label=f"x = {x}")
        b.plot([1 / n for n in N], [r["e_corr_per_site"] for r in ev], "o", color=c)
        e = next(e for e in d["extrapolation"] if e["x"] == x)
        f = e["fits"][str(e["N_min_quoted"])]
        t = np.linspace(0, 1 / e["N_min_quoted"], 50)
        b.plot(t, f["coef"][0] + f["coef"][1] * t + f["coef"][2] * t ** 2, "-", color=c, lw=1)
        b.errorbar([0], [e["e_corr_inf"]], yerr=[e["fit_stderr"] + e["systematic"]], fmt="s", color=c, ms=4)
        c_.plot(N, [r["S_ratio"] for r in ev], "-o", color=c)
        fe = [r for r in ev if "fidelity" in r]
        e_.plot([r["N"] for r in fe], [r["minus_log_F_per_site"] for r in fe], "-o", color=c)
    a.set_yscale("log")
    log_n_axis(a)
    a.set_xlabel("N (even)")
    a.set_ylabel(r"$(E_{\rm UHF}-E_{\rm exact})/|E_{\rm exact}|$")
    a.set_title("(a) Relative HF error", loc="left", fontsize=8, color=INK)
    a.legend(fontsize=7, ncol=2)
    b.set_xlabel("1/N (even N)")
    b.set_ylabel(r"$e_c = (E_{\rm exact}-E_{\rm UHF})/N$")
    b.set_title("(b) Correlation energy per site; fit from N = 12; square: 1/N = 0", loc="left", fontsize=8, color=INK)
    log_n_axis(c_)
    c_.set_xlabel("N (even)")
    c_.set_ylabel(r"$S_{\rm UHF}/S_{\rm exact}$")
    c_.set_title("(c) Half-system entanglement entropy, HF over exact", loc="left", fontsize=8, color=INK)
    e_.set_xlabel("N (even, ED)")
    e_.set_ylabel(r"$-\ln|\langle{\rm UHF}|{\rm GS}\rangle|^2/N$")
    e_.set_title("(d) Infidelity per site", loc="left", fontsize=8, color=INK)
    fig.tight_layout()
    save(fig, "phase2_hf_error")


def kc():
    d = load("phase2_kc")["inner"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.8))
    for x, c in X_COLORS.items():
        r = sorted((p["N"], p["K_c_exact"], p["K_c_exact_err"], p["K_c_UHF"], p["ratio_UHF_exact"]) for p in d if p["x"] == x)
        N = [p[0] for p in r]
        a.errorbar(N, [p[1] for p in r], yerr=[p[2] for p in r], fmt="-o", color=c, label=f"x = {x}")
        a.plot(N, [p[3] for p in r], "--", color=c, lw=1)
        b.plot(N, [p[4] for p in r], "-o", color=c, label=f"x = {x}")
    log_n_axis(a)
    a.set_xlabel("N")
    a.set_ylabel(r"$K_c$ (inner crossing)")
    a.set_title("(a) Exact (markers) and UHF (dashed)", loc="left", fontsize=8, color=INK)
    a.legend(fontsize=7, ncol=2)
    log_n_axis(b)
    b.axhline(1, color=INK2, lw=0.8)
    b.set_xlabel("N")
    b.set_ylabel(r"$K_c^{\rm UHF}/K_c^{\rm exact}$")
    b.set_title("(b) Ratio", loc="left", fontsize=8, color=INK)
    save(fig, "phase2_kc")


def occupations():
    d = load("phase2_v1_slater")
    best = {}
    rows = [r for r in d["v1_optima"] if r["table"] == "IV"]
    for r in rows:                                   # the deepest v1 circuit at each N
        if r["N"] not in best or r["L"] > best[r["N"]]["L"]:
            best[r["N"]] = r
    ex = {r["N"]: r for r in d["exact_natural_occupations"]}
    Ns = sorted(ex)
    fig, axs = plt.subplots(1, len(Ns), figsize=(7.0, 2.4), sharey=True)
    floor = 1e-17

    def dist(o):
        o = np.asarray(o)
        return np.maximum(np.minimum(o, 1 - o), floor)

    for ax, N in zip(axs, Ns):
        k = np.arange(1, 2 * N + 1)
        ax.plot(k, dist(ex[N]["natural_occupations"]), "-o", color=SERIES[0], label="exact ground state")
        ax.plot(k, dist(best[N]["diagnostics"]["natural_occupations"]), "s", color=SERIES[1], mfc="none",
                label="v1 optimum")
        ax.set_yscale("log")
        ax.set_title(f"N = {N} (v1 L = {best[N]['L']})", fontsize=8, color=INK)
        ax.set_xticks(k[::max(1, N // 3)])
        ax.set_xlabel("natural orbital")
    axs[0].set_ylabel("distance of occupation from 0 or 1")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, fontsize=7, bbox_to_anchor=(0.5, 1.08))
    fig.text(0.5, -0.12, f"x = 16, K = 0, v1 sector; values below {floor:.0e} drawn at {floor:.0e}", ha="center",
             fontsize=7, color=INK2)
    save(fig, "phase2_occupations")


if __name__ == "__main__":
    hf_error()
    kc()
    occupations()
    print("figures in", OUT)
