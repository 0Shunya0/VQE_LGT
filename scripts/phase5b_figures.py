"""
Phase 5b draft figures, from phase5b_crossover.json and phase5b_gradvar.json only.

  phase5b_crossover       K_c error vs N, HF against predicted noisy LUCJ (dep, full postselection)
  phase5b_crossover_nops  the same without postselection
  phase5b_gradvar         gradient variance near UHF (ball radius r) and at random parameters
  phase5b_captions.md     captions with the model assumptions

Run:  python scripts/phase5b_figures.py
"""
import os

import matplotlib.pyplot as plt
import numpy as np

from phase2_figures import INK, INK2, OUT, load, log_n_axis, save

P_COLORS = {1e-3: "#84b9f3", 3e-3: "#257de0", 1e-2: "#0e3d7e"}
R_COLORS = {0.01: "#84b9f3", 0.1: "#257de0", 0.3: "#0e3d7e"}


def crossover(d, ps, name):
    rows = [(L, z) for L in (1, 2) for z in ("none", "fold")]
    fig, axes = plt.subplots(4, 3, figsize=(7.2, 8.4), sharex=True, sharey=True, layout="constrained")
    for i, (L, z) in enumerate(rows):
        for j, x in enumerate((1.0, 2.0, 16.0)):
            ax = axes[i, j]
            h = [q for q in d["hf"] if q["x"] == x]
            ax.plot([q["N"] for q in h], [q["error"] for q in h], "-", color=INK, lw=1.6, label="HF (exact)")
            for q in d["curves"]:
                if (q["family"], q["postsel"], q["ZNE"], q["L"], q["x"]) != ("dep", ps, z, L, x):
                    continue
                Ns = [t["N"] for t in q["points"]]
                loc = q["pattern"] == "local"
                c = P_COLORS[q["p"]]
                ax.plot(Ns, [t["total"] for t in q["points"]], ls="-" if loc else "--", marker="o" if loc else "s", ms=2.6, lw=1.1,
                        color=c, label=f"p = {q['p']:g}, {'square' if loc else 'heavy-hex'}")
                if loc:
                    ax.fill_between(Ns, [t["total_lo"] for t in q["points"]], [t["total_hi"] for t in q["points"]], color=c, alpha=0.13, lw=0)
            for q in d["simulated"]:
                if q["model"].startswith("dep") and (q["postsel"], q["ZNE"], q["L"], q["x"]) == (ps, z, L, x):
                    ax.plot(q["N"], q["total"], marker="o" if q["pattern"] == "local" else "s", ms=4.2, mfc="none", mew=0.9, ls="",
                            color=P_COLORS[float(q["model"][3:])])
            ax.set_yscale("log")
            ax.set_ylim(1e-4, 2)
            log_n_axis(ax)
            ax.set_title(f"x = {x:g}, L = {L}, {'no ZNE' if z == 'none' else 'folding ZNE'}", fontsize=7.5, color=INK2)
            if j == 0:
                ax.set_ylabel("relative K_c error")
            if i == 3:
                ax.set_xlabel("N")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=4, fontsize=7)
    save(fig, name)


def gradvar(d):
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6), sharex=True, layout="constrained")
    for i, x in enumerate((1.0, 16.0)):
        for ax, (k, lab) in zip(axes[i], (("var_mean", "Var[dE]"), ("var_over_trH2", "Var / (Tr H^2 / dim)"), ("var_over_width2", "Var / width^2"))):
            for s in d["series"] + d["random_init"]:
                if s["x"] != x:
                    continue
                pts = s["points"]
                y = np.array([p[k] for p in pts])
                f = y / np.array([p["var_mean"] for p in pts])
                ci = np.array([p["ci95"] for p in pts]).T * f
                near = "r" in s
                c = R_COLORS[s["r"]] if near else ("#c44e52" if s["ansatz"] == "hw" else INK2)
                lb = f"LUCJ, r = {s['r']:g}" if near else ("HW, random" if s["ansatz"] == "hw" else "LUCJ, random")
                L1 = s["depth_label"] == "L1"
                ax.errorbar([p["N"] for p in pts], y, yerr=[y - ci[0], ci[1] - y], color=c, ls="-" if L1 else "--", marker="o", ms=2.5,
                            lw=1, capsize=1.5, label=f"{lb}, {s['depth_label']}")
            ax.set_yscale("log")
            ax.set_title(f"{lab}, x = {x:g}", fontsize=7.5, color=INK2)
            if i:
                ax.set_xlabel("N")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=5, fontsize=6.5)
    save(fig, "phase5b_gradvar")


def captions(d):
    L = {(q["ZNE"], q["postsel"]): q for q in d["laws"] if q["family"] == "dep"}
    H = {(q["ZNE"], q["postsel"]): q for q in d["holdout_summary"] if q["family"] == "dep"}

    def one(ps, name):
        a, b = L["none", ps], L["fold", ps]
        ha, hb = H["none", ps], H["fold", ps]
        return (f"**{name}.** Relative error of the inner crossing K_c against N. Black: Hartree-Fock (UHF), computed without noise, N <= 60. "
                "Colour: predicted error of a noisy LUCJ circuit, N <= 12, for two-qubit depolarizing probability p; solid, local "
                "pattern on a square lattice; dashed, heavy-hex pattern on heavy-hex. This is a scaling model, not a simulation at each N. "
                "Assumptions: (i) the total is |noiseless ansatz error| + |noise error|, so the two never cancel; (ii) the noise error is "
                f"a (p n_CX)^b, with n_CX the compiled CX count at that N and (a, b) = ({a['a']:.3g}, {a['b']:.2f}) without ZNE and "
                f"({b['a']:.3g}, {b['b']:.2f}) with gate-folding ZNE, fitted to exact simulations at N = 3, 4 and capped at 1; (iii) "
                "one-qubit gates have error p/10, idle qubits none; (iv) readout error is perfectly mitigated and shots are infinite; "
                f"(v) {'shots are postselected on the exact flavor numbers (N0, N1)' if ps == 'full' else 'no postselection'}. "
                "Open symbols: exact noisy simulations (N = 3-6, x = 1, 16) in place of (ii). Those at N = 5, 6 were not used in the fit; they give "
                f"{ha['min_ratio']:.2f}-{ha['max_ratio']:.2f} times the predicted noise error without ZNE and "
                f"{hb['min_ratio']:.2f}-{hb['max_ratio']:.2f} times with it, because the signed error passes through zero, so the curves show the scale of the noise error and not its value. "
                "Bands (square lattice only) include this: 5-95% range of simulated / predicted. The law is untested above N = 6 "
                "(heavy-hex: above N = 4).\n")
    with open(os.path.join(OUT, "phase5b_captions.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(one("full", "phase5b_crossover") + "\n" + one("none", "phase5b_crossover_nops") + "\n"
                "**phase5b_gradvar.** Variance of the energy gradient over 200 points (mean over parameters, 95% bootstrap intervals). "
                "Blue: LUCJ local, points uniform in a ball of radius r around the UHF determinant; r is the norm of the whole parameter "
                "vector. Grey and red: LUCJ local and the hardware-efficient ansatz at uniformly random parameters (Phase 4 data). Solid, "
                "L = 1; dashed, L = 2 (hardware-efficient depth matched in parameter count).\n")


def main():
    d = load("phase5b_crossover")
    os.makedirs(OUT, exist_ok=True)
    crossover(d, "full", "phase5b_crossover")
    crossover(d, "none", "phase5b_crossover_nops")
    captions(d)
    gradvar(load("phase5b_gradvar"))


if __name__ == "__main__":
    main()
