"""
Figure: error against the known target as n grows, in standard deviations of f (root of the
mean square difference over the test points and the fitting samples) (results/known_truth_n.npz, from known_truth_n.py),
surrogate model and ALE of order <= 2, on the four functions of tab:ar where the two differ and neither
is exact, and on the random functions of known_truth_n.py --friedman (median over the functions, and the
band from the smallest to the largest error), in a panel as wide as the figure.

    python experiments/figure_error_n.py
"""
from __future__ import annotations
import ast
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import RESULTS, FIGURES
import dmkd_style

dmkd_style.apply()          # drawn at its printed size: 119 mm wide, lettering 8 pt

z = np.load(os.path.join(RESULTS, "known_truth_n.npz"))
S = {ast.literal_eval(str(k)): v for k, v in zip(z["keys"], z["values"])}
NS = sorted({k[2] for k in S})
PANELS = [(0.0, "order-3 cosine", "order-3 cosine"),
          (0.0, "softplus neural network", "softplus network"),
          (0.0, "step function", "step function"),
          (0.7, "additive + order 3", "additive + order 3, correlated")]
LINES = [("surrogate", "surrogate model", "C0", 1.3), ("ALE-2", "ALE of order $\\leq 2$", "C2", 1.0)]

FOLDER = os.path.join(RESULTS, "known_truth_n_friedman")
FR = [np.load(os.path.join(FOLDER, f)) for f in sorted(os.listdir(FOLDER)) if f.endswith(".npz")]
assert all(list(z["ns"]) == NS for z in FR)
EST = list(FR[0]["est"])

fig = plt.figure(figsize=(dmkd_style.WIDTH, 118 * dmkd_style.MM), layout="constrained")
grid = fig.add_gridspec(3, 2)
axes = [fig.add_subplot(grid[i, j]) for i in range(2) for j in range(2)] + [fig.add_subplot(grid[2, :])]
for k, ax in enumerate(axes):
    if k < 4:
        rho, name, title = PANELS[k]
    else:
        title = f"{len(FR)} random functions"
    for est, label, color, lw in LINES:
        if k < 4:
            y = [np.sqrt(S[(rho, name, n, est)][0]) for n in NS]   # root of mse / Var f: in standard deviations of f
        else:
            e = np.sqrt(np.array([z["res"][:, EST.index(est), 0] for z in FR]))     # functions x n
            y = np.median(e, axis=0)
            ax.fill_between(NS, e.min(axis=0), e.max(axis=0), color=color, alpha=0.18, lw=0)
        ax.plot(NS, y, color=color, lw=lw, marker="o", ms=2.6, label=label)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks(NS, [f"{n:,}".replace(",", " ") for n in NS])
    lo, hi = ax.get_ylim()                     # ticks at 1, 2 and 5 times a power of ten, written out
    pick = lambda ms: [m * 10.0 ** e for e in range(int(np.floor(np.log10(lo))), int(np.ceil(np.log10(hi))) + 1)
                       for m in ms if lo <= m * 10.0 ** e <= hi]
    ticks = pick((1, 2, 5))
    if len(ticks) < 3:                         # less than a decade: more ticks
        ticks = pick((1, 2, 3, 4, 5, 6, 8))
    if len(ticks) < 3:
        ticks = pick((1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8))
    ax.set_yticks(ticks, [np.format_float_positional(float(f"{t:.6g}"), trim="-") for t in ticks])
    ax.set_ylim(lo, hi)
    ax.minorticks_off()
    ax.set_title(title, loc="left")
    ax.grid(True, which="major", alpha=0.3)
for ax in axes[:4]:
    ax.tick_params(axis="x", labelbottom=False)
axes[4].set_xlabel("fitting points, $n$")
fig.supylabel("error, in standard deviations of $\\hat f$")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="outside upper center", ncols=2)
out = os.path.join(FIGURES, "fig_error_n.pdf")
fig.savefig(out)
print(out)
