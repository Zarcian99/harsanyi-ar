"""
Figure: error against the known target as n grows, in standard deviations of f (root of the
mean square difference over the test points and the fitting samples) (results/known_truth_n.npz, from known_truth_n.py),
surrogate model and ALE of order <= 2, on the four functions of tab:ar where the two differ and neither
is exact.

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

fig, axes = plt.subplots(2, 2, figsize=(dmkd_style.WIDTH, 82 * dmkd_style.MM), sharex=True, layout="constrained")
for ax, (rho, name, title) in zip(axes.ravel(), PANELS):
    for est, label, color, lw in LINES:
        ax.plot(NS, [np.sqrt(S[(rho, name, n, est)][0]) for n in NS], color=color, lw=lw, marker="o", ms=2.6,
                label=label)                # root of mse / Var f: in standard deviations of f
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
for ax in axes[-1]:
    ax.set_xlabel("fitting points, $n$")
    ax.tick_params(axis="x", labelrotation=45)
fig.supylabel("error, in standard deviations of $\\hat f$")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="outside upper center", ncols=2)
out = os.path.join(FIGURES, "fig_error_n.pdf")
fig.savefig(out)
print(out)
