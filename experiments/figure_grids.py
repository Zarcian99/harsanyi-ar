"""
Figure: where the M models of the averaged surrogate model place the edges of their grids, in levels of the
quantile, for K = 4 intervals and M = 3 models so that the edges can be told apart. The m-th model has its
edges at the minimum (level 0), the quantiles of levels (i + (m - 1) / M) / K, i = 0, ..., K - 1, and the
maximum (level 1): the levels come from harsanyi_ar.ale.quantile_edges, applied to a variable whose values
are its own levels. Last row: the edges of the M grids together, the levels j / (M K).

    python experiments/figure_grids.py
"""
from __future__ import annotations
import os
from fractions import Fraction
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import FIGURES
from harsanyi_ar.ale import quantile_edges
import dmkd_style

dmkd_style.apply()           # drawn at its printed size: 119 mm wide, lettering 8 pt

K, M = 4, 3
BLUE = "#1f5fa8"             # the blue of the surrogate model in the other figures
z = np.linspace(0.0, 1.0, 100001)                           # a variable equal to its level
grids = [quantile_edges(z, K, shift=m / M) for m in range(M)]
union = np.unique(np.round(np.concatenate(grids), 9))
assert np.allclose(union, np.arange(M * K + 1) / (M * K))   # together: the grid of M K intervals

MM = dmkd_style.MM
fig, ax = plt.subplots(figsize=(dmkd_style.WIDTH, 34 * MM))
fig.subplots_adjust(left=0.165, right=0.985, top=0.97, bottom=0.25)
rows = [(M - m, rf"model $m={m + 1}$", g, BLUE) for m, g in enumerate(grids)] + [(0, "all three", union, "0.2")]
for level in union:                                         # guides through the rows
    ax.plot([level, level], [-0.35, M + 0.35], color="0.88", lw=0.5, zorder=0)
for y, label, edges, color in rows:
    ax.plot([0, 1], [y, y], color=color, lw=0.8, zorder=1)
    ax.plot(np.repeat(edges, 3), np.tile([y - 0.27, y + 0.27, np.nan], len(edges)), color=color, lw=1.4, zorder=2)
    ax.text(-0.03, y, label, ha="right", va="center")
step = 1 / (M * K)                                          # the shift from one model to the next
y = M - 0.5
ax.annotate("", xy=(1 / K + step, y), xytext=(1 / K, y), arrowprops=dict(arrowstyle="->", color="0.2", lw=0.7, shrinkA=0, shrinkB=0))
ax.text(1 / K + step + 0.012, y, r"$1/(MK)$", ha="left", va="center")
ax.set_xlim(-0.005, 1.005)
ax.set_ylim(-0.5, M + 0.5)
ax.set_yticks([])
ticks = np.arange(K + 1) / K
ax.set_xticks(ticks, [str(Fraction(int(i), K)) for i in range(K + 1)])
ax.set_xlabel("level of the quantile")
for sp in ("top", "right", "left"):
    ax.spines[sp].set_visible(False)
ax.tick_params(axis="x", length=2.5)
out = os.path.join(FIGURES, "fig_rejillas.pdf")
fig.savefig(out, dpi=600); fig.savefig(out.replace(".pdf", ".png"), dpi=170)
print("saved", out)
