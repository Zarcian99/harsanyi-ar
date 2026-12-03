"""
Figure: the treatment of a categorical variable, for the job of the client in Bank Marketing
(12 levels; seed 0, the 4000 fitting rows). (a) Share of clients who subscribe at each level, the
levels sorted by that share and numbered in that order. (b) The fitting rows sorted as in (a), one
level per line, the splits of the quantile grid, the cells they give and the baseline, the most
frequent level. Coding, grid and baseline are those of more_datasets.py.

    python experiments/figure_categorical.py
"""
from __future__ import annotations
import os
import warnings
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
warnings.simplefilter("ignore")
from common import fit_subsample, FIGURES, NFIT, ROOT
from more_datasets import load_more
from harsanyi_ar.ale import quantile_edges, cell_index, terrell_scott_bins
import dmkd_style

dmkd_style.apply()           # drawn at the printed size: 119 mm wide, lettering 8 pt

INK, BAR, CELL = "#1A1A1A", "0.68", "0.91"
VAR = "job"
# labels of job in sorted order, the order of its integer codes in data/more/bank.npz
# (prepare_more_datasets.py codes the labels of a categorical variable in sorted order)
LABELS = ("admin.", "blue-collar", "entrepreneur", "housemaid", "management", "retired",
          "self-employed", "services", "student", "technician", "unemployed", "unknown")

sp, cat_idx, b = load_more("bank")
j = sp.names.index(VAR)
assert j in cat_idx
raw = np.load(os.path.join(ROOT, "data", "more", "bank.npz"))["X"][:, j].astype(int)
code = sp.X[:, j].astype(int)                    # 0, 1, ... in the order of the mean of y
L = code.max() + 1
assert L == len(LABELS)
name = [LABELS[int(np.unique(raw[code == c]).item())] for c in range(L)]   # name of each code
tr = sp.idx_train
share = np.array([sp.ytr[code[tr] == c].mean() for c in range(L)])
assert np.all(np.diff(share) >= 0)

Xfit = sp.Ztr[fit_subsample(len(sp.Ztr), NFIT, 0)]
n = len(Xfit)
K = terrell_scott_bins(n)
z = Xfit[:, j]
levels = np.unique(sp.Ztr[:, j])                 # the standardised code of each level
count = np.array([np.sum(z == v) for v in levels])
start = np.concatenate([[0], np.cumsum(count)])  # rows of each level, the rows sorted by code
edges = quantile_edges(z, K)                     # the grid of the surrogate model
cell = cell_index(levels, edges)
base = int(np.flatnonzero(levels == b[j]).item())             # the most frequent level
split = np.arange(1, K) * (n - 1) / K + 0.5      # the inner quantiles, as positions among the rows
has = np.zeros(L, bool)
has[np.searchsorted(start, split, side="right") - 1] = True
# in this figure a level with a split starts a cell and a level without one joins the cell above
assert has[0] and np.array_equal(levels[has], edges[:-1])
print(f"{VAR}: {L} levels, K = {K}, {len(edges) - 1} cells; baseline: {name[base]}")
for m in range(len(edges) - 1):
    print(f"  cell {m}: " + ", ".join(name[c] for c in np.flatnonzero(cell == m)))

fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(dmkd_style.WIDTH, 50 * dmkd_style.MM), sharey=True,
                               layout="constrained", gridspec_kw={"width_ratios": [1, 2.6]})
y = np.arange(L)
h = 0.62
ax_a.barh(y, share, height=h, color=BAR, lw=0)
ax_a.set_yticks(y, [f"{name[c]}  {c}" for c in range(L)])
ax_a.set_xlim(0, 0.32)
ax_a.set_xticks([0, 0.1, 0.2, 0.3])
ax_a.set_xlabel("share who subscribe")

for m in range(0, len(edges) - 1, 2):            # the cells, shaded alternately
    rows = np.flatnonzero(cell == m)
    ax_b.axhspan(rows[0] - 0.5, rows[-1] + 0.5, color=CELL, lw=0, zorder=0)
for c in range(L):                               # each level at its place among the sorted rows
    ax_b.add_patch(Rectangle((start[c], c - h / 2), count[c], h, fc=BAR if has[c] else "white",
                             ec="none" if has[c] else BAR, lw=0.6, zorder=2))
ax_b.vlines(split, -0.5, L - 0.5, color="0.78", lw=0.4, zorder=1)          # one every n/K rows
on = np.searchsorted(start, split, side="right") - 1                       # the level of each split
ax_b.vlines(split, on - h / 2 - 0.12, on + h / 2 + 0.12, color=INK, lw=0.8, zorder=3)
ax_b.text(start[base + 1] + 0.012 * n, base, "most frequent level: the baseline", ha="left",
          va="center", color=INK, zorder=4)
ax_b.set_xlim(0, n)
ax_b.set_xticks([])
ax_b.set_xlabel(f"the {n} fitting rows, sorted as in (a)")
for ax, tag in ((ax_a, "(a)"), (ax_b, "(b)")):
    ax.set_ylim(L - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.set_title(tag, loc="left")
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
out = os.path.join(FIGURES, "fig_categoricas.pdf")
fig.savefig(out, dpi=600); fig.savefig(out.replace(".pdf", ".png"), dpi=170)
print("saved", out)
