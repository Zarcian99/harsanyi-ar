"""
Figure: how often each explanation of order two is the closest to the model, by group of cases.
Above, the highest fidelity (within 0.001); below, the local attributions closest to the exact Shapley
values of the model (within 0.005 in distance). Share of the cases of each group, written on each bar
in %; a missing bar is 0 and a tie counts for each explanation. Five explanations are compared with each
other: the dividends alone, ALE, the surrogate model and two distillations, the EBM and XGBoost with trees
of depth two. The hatched bar is the averaged surrogate model in the place of the surrogate model in that
comparison, so that each of the two versions is measured against the same four alternatives. Groups separated by dotted lines and named on top. Data
sets and random problems from shapley_agreement.py, larger data sets from more_datasets.py, with the
rules of their summaries.

    python experiments/figure_agreement.py
"""
from __future__ import annotations
import os
import warnings
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
warnings.simplefilter("ignore")
from common import FIGURES
import shapley_agreement as sa
import more_datasets as md
import dmkd_style

dmkd_style.apply()           # drawn at the printed size: 119 mm wide, lettering 8 pt

METHODS = ("dividends", "ALE", "surrogate", "EBM", "XGB2")    # the two parts, their combination, the distillations
PLACE = ("dividends", "ALE", "averaged", "EBM", "XGB2")       # the averaged surrogate model in the place of the surrogate model
BARS = ("dividends", "ALE", "surrogate", "averaged", "EBM", "XGB2")
LABEL = {"surrogate": "surrogate model", "averaged": "averaged surrogate model", "EBM": "EBM", "ALE": "ALE",
         "dividends": "dividends alone", "XGB2": "XGBoost, depth two"}
COLOR = {"dividends": "0.55",        # the grey of the dividend in the figure of the order-one effects
         "ALE": "C2",                # as in the error and cost figures
         "surrogate": "#1f5fa8",     # the blue of the effects figures
         "averaged": "#1f5fa8",      # the same blue, hatched
         "EBM": "#d1622b",           # the orange of the effects figures
         "XGB2": "#7a4e9c"}          # purple, apart from the other four
FID_TIE, ATTR_TIE = 0.001, 0.005


def wins(cases, tie, sign):
    """Cases in which each explanation is within `tie` of the best of its comparison (sign 1: the highest
    value, -1: the lowest): METHODS for the four, PLACE for the averaged surrogate model."""
    first = lambda V, m, names: sign * V[m] >= max(sign * V[q] for q in names) - tie
    return {m: sum(first(V, m, PLACE if m == "averaged" else METHODS) for V in cases) for m in BARS}, len(cases)


# data sets and random problems: {case: {method: (distance, fidelity)}}
C = sa.case_values()
rho = lambda c: C[c]["_"]["rho"]
rnd = [c for c in C if c.startswith("random")]
small = {"data sets": [c for c in C if not c.startswith("random")],
         "random, weak": [c for c in rnd if rho(c) < sa.RHO_SPLIT],
         "random, strong, xgb": [c for c in rnd if rho(c) >= sa.RHO_SPLIT and c.endswith("xgb")],
         "random, strong, net": [c for c in rnd if rho(c) >= sa.RHO_SPLIT and c.endswith("net")]}


def wins_small(cases):
    return (wins([{m: C[c][m][1] for m in BARS} for c in cases], FID_TIE, 1)
            + wins([{m: C[c][m][0] for m in BARS} for c in cases], ATTR_TIE, -1))


# larger data sets: fidelity by seed (table_values) and distance by seed (attribution_values), means
T, A = md.table_values(), md.attribution_values()


def wins_large(w):
    fid = [{m: float(np.mean(list(V[m].values()))) for m in BARS} for (ds, ww), (V, _) in T.items() if ww == w]
    att = [{m: float(np.mean([r[m] for r in R.values()])) for m in BARS} for (ds, ww), R in A.items() if ww == w]
    return wins(fid, FID_TIE, 1) + wins(att, ATTR_TIE, -1)


GROUPS = [("California,\ncancer, Wine", wins_small(small["data sets"])),
          (rf"$\rho<{sa.RHO_SPLIT}$", wins_small(small["random, weak"])),
          (rf"$\rho>{sa.RHO_SPLIT}$" + "\nXGBoost", wins_small(small["random, strong, xgb"])),
          (rf"$\rho>{sa.RHO_SPLIT}$" + "\nnetwork", wins_small(small["random, strong, net"])),
          ("XGBoost", wins_large("xgb")),
          ("network", wins_large("net"))]
FAMILIES = [("random problems", 1, 3), ("larger data sets", 4, 5)]     # label, first and last group
for name, (fid, nf, att, na) in GROUPS:
    print(f"{name.replace(chr(10), ' '):34s} fidelity of {nf:2d}: " + "  ".join(f"{m} {fid[m]}" for m in BARS)
          + f"   attributions of {na:2d}: " + "  ".join(f"{m} {att[m]}" for m in BARS))

MM = dmkd_style.MM
H = 87.5                                                   # height in mm; every position below in mm from the bottom
fig = plt.figure(figsize=(dmkd_style.WIDTH, H * MM))
left, right = 11.5, 1.0
axw = 119 - left - right
rect = lambda y0, h: [left / 119, y0 / H, axw / 119, h / H]
head = fig.add_axes(rect(72.5, 14))
axes = [fig.add_axes(rect(43, 25), sharex=head), fig.add_axes(rect(12, 25), sharex=head)]
x = np.arange(len(GROUPS))
wd = 0.15
MID = (len(BARS) - 1) / 2                                  # offset of the centre bar
YMAX = 118
DIGIT = 1.57 * len(GROUPS) / axw                           # width of a digit of 8 pt, in groups
LINE = 2.3 * YMAX / 25                                     # height of a number, in % of cases
HALO = [pe.withStroke(linewidth=1.5, foreground="white")]  # keeps a number clear of the dotted lines
DIV = dict(color="0.6", lw=0.7, ls=(0, (1, 2)))           # dotted lines between groups
for ax, part, title in ((axes[0], 0, "highest fidelity"), (axes[1], 2, "local attributions closest to the exact Shapley values")):
    share = {m: [100 * g[part][m] / g[part + 1] for _, g in GROUPS] for m in BARS}
    for i, m in enumerate(BARS):
        style = dict(hatch="//////", edgecolor="white") if m == "averaged" else {}
        ax.bar(x + (i - MID) * wd, share[m], width=wd * 0.86, color=COLOR[m], lw=0, label=LABEL[m], zorder=2, **style)
    for g in range(len(GROUPS)):                           # the numbers: neighbours with the same one share it
        v = [int(share[m][g] + 0.5) for m in BARS]
        placed, i = [], 0
        while i < len(BARS):
            j = i
            while j + 1 < len(BARS) and v[j + 1] == v[i]:
                j += 1
            if v[i] > 0:
                cx, half, y = g + ((i + j) / 2 - MID) * wd, DIGIT * len(str(v[i])) / 2, v[i] + 2
                while any(abs(cx - px) < half + ph and abs(y - py) < LINE for px, py, ph in placed):
                    y += LINE                              # one line up when it would run into the number on its left
                placed.append((cx, y, half))
                ax.text(cx, y, str(v[i]), ha="center", va="bottom", color="0.15", zorder=3, path_effects=HALO)
            i = j + 1
    for b in x[:-1] + 0.5:
        ax.axvline(b, **DIV, zorder=1)
    ax.set_xlim(-0.5, len(GROUPS) - 0.5)
    ax.set_ylim(0, YMAX)
    ax.set_yticks([0, 50, 100])
    ax.set_yticks([25, 75], minor=True)
    ax.tick_params(axis="y", which="minor", length=0)
    ax.set_ylabel("% of cases")
    ax.yaxis.grid(True, which="both", color="0.9", lw=0.5, zorder=0)
    ax.set_title(title, loc="left")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="x", length=0, labelbottom=False)
head.set_ylim(0, 1)
head.axis("off")
for xi, (name, _) in zip(x, GROUPS):
    head.text(xi, 0.04, name, ha="center", va="bottom", linespacing=1.1)
for name, i0, i1 in FAMILIES:
    head.plot([i0 - 0.42, i1 + 0.42], [0.74, 0.74], color="0.3", lw=0.6, solid_capstyle="butt")
    head.text((i0 + i1) / 2, 0.80, name, ha="center", va="bottom")
for b in x[:-1] + 0.5:
    family_edge = not any(i0 - 0.5 < b < i1 + 0.5 for _, i0, i1 in FAMILIES)
    head.plot([b, b], [0, 1 if family_edge else 0.68], **DIV)
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=3,
           frameon=False, handlelength=1.0, columnspacing=1.6)
out = os.path.join(FIGURES, "fig_parecido.pdf")
fig.savefig(out, dpi=600); fig.savefig(out.replace(".pdf", ".png"), dpi=170)
print("saved", out)
