"""
Figure: how often each of four explanations of order two is the closest to the model, by group of cases.
Above, the highest fidelity (within 0.001); below, the local attributions closest to the exact Shapley
values of the model (within 0.005 in distance). Share of the cases of each group, written on each bar
in %; a missing bar is 0 and a tie counts for each explanation. Groups separated by dotted lines and
named on top. Data sets and random problems from shapley_agreement.py, larger data sets from
more_datasets.py, with the rules of their summaries.

    python experiments/figure_agreement.py
"""
from __future__ import annotations
import os
import warnings
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
warnings.simplefilter("ignore")
from common import FIGURES
import shapley_agreement as sa
import more_datasets as md
import dmkd_style

dmkd_style.apply()           # drawn at the printed size: 119 mm wide, lettering 8 pt

METHODS = ("dividends", "ALE", "surrogate", "EBM")       # the two parts, their combination, the distillation
LABEL = {"surrogate": "surrogate model", "EBM": "EBM", "ALE": "ALE", "dividends": "dividends alone"}
COLOR = {"dividends": "0.55",        # the grey of the dividend in the figure of the order-one effects
         "ALE": "C2",                # as in the error and cost figures
         "surrogate": "#1f5fa8",     # the blue of the effects figures
         "EBM": "#d1622b"}           # the orange of the effects figures
FID_TIE, ATTR_TIE = 0.001, 0.005

# data sets and random problems: {case: {method: (distance, fidelity)}}
C = sa.case_values()
rho = lambda c: C[c]["_"]["rho"]
rnd = [c for c in C if c.startswith("random")]
small = {"data sets": [c for c in C if not c.startswith("random")],
         "random, weak": [c for c in rnd if rho(c) < sa.RHO_SPLIT],
         "random, strong, xgb": [c for c in rnd if rho(c) >= sa.RHO_SPLIT and c.endswith("xgb")],
         "random, strong, net": [c for c in rnd if rho(c) >= sa.RHO_SPLIT and c.endswith("net")]}


def wins_small(cases):
    fid = {m: 0 for m in METHODS}
    att = {m: 0 for m in METHODS}
    for c in cases:
        for m in METHODS:
            fid[m] += C[c][m][1] >= max(C[c][q][1] for q in METHODS) - FID_TIE
            att[m] += C[c][m][0] <= min(C[c][q][0] for q in METHODS) + ATTR_TIE
    return fid, len(cases), att, len(cases)


# larger data sets: fidelity by seed (table_values) and distance by seed (attribution_values), means
T, A = md.table_values(), md.attribution_values()


def wins_large(w):
    fid = {m: 0 for m in METHODS}
    att = {m: 0 for m in METHODS}
    nf = na = 0
    for (ds, ww), (V, _) in T.items():
        if ww != w:
            continue
        nf += 1
        mean = {m: float(np.mean(list(V[m].values()))) for m in METHODS}
        for m in METHODS:
            fid[m] += mean[m] >= max(mean.values()) - FID_TIE
    for (ds, ww), R in A.items():
        if ww != w:
            continue
        na += 1
        mean = {m: float(np.mean([r[m] for r in R.values()])) for m in METHODS}
        for m in METHODS:
            att[m] += mean[m] <= min(mean.values()) + ATTR_TIE
    return fid, nf, att, na


GROUPS = [("California,\ncancer, Wine", wins_small(small["data sets"])),
          (rf"$\rho<{sa.RHO_SPLIT}$", wins_small(small["random, weak"])),
          (rf"$\rho>{sa.RHO_SPLIT}$" + "\nXGBoost", wins_small(small["random, strong, xgb"])),
          (rf"$\rho>{sa.RHO_SPLIT}$" + "\nnetwork", wins_small(small["random, strong, net"])),
          ("XGBoost", wins_large("xgb")),
          ("network", wins_large("net"))]
FAMILIES = [("random problems", 1, 3), ("larger data sets", 4, 5)]     # label, first and last group
for name, (fid, nf, att, na) in GROUPS:
    print(f"{name.replace(chr(10), ' '):34s} fidelity of {nf:2d}: " + "  ".join(f"{m} {fid[m]}" for m in METHODS)
          + f"   attributions of {na:2d}: " + "  ".join(f"{m} {att[m]}" for m in METHODS))

MM = dmkd_style.MM
H = 87.5                                                   # height in mm; every position below in mm from the bottom
fig = plt.figure(figsize=(dmkd_style.WIDTH, H * MM))
left, right = 11.5, 1.0
axw = 119 - left - right
rect = lambda y0, h: [left / 119, y0 / H, axw / 119, h / H]
head = fig.add_axes(rect(72.5, 14))
axes = [fig.add_axes(rect(41, 27), sharex=head), fig.add_axes(rect(8, 27), sharex=head)]
x = np.arange(len(GROUPS))
wd = 0.21
DIV = dict(color="0.6", lw=0.7, ls=(0, (1, 2)))           # dotted lines between groups
for ax, part, title in ((axes[0], 0, "highest fidelity"), (axes[1], 2, "local attributions closest to the exact Shapley values")):
    for i, m in enumerate(METHODS):
        share = [100 * g[part][m] / g[part + 1] for _, g in GROUPS]
        xs = x + (i - 1.5) * wd
        ax.bar(xs, share, width=wd * 0.86, color=COLOR[m], lw=0, label=LABEL[m], zorder=2)
        for xi, v in zip(xs, share):
            if v > 0:
                ax.text(xi, v + 2, f"{int(v + 0.5)}", ha="center", va="bottom", color="0.15", zorder=3)
    for b in x[:-1] + 0.5:
        ax.axvline(b, **DIV, zorder=1)
    ax.set_xlim(-0.5, len(GROUPS) - 0.5)
    ax.set_ylim(0, 118)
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
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4,
           frameon=False, handlelength=1.0, columnspacing=1.6)
out = os.path.join(FIGURES, "fig_parecido.pdf")
fig.savefig(out, dpi=600); fig.savefig(out.replace(".pdf", ".png"), dpi=170)
print("saved", out)
