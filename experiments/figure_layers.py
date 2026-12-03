"""
Figure of Section 3.1 (fig_capas.pdf): why the alternating sum (ap_ale_inversa) of nu over the
corners of a cell C returns its increment, one variable at a time.

Top view of the grid of a pair S = {j, l}.
Row 1: nu at the two upper corners in x_l; their difference along x_j is a layer of cells.
Row 2: the same at the two lower corners in x_l.
Right: the difference of the two layers along x_l leaves only C.

Format of Data Mining and Knowledge Discovery: 119 mm wide, lettering 8 pt (operators 12 pt).

    python experiments/figure_layers.py
"""
from __future__ import annotations
import os
import sys
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from common import FIGURES
import dmkd_style

dmkd_style.apply()
MM, FS, OPS = dmkd_style.MM, dmkd_style.FONT, 12          # lettering and size of the signs - and =

INK, BOX, KEEP = "#1A1A1A", "#D6D6D6", "#009E73"          # cells summed / cells that remain
K = 5                                                     # cells per axis (as in fig_acumulacion)
cj, cl = 2, 2                                             # the cell C: column along x_j, row along x_l

X = (0.0, 7.6, 15.2)                                       # columns of the 2 x 3 block
YT, YB = 8.3, 0.6                                          # rows: z^+_l (top), z^-_l (bottom)
up, lo = cl + 1, cl                                        # upper / lower node index along x_l
right, left = cj + 1, cj                                   # upper / lower node index along x_j
xb = X[2] + K + 0.6                                        # bracket grouping the two layers
xc, yc = xb + 3.0, (YT + YB + K) / 2 - K / 2               # the result: only C
XLIM, YLIM = (-2.0, xc + K + 0.2), (-1.8, YT + K + 2.0)          # what is drawn, and little more

# drawn at its printed size: 119 mm wide, the height that keeps one unit square
WIDTH = dmkd_style.WIDTH
HEIGHT = WIDTH * (YLIM[1] - YLIM[0]) / (XLIM[1] - XLIM[0])
fig = plt.figure(figsize=(WIDTH, HEIGHT))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_axis_off(); ax.set_aspect("equal")


def grid(x0, y0, cells, fill, corner=None, label=None, u0=False, axes_names=False):
    for (a, b) in cells:                                  # shaded cells
        ax.add_patch(Rectangle((x0 + a, y0 + b), 1, 1, facecolor=fill, edgecolor="none", zorder=1))
    for t in range(K + 1):                                # grid lines
        ax.plot([x0 + t, x0 + t], [y0, y0 + K], color="#B5B5B5", lw=0.5, zorder=2)
        ax.plot([x0, x0 + K], [y0 + t, y0 + t], color="#B5B5B5", lw=0.5, zorder=2)
    ax.add_patch(Rectangle((x0 + cj, y0 + cl), 1, 1, facecolor="none", edgecolor=INK, lw=1.3, zorder=4))
    ax.plot([x0], [y0], "o", ms=3.2, color=INK, zorder=5)                  # u0
    if corner is not None:                                                 # the node of the box
        ax.plot([x0 + corner[0]], [y0 + corner[1]], "o", ms=3.2, color=INK, zorder=5)
    if label:
        ax.text(x0 + K / 2, y0 - 0.55, label, ha="center", va="top", fontsize=FS)
    if u0:
        ax.text(x0 - 0.15, y0 - 0.15, r"$\mathbf{u}_{0,S}$", ha="right", va="top", fontsize=FS)
    if axes_names:
        ax.annotate("", xy=(x0 + K + 0.9, y0 - 1.75), xytext=(x0 + K - 0.6, y0 - 1.75),
                    arrowprops=dict(arrowstyle="-|>", lw=0.6, color=INK, mutation_scale=6))
        ax.text(x0 + K + 1.0, y0 - 1.75, r"$x_j$", ha="left", va="center", fontsize=FS)
        ax.annotate("", xy=(x0 - 1.0, y0 + 1.6), xytext=(x0 - 1.0, y0 + 0.1),
                    arrowprops=dict(arrowstyle="-|>", lw=0.6, color=INK, mutation_scale=6))
        ax.text(x0 - 1.0, y0 + 1.75, r"$x_\ell$", ha="center", va="bottom", fontsize=FS)


def box(a_max, b_max):                                    # cells of the box from u0 to a node
    return [(a, b) for a in range(a_max) for b in range(b_max)]


def op(x, y, s, size=OPS):
    ax.text(x, y, s, ha="center", va="center", fontsize=size)


# row z^+_l
grid(X[0], YT, box(right, up), BOX, corner=(right, up), label=r"$\nu(z^{+}_j,z^{+}_\ell)$")
grid(X[1], YT, box(left, up), BOX, corner=(left, up), label=r"$\nu(z^{-}_j,z^{+}_\ell)$")
grid(X[2], YT, [(cj, b) for b in range(up)], KEEP)
# row z^-_l
grid(X[0], YB, box(right, lo), BOX, corner=(right, lo), label=r"$\nu(z^{+}_j,z^{-}_\ell)$",
     u0=True, axes_names=True)
grid(X[1], YB, box(left, lo), BOX, corner=(left, lo), label=r"$\nu(z^{-}_j,z^{-}_\ell)$")
grid(X[2], YB, [(cj, b) for b in range(lo)], KEEP)
for y0 in (YT, YB):
    op(X[0] + K + 1.3, y0 + K / 2, "−"); op(X[1] + K + 1.3, y0 + K / 2, "=")

# along x_l: top layer minus bottom layer
op(X[2] + K / 2, (YT + YB + K) / 2, "−")
ax.plot([xb, xb + 0.35, xb + 0.35, xb], [YT + K, YT + K, YB, YB], color=INK, lw=0.7)
op(xb + 1.45, yc + K / 2, "=")
grid(xc, yc, [(cj, cl)], KEEP, label=r"$\Delta_C$")

# what each difference does (the second title on two lines, so that it fits in the 119 mm)
ax.text((X[0] + X[2] + K) / 2, YT + K + 1.0, r"difference along $x_j$: two boxes, one layer apart",
        ha="center", va="bottom", fontsize=FS)
ax.text(xc + K / 2, yc + K + 1.0, "difference\n" r"along $x_\ell$", ha="center", va="bottom",
        fontsize=FS, linespacing=1.15)

ax.set_xlim(*XLIM); ax.set_ylim(*YLIM)

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(FIGURES, "fig_capas.pdf")
    fig.savefig(out, dpi=600)
    print(f"saved {out}: {WIDTH / MM:.1f} x {HEIGHT / MM:.1f} mm")
