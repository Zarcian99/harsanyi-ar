"""
Figure of Section 3.1 (fig_acumulacion.pdf): accumulation of the increments on the grid of a pair,
equations (ap_ale_acum) and (ap_ale_interp).

(a) increments Delta_C on the cells --stack at u--> (b) nu at the node u
--every node--> (c) nu on the nodes --multilinear--> (d) nu between the nodes.
Panels are states, arrows are operations. One view, one colour rule, one node u.
Every cell of the box [u0, u] carries a number in (a) and the same number in the stack of (b).

Schematic data: a uniform 5 x 5 grid. The 12 increments of the box have two decimals, so the
printed sums are exact (+4.50 - 3.02 = nu(u) = 1.48); the other cells come from a smooth function.

Format of Data Mining and Knowledge Discovery: 119 mm wide, the four panels in 2 x 2 so that
the numbers on the pieces can be set at 8 pt (in one row of four they would print at about 5 pt).

    python experiments/figure_accumulation.py
"""
from __future__ import annotations
import os
import sys
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import FancyArrowPatch

from common import FIGURES
import dmkd_style

dmkd_style.apply()
MM, FS = dmkd_style.MM, dmkd_style.FONT

BLUE, VERM, INK, GHOST = "#0072B2", "#D55E00", "#1A1A1A", "#9A9A9A"
CMAP = LinearSegmentedColormap.from_list("sign", [VERM, "#F4F4F4", BLUE])
DASH = (0, (3, 1.6))
HALO = [pe.withStroke(linewidth=2.2, foreground="white")]

# ------------------------------------------------------------------ data
z = np.linspace(-2.0, 2.0, 6); K = len(z) - 1               # schematic uniform grid
iu, ju = 4, 3                                               # node u = (z_4, z_3)


def g0(x, y):
    return np.sin(1.4 * x) * np.sin(1.4 * y) + 0.5 * np.cos(1.1 * x) * np.sin(0.9 * y + 0.6)


D = np.array([[0.6 * (g0(z[a+1], z[b+1]) - g0(z[a], z[b+1]) - g0(z[a+1], z[b]) + g0(z[a], z[b]))
               for b in range(K)] for a in range(K)])
D[:iu, :ju] = np.array([[-0.40,  0.75,  0.50],              # cells of [u0, u]: every piece visible,
                        [-0.47,  0.63,  0.86],              # two decimals, so the printed sums are exact;
                        [-0.62,  0.55,  1.21],              # negatives on the front row and right column
                        [-0.52, -0.44, -0.57]])
NU = np.zeros((K + 1, K + 1)); NU[1:, 1:] = D.cumsum(0).cumsum(1)   # accumulation
u = (z[iu], z[ju]); nu_u = NU[iu, ju]

# numbering: along x_j, then x_l, from u0; positives 1..6, negatives 7..12
order = [(a, b) for b in range(ju) for a in range(iu)]
pos_cells = [c for c in order if D[c] > 0]; neg_cells = [c for c in order if D[c] < 0]
num = {c: k + 1 for k, c in enumerate(pos_cells)}
num.update({c: len(pos_cells) + k + 1 for k, c in enumerate(neg_cells)})
P = sum(D[c] for c in pos_cells); N = -sum(D[c] for c in neg_cells)
assert np.isclose(nu_u, P - N) and round(round(P, 2) - round(N, 2), 2) == round(nu_u, 2)


def nu_interp(X, Y):                                         # multilinear interpolation
    ia = np.clip(np.searchsorted(z, X, side="right") - 1, 0, K - 1)
    ib = np.clip(np.searchsorted(z, Y, side="right") - 1, 0, K - 1)
    tx = (X - z[ia]) / (z[ia+1] - z[ia]); ty = (Y - z[ib]) / (z[ib+1] - z[ib])
    return ((1-tx)*(1-ty)*NU[ia, ib] + tx*(1-ty)*NU[ia+1, ib]
            + (1-tx)*ty*NU[ia, ib+1] + tx*ty*NU[ia+1, ib+1])


# ------------------------------------------------------------------ layout (millimetres)
FIG_W, FIG_H = 119.0, 160.0
SIDE = 62.0                                                  # side of the square of each 3D panel
COLS = (0.0, 59.5)                                           # left edges of the two columns
ROWS = (90.5, 10.4)                                          # bottom edges: (a)-(b), (c)-(d)
HEAD_Y = (155.5, 75.4)                                       # header lines: above each row of panels
TX = (19.0, 71.0)                                            # left edges of the titles of the two columns
ZOOM = 1.02                                                  # size of the 3D boxes in their squares
LABELPAD = -12                                               # x_j and x_l beside the edges of the floor
VIEW = dict(elev=38, azim=-124)
ZNU = 1.60       # height of the nu box (b, c, d): the smallest piece of (b) holds its 8 pt number
ZA = 1.45        # height of the box of (a): the numbers on the tops of neighbouring prisms stay apart

fig = plt.figure(figsize=(FIG_W * MM, FIG_H * MM))


def rect(x_mm, y_mm, w_mm, h_mm):
    return [x_mm / FIG_W, y_mm / FIG_H, w_mm / FIG_W, h_mm / FIG_H]


axs = [fig.add_axes(rect(COLS[c], ROWS[r], SIDE, SIDE), projection="3d", computed_zorder=False)
       for r in (0, 1) for c in (0, 1)]
ax1, ax2, ax3, ax4 = axs


def clean(ax, zlim, zlabel, zticks=None, zaspect=0.95):
    ax.set_proj_type("ortho"); ax.view_init(**VIEW); ax.patch.set_alpha(0.0)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor((1, 1, 1, 0)); axis.pane.set_edgecolor((1, 1, 1, 0))   # no pane edges
        axis._axinfo["grid"]["linewidth"] = 0.0
        axis.set_rotate_label(False)
    ax.set_xticks(z); ax.set_yticks(z); ax.set_xticklabels([]); ax.set_yticklabels([])
    ax.set_xlim(z[0], z[-1]); ax.set_ylim(z[0], z[-1]); ax.set_zlim(*zlim)
    ax.set_zticks(zticks if zticks is not None else [])
    ax.set_xlabel(r"$x_j$", labelpad=LABELPAD, rotation=0)
    ax.set_ylabel(r"$x_\ell$", labelpad=LABELPAD, rotation=0)
    ax.set_zlabel("")
    ax.tick_params(axis="z", pad=-2.5)
    ax.text(z[0], z[-1], zlim[1] * 1.03, zlabel, ha="center", va="bottom", fontsize=FS, zorder=990)
    # same size of the floor in every panel: matplotlib normalises the aspect by its norm
    ax.set_box_aspect((1, 1, zaspect), zoom=ZOOM * np.hypot(np.sqrt(2), zaspect) / np.hypot(np.sqrt(2), 0.95))


bx = [z[0], u[0], u[0], z[0], z[0]]; by = [z[0], z[0], u[1], u[1], z[0]]


def floor(ax, zo, fill=True, tint_cells=False):
    if fill:
        ax.add_collection3d(mpl.collections.PolyCollection(
            [[(z[0], z[0]), (z[-1], z[0]), (z[-1], z[-1]), (z[0], z[-1])]],
            facecolors=[(1, 1, 1, 0.45)], edgecolors="none", zorder=zo), zs=0, zdir="z")
    if tint_cells:
        polys, cols = [], []
        for (a, b) in order:
            polys.append([(z[a], z[b]), (z[a+1], z[b]), (z[a+1], z[b+1]), (z[a], z[b+1])])
            cols.append((*mpl.colors.to_rgb(BLUE if D[a, b] > 0 else VERM), 0.28))
        ax.add_collection3d(mpl.collections.PolyCollection(
            polys, facecolors=cols, edgecolors="none", zorder=zo + 1), zs=0, zdir="z")
    else:
        ax.add_collection3d(mpl.collections.PolyCollection(
            [list(zip(bx, by))], facecolors=[(0.1, 0.1, 0.1, 0.08)], edgecolors="none", zorder=zo + 1),
            zs=0, zdir="z")
    for t in z:
        ax.plot([t, t], [z[0], z[-1]], [0, 0], color="#CDCDCD", lw=0.5, zorder=zo + 2)
        ax.plot([z[0], z[-1]], [t, t], [0, 0], color="#CDCDCD", lw=0.5, zorder=zo + 2)
    ax.plot(bx, by, [0]*5, color=INK, lw=0.85, ls=DASH, zorder=zo + 3)


def mark(ax, x, y, zz, s, zo=950):
    ax.scatter([x], [y], [zz], s=s, color=INK, depthshade=False, zorder=zo)


def lab(ax, x, y, zz, txt, ha="left", va="bottom", box=True, zo=960, color=INK, halo=False):
    kw = dict(bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.9)) if box else {}
    if halo:
        kw["path_effects"] = HALO
    ax.text(x, y, zz, txt, ha=ha, va=va, fontsize=FS, zorder=zo, color=color, **kw)


def u0_label(ax, right=True):
    mark(ax, z[0], z[0], 0, 8)
    lo, hi = ax.get_zlim()
    if right:
        lab(ax, z[0] + 0.22, z[0] - 0.02, -0.03 * (hi - lo), r"$\mathbf{u}_{0,S}$", ha="left", va="top",
            box=False, halo=True)
    else:
        lab(ax, z[0], z[0], -0.07 * (hi - lo), r"$\mathbf{u}_{0,S}$", ha="center", va="top", box=False,
            halo=True)


def shade(c, f):
    r = np.array(mpl.colors.to_rgb(c))
    return tuple(np.clip(r * f if f <= 1 else r + (1 - r) * (f - 1), 0, 1))


def faces_of(base, alpha=1.0):
    return [(*shade(base, f), alpha) for f in (0.55, 1.28, 0.88, 0.88, 0.72, 0.72)]   # -z,+z,-y,+y,-x,+x


az = np.deg2rad(VIEW["azim"]); cam = np.array([np.cos(az), np.sin(az)])
far_first = lambda pts: sorted(pts, key=lambda p: p[0] * cam[0] + p[1] * cam[1])

# ------------------------------------------------------------------ (a) increments, numbered
zr = 1.25 * np.abs(D).max()
clean(ax1, (-zr, zr), r"$\Delta_C$", zticks=[-1, 0, 1], zaspect=ZA)
wpr = 0.56 * (z[1] - z[0]); cx = 0.5 * (z[:-1] + z[1:])


def prism(a, b, zo):
    d = D[a, b]; inside = a < iu and b < ju
    lo, h = (0.0, d) if d >= 0 else (d, -d)
    if inside:
        faces, edge = faces_of(BLUE if d > 0 else VERM), (0, 0, 0, 0.40)
    else:
        faces, edge = [(*mpl.colors.to_rgb(GHOST), 0.10)] * 6, (0.45, 0.45, 0.45, 0.20)
    ax1.bar3d(cx[a] - wpr/2, cx[b] - wpr/2, lo, wpr, wpr, h, color=faces, shade=False,
              edgecolor=edge, linewidth=0.5, zorder=zo)


cells = far_first([(cx[a], cx[b], a, b) for a in range(K) for b in range(K)])
for zo, (_, _, a, b) in enumerate(cells, start=10):
    if D[a, b] < 0:
        prism(a, b, zo)
floor(ax1, 60)
for zo, (_, _, a, b) in enumerate(cells, start=100):
    if D[a, b] >= 0:
        prism(a, b, zo)
SHIFT = {12: (0.12, -0.12)}       # 12 on the visible part of its top face, clear of the 3 in front of it
for (a, b), k in num.items():                                # the number on the top face of each piece
    dx, dy = SHIFT.get(k, (0.0, 0.0))
    ax1.text(cx[a] + dx, cx[b] + dy, max(D[a, b], 0.0), str(k), ha="center", va="center", fontsize=FS,
             color=INK, zorder=970)
mark(ax1, u[0], u[1], 0, 10)
lab(ax1, u[0] + 0.15, u[1] + 0.15, 0.02, r"$\mathbf{u}$", box=False, halo=True)
u0_label(ax1, right=False)

# ------------------------------------------------------------------ (b) the signed sum at u
nz = (-0.32 * P, 1.10 * P)                                   # nu scale shared by (b), (c), (d)
clean(ax2, nz, r"$\nu$", zaspect=ZNU)
floor(ax2, 5, fill=False, tint_cells=True)
ax2.quiver(z[0] + 0.25, z[0] + 0.25, 0.0, u[0] - z[0] - 0.55, u[1] - z[0] - 0.55, 0.0,
           color=INK, lw=0.8, arrow_length_ratio=0.12, zorder=40)
wc = 0.55                                                    # stacks along x_j on the line x_l = u_l
xo = u[0] - 0.95                                             # negative pieces
xb = u[0] - 1.95                                             # positive pieces
yc = u[1]


def piece(xc, z0, h, base, k, zo):
    f = faces_of(base); f[2], f[4] = f[4], f[2]                # -y face (the numbered one) darker
    ax2.bar3d(xc - wc/2, yc - wc/2, z0, wc, wc, h, color=f, shade=False,
              edgecolor=(1, 1, 1, 0.95), linewidth=0.6, zorder=zo)
    ax2.text(xc, yc - wc/2 - 0.02, z0 + h/2, str(k), ha="center", va="center", fontsize=FS,
             color="white", zorder=zo + 50)


level = 0.0
for i, c in enumerate(pos_cells):                            # up: 1..6
    piece(xb, level, D[c], BLUE, num[c], 100 + i); level += D[c]
for i, c in enumerate(neg_cells):                            # down: 7..12 (drawn bottom-up: lower first)
    piece(xo, level + D[c], -D[c], VERM, num[c], 120 + len(neg_cells) - i); level += D[c]
assert np.isclose(level, nu_u)
# guides, under the pieces and only in the gaps: both tops at the same height; the descent ends at nu(u)
guide = dict(color="0.55", lw=0.5, ls=DASH, zorder=90)
ax2.plot([xb + wc/2, xo - wc/2], [yc, yc], [P, P], **guide)
ax2.plot([xo + wc/2, u[0]], [yc, yc], [nu_u, nu_u], **guide)
ax2.plot([u[0], u[0]], [u[1], u[1]], [0, nu_u], color=INK, lw=1.3, zorder=310)
mark(ax2, u[0], u[1], nu_u, 15, zo=320); mark(ax2, u[0], u[1], 0, 10, zo=320)
lab(ax2, xb - wc/2 - 0.22, yc, P, rf"$+{P:.2f}$", ha="right", va="center", color=BLUE, box=False)   # beside
lab(ax2, xo + wc/2 + 0.12, yc, P, rf"$-{N:.2f}$", ha="left", va="center", color=VERM, box=False)    # the tops
lab(ax2, u[0] + 0.12, u[1] + 0.05, nu_u, rf"$\nu(\mathbf{{u}})={nu_u:.2f}$", ha="left", va="bottom")
u0_label(ax2)

# ------------------------------------------------------------------ (c) nu on the nodes
clean(ax3, nz, r"$\nu$", zaspect=ZNU)
floor(ax3, 5, fill=False)
nodes = far_first([(z[a], z[b], a, b) for a in range(K + 1) for b in range(K + 1)])
for zo, (x, y, a, b) in enumerate(nodes, start=20):
    v = NU[a, b]
    if (a, b) == (iu, ju) or (a, b) == (0, 0):
        continue
    col = INK if v == 0 else (BLUE if v > 0 else VERM)
    ax3.plot([x, x], [y, y], [0, v], color=col, lw=0.9, alpha=0.9, zorder=zo)
    ax3.scatter([x], [y], [v], s=5 if v != 0 else 2.5, color=col, depthshade=False, zorder=zo)
ax3.plot([u[0], u[0]], [u[1], u[1]], [0, nu_u], color=INK, lw=1.3, zorder=900)
mark(ax3, u[0], u[1], nu_u, 15); mark(ax3, u[0], u[1], 0, 10)
lx, ly, lz = u[0] + 0.12, u[1] - 0.12, nu_u + 1.75           # label in free space, with a leader
ax3.plot([u[0], lx], [u[1], ly], [nu_u, lz], color=INK, lw=0.5, zorder=930)
lab(ax3, lx, ly, lz, rf"$\nu(\mathbf{{u}})={nu_u:.2f}$", ha="left", va="bottom")
u0_label(ax3)

# ------------------------------------------------------------------ (d) nu between the nodes
clean(ax4, nz, r"$\nu$", zaspect=ZNU)
floor(ax4, 1, fill=False)
ax4.plot([u[0], u[0]], [u[1], u[1]], [0, nu_u], color=INK, lw=1.0, zorder=8)
xs = np.linspace(z[0], z[-1], 101); XX, YY = np.meshgrid(xs, xs, indexing="ij"); ZZ = nu_interp(XX, YY)
lim = np.abs(NU).max()
fc = CMAP(TwoSlopeNorm(vcenter=0.0, vmin=-lim, vmax=lim)(ZZ)); fc[..., 3] = 0.66
ax4.plot_surface(XX, YY, ZZ, facecolors=fc, rstride=2, cstride=2, linewidth=0,
                 antialiased=False, shade=False, zorder=10)
for t in z:
    ax4.plot(np.full_like(xs, t), xs, nu_interp(np.full_like(xs, t), xs), color=INK, lw=0.5, alpha=0.6, zorder=11)
    ax4.plot(xs, np.full_like(xs, t), nu_interp(xs, np.full_like(xs, t)), color=INK, lw=0.5, alpha=0.6, zorder=11)
Zx, Zy = np.meshgrid(z, z, indexing="ij")
ax4.scatter(Zx.ravel(), Zy.ravel(), NU.ravel(), s=2.5, color=INK, depthshade=False, zorder=12)
mark(ax4, u[0], u[1], nu_u, 15); mark(ax4, u[0], u[1], 0, 10)
ax4.plot([u[0], lx], [u[1], ly], [nu_u, lz], color=INK, lw=0.5, zorder=930)
lab(ax4, lx, ly, lz, rf"$\nu(\mathbf{{u}})={nu_u:.2f}$", ha="left", va="bottom")
u0_label(ax4)

# ------------------------------------------------------------------ headers: states and operations
# Two lines, one above each row of panels. The operation between (b) and (c) opens the second line.
TITLES = (r"(a) increments $\Delta_C$", r"(b) $\nu$ at the node $\mathbf{u}$",
          r"(c) $\nu$ on the nodes", r"(d) $\nu$ between nodes")
OPS = (r"stack at $\mathbf{u}$", r"every node", r"multilinear")
renderer = fig.canvas.get_renderer()


def put_title(x_mm, y_mm, txt):
    t = fig.text(x_mm / FIG_W, y_mm / FIG_H, txt, ha="left", va="center", fontsize=FS)
    bb = t.get_window_extent(renderer).transformed(fig.transFigure.inverted())
    return bb.x0 * FIG_W, bb.x1 * FIG_W


def put_arrow(x0_mm, x1_mm, y_mm, txt):
    fig.add_artist(FancyArrowPatch((x0_mm / FIG_W, y_mm / FIG_H), (x1_mm / FIG_W, y_mm / FIG_H),
                                   transform=fig.transFigure, arrowstyle="-|>", mutation_scale=6,
                                   lw=0.7, color=INK))
    fig.text(0.5 * (x0_mm + x1_mm) / FIG_W, (y_mm + 1.2) / FIG_H, txt, ha="center", va="bottom",
             fontsize=FS)


ya, yc_ = HEAD_Y
a0, a1 = put_title(TX[0], ya, TITLES[0]); b0, b1 = put_title(TX[1], ya, TITLES[1])
put_arrow(a1 + 1.5, b0 - 1.5, ya, OPS[0])
c0, c1 = put_title(TX[0], yc_, TITLES[2]); d0, d1 = put_title(TX[1], yc_, TITLES[3])
put_arrow(1.0, c0 - 1.5, yc_, OPS[1])
put_arrow(c1 + 1.5, d0 - 1.5, yc_, OPS[2])

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(FIGURES, "fig_acumulacion.pdf")
    fig.savefig(out, dpi=600)
    print(f"saved {out}: {FIG_W:.0f} x {FIG_H:.0f} mm | +{P:.2f} - {N:.2f} = nu(u) = {nu_u:.2f} | numbers:",
          {k: f"{D[c]:+.2f}" for c, k in sorted(num.items(), key=lambda t: t[1])})
