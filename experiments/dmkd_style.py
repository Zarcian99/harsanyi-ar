"""
Figure style for Data Mining and Knowledge Discovery (Springer Nature, small format).

Every figure is drawn at the size at which it is printed, so that what is set here is what
the reader sees:
  - width 119 mm, the figure width of the journal (height at most 195 mm);
  - lettering of 8 pt, inside the 8-12 pt the journal asks for, in a sans-serif font
    (Helvetica or Arial is requested: Arial where it is installed, else a metric clone);
  - lines of at least 0.5 pt (the journal's minimum is 0.3 pt);
  - fonts embedded as TrueType, raster parts at 600 dpi.
Only the appearance changes: the data and the computations of each figure are untouched.
"""
from __future__ import annotations
import matplotlib as mpl

MM = 1 / 25.4                 # inches per millimetre
WIDTH = 119 * MM              # printed width of a full-width figure, in inches
FONT = 8                      # pt, every text element


def apply() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": FONT, "axes.titlesize": FONT, "axes.labelsize": FONT,
        "xtick.labelsize": FONT, "ytick.labelsize": FONT, "legend.fontsize": FONT,
        "figure.titlesize": FONT, "figure.labelsize": FONT,
        "axes.titlepad": 3.0, "axes.labelpad": 2.0,
        "axes.linewidth": 0.6, "grid.linewidth": 0.5,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.minor.width": 0.5, "ytick.minor.width": 0.5,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
        "xtick.major.pad": 2.0, "ytick.major.pad": 2.0,
        "lines.linewidth": 1.0, "patch.linewidth": 0.5, "hatch.linewidth": 0.5,
        "legend.frameon": False, "legend.handlelength": 1.8, "legend.borderaxespad": 0.3,
        "pdf.fonttype": 42, "savefig.dpi": 600,
    })
