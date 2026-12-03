"""
A coarser grid for the pairs: the corrections of order two estimated on a grid with fewer cells
than the product of the grids of the two variables, the order-one corrections unchanged.

By default every order uses the quantile grid of each variable with K = ceil((2n)^(1/3)) bins, so a pair has
K^2 cells (400 at n = 4000) and fewer fitting points per cell than a variable. Here the grid of a pair keeps one
node in every `step` of each variable (K/step bins per axis, K^2/step^2 cells); with step = 2 at n = 4000 that is
10 bins per axis, close to a K proportional to n^(1/4) for the pairs (8 at n = 4000).
Because the coarse nodes are nodes of the fine grid, the curves that the re-anchoring discounts from a pair along
each axis (piecewise linear on the coarse nodes) are the same functions on the fine nodes, and they move to the
order-one components exactly, as in the package (surrogate._fold_corrections).

Models and protocol of the table of bins (ablation.py, tab:ablacion_bins): California, XGBoost and the softplus
network, five seeds, fitting samples of n training rows; fidelity on the test set.

    python experiments/pair_bins.py            # results/pair_bins.txt and results/pair_bins.npz (~6 min)
"""
from __future__ import annotations
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import time
import warnings
import numpy as np

warnings.simplefilter("ignore")
from common import load, fit_subsample, mean_std, Tee, TAU2, SEEDS
from ablation import models
from harsanyi_ar import HarsanyiARSurrogate
from harsanyi_ar.ale import cell_index, build_ar1, build_ar2, AR1Curve

N_FITS = (1000, 4000, 16512)
STEPS = (1, 2, 4)


class PairGridSurrogate(HarsanyiARSurrogate):
    """The surrogate model with the grid of each pair coarsened: one node in every `step` of each axis."""

    def __init__(self, *a, step=1, **kw):
        super().__init__(*a, **kw)
        self.step = int(step)

    def _pair_edges(self, j, z):
        e = self._edges(j, z)
        if self.step == 1 or j in self.categorical:
            return e
        return np.unique(np.concatenate([e[::self.step], e[-1:]]))         # a subset of the nodes of the variable

    def _fit_corrections(self, Xfit):
        """HarsanyiARSurrogate._fit_corrections, with _pair_edges for the grids of the pairs."""
        b = self.baseline
        N, d = Xfit.shape
        for j in range(d):
            edges = self._edges(j, Xfit[:, j])
            idx = cell_index(Xfit[:, j], edges)
            up, lo = edges[idx + 1], edges[idx]

            def diff_j(rest):
                A = rest.copy(); A[:, j] = up
                B = rest.copy(); B[:, j] = lo
                return self._predict_model(A) - self._predict_model(B)

            base_rows = np.tile(b, (N, 1))
            diff = diff_j(Xfit) + (d - 2) * diff_j(base_rows)
            for l in range(d):
                if l != j:
                    masked = base_rows.copy(); masked[:, l] = Xfit[:, l]
                    diff = diff - diff_j(masked)
            self.ar1[j] = build_ar1(edges, idx, diff, b[j], self.tau2_method, self.shrink)
        for (i, j) in self.pairs:
            ei, ej = self._pair_edges(i, Xfit[:, i]), self._pair_edges(j, Xfit[:, j])
            iid, jid = cell_index(Xfit[:, i], ei), cell_index(Xfit[:, j], ej)
            ui, li, uj, lj = ei[iid + 1], ei[iid], ej[jid + 1], ej[jid]

            def second_difference(rest):
                out = np.zeros(N)
                for ai, aj, sign in ((ui, uj, 1.0), (ui, lj, -1.0), (li, uj, -1.0), (li, lj, 1.0)):
                    Y = rest.copy(); Y[:, i] = ai; Y[:, j] = aj
                    out += sign * self._predict_model(Y)
                return out

            second = second_difference(Xfit) - second_difference(np.tile(b, (N, 1)))
            self.ar2[(i, j)] = build_ar2(i, j, Xfit[:, i], Xfit[:, j], ei, ej, iid, jid, second,
                                         b[i], b[j], self.tau2_method, self.shrink)

    def _fold_corrections(self):
        """surrogate._fold_corrections, with the discounted curves read at the nodes of the variable (exact:
        the coarse nodes are among them and the curves are piecewise linear between the coarse nodes)."""
        b = self.baseline
        for j in range(self.d):
            x, v = self.ar1[j].nodes_x, self.ar1[j].nodes_v.copy()
            for (p, q), ar in self.ar2.items():
                disc = ar.disc_i if j == p else ar.disc_j if j == q else None
                if disc is not None:
                    assert np.all(np.isin(disc.nodes_x, x))
                    v -= np.interp(x, disc.nodes_x, disc.nodes_v)
            self.ar1_masked[j] = AR1Curve(x, v, float(np.interp(b[j], x, v)))


def check():
    """step = 1 gives the surrogate model of the package, to rounding."""
    sp = load("california")
    f = models(sp, "xgb")[0]
    Xfit = sp.Ztr[fit_subsample(len(sp.Ztr), 1000, 0)]
    a = HarsanyiARSurrogate(f, np.zeros(sp.d), None, TAU2).fit(Xfit).predict(sp.Zte[:500])
    c = PairGridSurrogate(f, np.zeros(sp.d), None, TAU2, step=1).fit(Xfit).predict(sp.Zte[:500])
    return float(np.max(np.abs(a - c)))


if __name__ == "__main__":
    out = Tee("pair_bins.txt")
    sp = load("california")
    store = {}
    out(f"step = 1 against the package: largest difference of the predictions {check():.1e}")
    out(f"seeds = {list(SEEDS)}; California; fidelity on the test set; the grid of each pair keeps one node in every step")
    out("of the grid of each variable (bins of a pair per axis: about K / step)")
    for which, label in (("xgb", "XGBoost"), ("net", "network")):
        preds = models(sp, which)
        out(f"\n== {label} ==")
        out(f"{'n':>6s} {'K':>3s} " + " ".join(f"{'step ' + str(s) + ' (' + 'pair bins' + ')':>26s}" for s in STEPS))
        for n in N_FITS:
            cells, t0 = [], time.time()
            for step in STEPS:
                fid, nb = [], []
                for seed in SEEDS:
                    Xfit = sp.Ztr[fit_subsample(len(sp.Ztr), n, seed)] if n < len(sp.Ztr) else sp.Ztr
                    sur = PairGridSurrogate(preds[seed], np.zeros(sp.d), None, TAU2, step=step).fit(Xfit)
                    fid.append(sur.fidelity(sp.Zte))
                    store[f"{which}:n{n}:step{step}:seed{seed}"] = fid[-1]
                    nb.append(np.mean([ar.ni.size - 1 for ar in sur.ar2.values()]))
                K = sur.n_bins
                cells.append(f"{mean_std(fid)} ({np.mean(nb):4.1f})")
            out(f"{n:6d} {K:3d} " + " ".join(f"{c:>26s}" for c in cells) + f"   ({time.time() - t0:.0f} s)")
    np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "pair_bins.npz"), **store)
