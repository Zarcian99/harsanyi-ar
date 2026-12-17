"""
Order-2 surrogate model, eq. (subrogado) of the paper with k = 2:

    f~(x) = f(baseline) + kappa + sum_i [d_i + AR_i](x_i) + sum_{i<j} [d_ij + AR_ij](x_i, x_j).

Its components are its own Harsanyi dividends at the baseline, eq. (componente):

    c_S(x_S) = sum_{T subset of S} (-1)^{|S| - |T|} f~(x_[T]) = d_S(x_S) + AR_[S](x_S),
    AR_[S](x_S) = sum_{T subset of S} (-1)^{|S| - |T|} sum_U AR_U(x_[T]),

and f~(x) = f(baseline) + kappa + sum_S c_S.

  d_S    Harsanyi dividends, computed exactly from the model (dividends.py).
  AR_S   accumulated-residual correction, estimated once on the fitting sample, inside
         the support of the data, with empirical-Bayes shrinkage (ale.py, shrinkage.py).
  kappa  intercept correction, eq. (kappa_est): mean over the fitting sample of
         r^k - sum_S AR_S, i.e. of f minus the anchored surrogate.

A component vanishes as soon as one of its variables is at the baseline: c_j(x_j) is the change
in the surrogate prediction when x_j alone moves from the baseline, and c_ij what the two change
together beyond that. The same components give the global effects (as functions of x_S), the
local attribution (evaluated at x) and the Shapley values of the surrogate, eq. (shapley), in
which a variable at its baseline value receives zero.

The correction accumulates finite differences of the residual, so only predict() is
required, whatever the model.
"""
from __future__ import annotations
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np

from .numerics import sum_terms, r2_score, mean_1d
from .dividends import compute_dividends, truncated_prediction, all_pairs
from .ale import (quantile_edges, cell_index, build_ar1, build_ar2, AR1Curve, AR2Surface,
                  terrell_scott_bins, bilinear)

Pair = Tuple[int, int]
Predict = Callable[[np.ndarray], np.ndarray]


class _SurrogateBase:
    """
    n_bins : bins per variable of the quantile grid, common to every order. None (default)
             applies the rule of Terrell & Scott (1985), K = ceil((2n)^(1/3)) with n the
             size of the fitting sample (ale.terrell_scott_bins); an integer fixes it.
    shrink : Fay-Herriot shrinkage of the cell increments (shrinkage.py). Off by default: it
             trades variance for bias, which pays only when the differences of the model vary
             strongly within the cells (tree ensembles) and flattens the corrections in the
             tails (Section "Practical effect of the optional design choices").
    local  : how the dividend of a component is evaluated at a new point (Section "Cost").
             "exact" (default): recomputed at x, eq. (dividendo), 1 + d + d(d-1)/2 evaluations
             of the model per point; the component d_S + AR_S is then the same function the
             global plots draw, evaluated exactly at x. "interpolate": evaluated at the nodes
             of the grid of S during the fit (the baseline is added as a node) and interpolated
             multilinearly between them, like the correction; explaining then costs no
             evaluation of the model, at a price in fidelity where the dividends are curved
             between nodes (on California, 0.03 to 0.07 of R^2).
    reanchor : True (default): the components are the Harsanyi dividends of the surrogate,
             d_S + AR_[S], eq. (componente). False: d_S + AR_S, which add up to the same prediction
             but vanish only when all their variables are at the baseline.
    categorical : indices of the categorical variables, coded as numbers (None, the default: none).
             Their grid has one node per level present in the fitting sample, instead of the
             quantile grid, so the correction of every level is estimated and none is interpolated;
             the levels are taken in the order of their codes. The baseline coordinate of a
             categorical variable should be one of its levels (the mode), so that the masked points
             are valid inputs of the model.
    grid_shift : fraction of a bin, in [0, 1), by which the inner edges of the quantile grids move up
             (ale.quantile_edges): one number, or one per variable. 0 (default): the plain quantile
             grids. AveragedSurrogate gives each of its models a different shift.
    n_models : surrogate models averaged (Section "Averaging over Baselines and Grids"). 1 (default): the
             surrogate model above, one fit. M > 1: a weighted mean of M surrogate models fitted on the
             same sample (averaged.py), the m-th with a row of that sample drawn at random as its baseline
             and with its quantile grids moved up by (m - 1) / M of a bin. The weights are those with the
             smallest squared error on the fitting sample. It takes M fits and, per point, the
             evaluations of the models with a weight above zero. The components are the Harsanyi
             dividends of the weighted mean at `baseline`, kappa is its value at the baseline minus
             f(baseline), and every method below reads it. The M models and their weights are in
             `averaged.models` and `averaged.weights`.
             Needs local="exact", reanchor=True and grid_shift=0, the defaults.
    seed   : seed of the draw of those M rows.
    """

    def __init__(self, predict: Predict, baseline, n_bins: Optional[int] = None,
                 tau2_method: str = "adm", shrink: bool = False, fit_intercept: bool = True,
                 local: str = "exact", reanchor: bool = True, categorical=None, grid_shift=0.0,
                 n_models: int = 1, seed: int = 0):
        self._predict_model: Predict = lambda A: np.asarray(predict(A), float).ravel()
        self.baseline = np.asarray(baseline, float).ravel()
        self.d = self.baseline.size
        self.categorical = frozenset(int(j) for j in (categorical or ()))
        self.grid_shift = np.broadcast_to(np.asarray(grid_shift, float), (self.d,)).copy()
        if np.any(self.grid_shift < 0.0) or np.any(self.grid_shift >= 1.0):
            raise ValueError("grid_shift must be in [0, 1)")
        self.n_bins_spec: Optional[int] = None if n_bins is None else int(n_bins)
        self.n_bins: Optional[int] = self.n_bins_spec      # resolved in fit()
        self.tau2_method = tau2_method
        self.shrink = bool(shrink)
        self.fit_intercept = bool(fit_intercept)
        if local not in ("interpolate", "exact"):
            raise ValueError("local must be 'interpolate' or 'exact'")
        self.local = local
        self.reanchor = bool(reanchor)
        self.n_models, self.seed = int(n_models), int(seed)
        if self.n_models < 1:
            raise ValueError("n_models must be at least 1")
        if self.n_models > 1 and (local != "exact" or not self.reanchor or np.any(self.grid_shift != 0.0)):
            raise ValueError("n_models > 1 needs local='exact', reanchor=True and grid_shift=0")
        self.averaged = None                                 # the AveragedSurrogate, when n_models > 1
        self.ar1_masked: Dict[int, AR1Curve] = {}            # AR_[j], the correction of each order-one component
        self.div1_nodes: Dict[int, np.ndarray] = {}          # d_j at the nodes of the grid of x_j
        self.div2_nodes: Dict[Pair, np.ndarray] = {}         # d_ij at the nodes of the grid of (x_i, x_j)
        self.pairs: List[Pair] = all_pairs(self.d)
        self.ar1: Dict[int, AR1Curve] = {}
        self.ar2: Dict[Pair, AR2Surface] = {}
        self.kappa = 0.0
        self.residual_fit: Optional[np.ndarray] = None       # f - f~ at the fitting rows, kept by fit()
        self.f0 = float(self._predict_model(self.baseline[None, :])[0])
        self._fitted = False

    # ------------------------------------------------------------------ fit
    def _fit_corrections(self, Xfit: np.ndarray) -> None:
        raise NotImplementedError

    def fit(self, Xfit):
        Xfit = np.asarray(Xfit, float)
        self.n_bins = terrell_scott_bins(Xfit.shape[0]) if self.n_bins_spec is None else self.n_bins_spec
        if self.n_models > 1:
            return self._fit_averaged(Xfit)
        self._fit_corrections(Xfit)
        self._fold_corrections()
        if self.local == "interpolate":
            self._fit_node_dividends()
        self._fitted = True
        self.kappa = 0.0
        self.residual_fit = None
        if self.fit_intercept:
            gap = self._predict_model(Xfit) - self.predict_anchored(Xfit)
            self.kappa = mean_1d(gap)
            self.residual_fit = gap - self.kappa             # f - f~ at the fitting rows
        return self

    def _fit_averaged(self, Xfit: np.ndarray):
        """n_models > 1: the weighted mean of n_models surrogate models, each with a row of the fitting
        sample as its baseline and its own grid, read at the baseline of this one."""
        from .averaged import AveragedSurrogate              # averaged.py is built on this module
        rows = np.random.RandomState(self.seed).permutation(len(Xfit))[:self.n_models]
        self.averaged = AveragedSurrogate(self._predict_model, self.baseline, Xfit[rows], fixed=sorted(self.categorical),
                                          n_bins=self.n_bins_spec, tau2_method=self.tau2_method, shrink=self.shrink,
                                          fit_intercept=self.fit_intercept, categorical=sorted(self.categorical)).fit(Xfit)
        self.kappa = self.averaged.intercept - self.f0
        self._fitted = True
        return self

    def _fold_corrections(self) -> None:
        """Corrections of the components, eq. (componente): the transformation (dividendo) applied
        to the sum of the corrections, AR_[S](x_S) = sum_{T subset of S} (-1)^{|S| - |T|} sum_U AR_U(x_[T]).
        With k = 2, and since AR_S(baseline) = 0,
            AR_[ij](x_i, x_j) = AR_ij(x_i, x_j) - AR_ij(x_i, b_j) - AR_ij(b_i, x_j),
            AR_[j](x_j)       = AR_j(x_j) + sum_{l != j} AR_jl(x_j, b_l).
        The re-anchored surface (ap_ale_anclaje) vanishes on the two axes through the baseline, so
        AR_jl(x_j, b_l) is minus the curve that (ap_ar_centrado) discounted from it along x_j.
        Hence AR_[ij] is that surface, as it stood before the discount, and AR_[j] is AR_j minus the
        curves discounted from the pairs of j, all of them on the nodes of x_j."""
        b = self.baseline
        for j in range(self.d):
            x, v = self.ar1[j].nodes_x, self.ar1[j].nodes_v.copy()
            for (p, q), ar in self.ar2.items():
                disc = ar.disc_i if j == p else ar.disc_j if j == q else None
                if disc is not None:
                    assert np.array_equal(disc.nodes_x, x)
                    v -= disc.nodes_v
            self.ar1_masked[j] = AR1Curve(x, v, float(np.interp(b[j], x, v)))

    def _node(self, value: float):
        """The baseline coordinate is a grid node only in the interpolated mode, where the
        components must be exact there; the default grids are the plain quantile grids."""
        return float(value) if self.local == "interpolate" else None

    def _edges(self, j: int, z: np.ndarray) -> np.ndarray:
        """Grid of variable j on the fitting sample: the quantile grid, or one node per level
        when j is categorical."""
        if j in self.categorical:
            levels = np.unique(z)
            return levels if levels.size >= 2 else np.array([z.min(), z.max() + 1e-9])
        return quantile_edges(z, self.n_bins, self._node(self.baseline[j]), self.grid_shift[j])

    def _fit_node_dividends(self) -> None:
        """Dividends at the nodes of the grids, for the interpolated evaluation: d_j at the
        K+1 nodes of x_j and d_ij at the (K+1)^2 nodes of (x_i, x_j), eq. (dividendo)."""
        b = self.baseline
        f1 = {}
        for j in range(self.d):
            nodes = self.ar1[j].nodes_x
            P = np.tile(b, (nodes.size, 1)); P[:, j] = nodes
            f1[j] = self._predict_model(P)
            self.div1_nodes[j] = f1[j] - self.f0
        for (i, j) in self.pairs:
            ni, nj = self.ar2[(i, j)].ni, self.ar2[(i, j)].nj
            GI, GJ = np.meshgrid(ni, nj, indexing="ij")
            P = np.tile(b, (GI.size, 1)); P[:, i] = GI.ravel(); P[:, j] = GJ.ravel()
            fij = self._predict_model(P).reshape(GI.shape)
            self.div2_nodes[(i, j)] = fij - f1[i][:, None] - f1[j][None, :] + self.f0

    def _check(self):
        if not self._fitted:
            raise RuntimeError("surrogate not fitted: call fit(Xfit) first")

    # ----------------------------------------------------------- components
    def _correction_1(self, j: int, z: np.ndarray) -> np.ndarray:
        """What the correction adds to the dividend of j: AR_[j] (AR_j if reanchor=False)."""
        return self.ar1_masked[j](z) if self.reanchor else self.ar1[j](z)

    def _correction_2(self, p: Pair, zi: np.ndarray, zj: np.ndarray) -> np.ndarray:
        """What the correction adds to the dividend of the pair p: AR_[ij], the re-anchored surface
        (ap_ale_anclaje) (AR_ij if reanchor=False)."""
        return self.ar2[p].raw(zi, zj) if self.reanchor else self.ar2[p].evaluate(zi, zj)

    def corrections(self, X):
        """What the correction adds to each dividend at X: order one (N, d), order two (N, P)."""
        self._check()
        X = np.asarray(X, float)
        if self.averaged is not None:
            _, d1, d2, _ = compute_dividends(self._predict_model, X, self.baseline)
            _, a1, a2, _ = self.averaged.components(X)
            return a1 - d1, a2 - d2
        c1 = np.column_stack([self._correction_1(j, X[:, j]) for j in range(self.d)])
        c2 = (np.column_stack([self._correction_2(p, X[:, p[0]], X[:, p[1]]) for p in self.pairs])
              if self.pairs else np.zeros((len(X), 0)))
        return c1, c2

    def components(self, X):
        """f(baseline), order-one components (N, d), order-two components (N, P), pairs."""
        self._check()
        X = np.asarray(X, float)
        if self.averaged is not None:
            _, a1, a2, pairs = self.averaged.components(X)
            return self.f0, a1, a2, pairs
        if self.local == "exact":
            f0, d1, d2, pairs = compute_dividends(self._predict_model, X, self.baseline)
        else:
            f0, pairs = self.f0, self.pairs
            d1 = np.column_stack([np.interp(X[:, j], self.ar1[j].nodes_x, self.div1_nodes[j]) for j in range(self.d)])
            d2 = (np.column_stack([bilinear(self.ar2[p].ni, self.ar2[p].nj, self.div2_nodes[p], X[:, p[0]], X[:, p[1]])
                                   for p in pairs]) if pairs else np.zeros((len(X), 0)))
        c1, c2 = self.corrections(X)
        return f0, d1 + c1, d2 + c2, pairs

    # ----------------------------------------------------------- prediction
    def predict_anchored(self, X) -> np.ndarray:
        """Surrogate without the intercept correction (value f(baseline) at the baseline)."""
        f0, c1, c2, _ = self.components(X)
        terms = [np.full(c1.shape[0], f0)]
        terms += [c1[:, i] for i in range(c1.shape[1])]
        terms += [c2[:, p] for p in range(c2.shape[1])]
        return sum_terms(terms)

    def predict(self, X) -> np.ndarray:
        """Surrogate prediction f~(x), eq. (subrogado) without h^k."""
        if self.averaged is not None:
            return self.averaged.predict(X)
        return self.predict_anchored(X) + self.kappa

    def predict_dividends_only(self, X) -> np.ndarray:
        """Truncation f^k(x): dividends of order <= 2, no correction, eq. (truncamiento)."""
        return truncated_prediction(self._predict_model, X, self.baseline)

    # -------------------------------------------------------------- fidelity
    def fidelity(self, X) -> float:
        """R^2 between the surrogate and the model it explains."""
        return r2_score(self._predict_model(np.asarray(X, float)), self.predict(X))

    def fidelity_anchored(self, X) -> float:
        return r2_score(self._predict_model(np.asarray(X, float)), self.predict_anchored(X))

    def fidelity_dividends_only(self, X) -> float:
        return r2_score(self._predict_model(np.asarray(X, float)), self.predict_dividends_only(X))

    # ------------------------------------------------------ local explanation
    def explain_local(self, X) -> dict:
        """
        intercept  : f(baseline) + kappa
        order1     : (N, d)  components of order one
        order2     : {(i, j): (N,)}  components of order two
        shapley    : (N, d)  phi_j = order1_j + 1/2 sum_{l != j} order2_jl, eq. (shapley)
        prediction : (N,)    intercept + sum_j phi_j
        residual   : (N,)    f(x) - prediction, what the surrogate leaves unexplained at x
        """
        f0, c1, c2, pairs = self.components(X)
        shap = c1.copy()
        for p, (i, j) in enumerate(pairs):
            shap[:, i] += 0.5 * c2[:, p]
            shap[:, j] += 0.5 * c2[:, p]
        intercept = f0 + self.kappa
        pred = sum_terms([np.full(c1.shape[0], intercept)]
                         + [c1[:, i] for i in range(c1.shape[1])]
                         + [c2[:, p] for p in range(c2.shape[1])])
        residual = self._predict_model(np.asarray(X, float)) - pred
        return {"intercept": intercept, "f0": f0, "kappa": self.kappa,
                "order1": c1, "order2": {pairs[p]: c2[:, p] for p in range(len(pairs))},
                "shapley": shap, "prediction": pred, "residual": residual}

    # ---------------------------------------------------------- global effects
    def effect_1d(self, j: int, grid: np.ndarray):
        """Order-one global effect on a grid of x_j: (dividend d_j, component of j)."""
        self._check()
        grid = np.asarray(grid, float)
        P = np.tile(self.baseline, (grid.size, 1))
        P[:, j] = grid
        dj = self._predict_model(P) - self.f0
        if self.averaged is not None:
            return dj, self.averaged.components(P)[1][:, j]
        return dj, dj + self._correction_1(j, grid)

    def effect_2d(self, i: int, j: int, grid_i: np.ndarray, grid_j: np.ndarray):
        """Order-two global effect, the component of the pair, on the mesh grid_i x grid_j.
        Returns an array of shape (len(grid_j), len(grid_i))."""
        self._check()
        GI, GJ = np.meshgrid(np.asarray(grid_i, float), np.asarray(grid_j, float))
        n = GI.size
        pij = np.tile(self.baseline, (n, 1)); pij[:, i] = GI.ravel(); pij[:, j] = GJ.ravel()
        key = (i, j) if i < j else (j, i)
        if self.averaged is not None:
            return self.averaged.components(pij)[2][:, self.pairs.index(key)].reshape(GI.shape)
        pi = np.tile(self.baseline, (n, 1)); pi[:, i] = GI.ravel()
        pj = np.tile(self.baseline, (n, 1)); pj[:, j] = GJ.ravel()
        dij = (self._predict_model(pij) - self._predict_model(pi)
               - self._predict_model(pj) + self.f0)
        return (dij + self._correction_2(key, pij[:, key[0]], pij[:, key[1]])).reshape(GI.shape)


class HarsanyiARSurrogate(_SurrogateBase):
    """
    The correction accumulates finite differences of the residual across the corners of
    each grid cell, eq. (ap_ale_incr). Works with non-differentiable models (tree
    ensembles); only predict: (N, d) -> (N,) is required.
    """

    def _fit_corrections(self, Xfit: np.ndarray) -> None:
        b = self.baseline
        N, d = Xfit.shape
        # order 1: difference of r^k = f - f^k across the cell, D_j r = r(z+, x_-j) - r(z-, x_-j).
        # Only the dividends that contain j change with x_j, so (finite-difference form of
        # eq. (ap_deriv_cerrada) with k = 2)
        #   D_j r^k = D_j f(x) + (d - 2) D_j f(x_[j]) - sum_{l != j} D_j f(x_[jl]),
        # i.e. 2 (d + 1) model evaluations per point and variable.
        for j in range(d):
            edges = self._edges(j, Xfit[:, j])
            idx = cell_index(Xfit[:, j], edges)
            up, lo = edges[idx + 1], edges[idx]

            def diff_j(rest: np.ndarray) -> np.ndarray:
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
        # order 2: second difference of r^k across the four corners. Every dividend of
        # f^k other than d_ij has zero second difference in (x_i, x_j), so
        #   D2 r^k = D2 f(., x_-ij) - D2 f(., baseline_-ij).
        for (i, j) in self.pairs:
            ei = self._edges(i, Xfit[:, i])
            ej = self._edges(j, Xfit[:, j])
            iid, jid = cell_index(Xfit[:, i], ei), cell_index(Xfit[:, j], ej)
            ui, li, uj, lj = ei[iid + 1], ei[iid], ej[jid + 1], ej[jid]

            def second_difference(rest: np.ndarray) -> np.ndarray:
                out = np.zeros(N)
                for ai, aj, sign in ((ui, uj, 1.0), (ui, lj, -1.0), (li, uj, -1.0), (li, lj, 1.0)):
                    Y = rest.copy(); Y[:, i] = ai; Y[:, j] = aj
                    out += sign * self._predict_model(Y)
                return out

            second = second_difference(Xfit) - second_difference(np.tile(b, (N, 1)))
            self.ar2[(i, j)] = build_ar2(i, j, Xfit[:, i], Xfit[:, j], ei, ej, iid, jid, second,
                                         b[i], b[j], self.tau2_method, self.shrink)
