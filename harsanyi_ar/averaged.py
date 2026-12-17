"""
Weighted mean of several order-2 surrogate models of the same model, read at one baseline.

In the population the prediction of the surrogate model does not depend on its baseline or on
its grid: it is ALE^2(f) (Proposition "objetivo"). In a sample both change it. M surrogate models
fitted on the same sample, the m-th with its own baseline b_m and its own grid, are M estimates of
the same function, and so is any weighted mean of them

    fbar(x) = sum_m w_m f~_m(x),      w_m >= 0,   sum_m w_m = 1.

The weights are those with the smallest squared distance between fbar and the model on the fitting
sample (convex_weights). They cost no evaluation of the model: each fit already has its residuals
there. A model with a weight of zero is not evaluated again.

fbar is a sum of functions of at most two variables, so its Harsanyi dividends at any baseline b
vanish above order two and add up to it, eq. (dividendo):

    c_S(x_S) = sum_{T subset of S} (-1)^{|S| - |T|} fbar(x_[T]),      fbar(x) = fbar(b) + sum_S c_S(x_S),

with x_[T] masked at b. These are the components of the averaged surrogate model. They vanish as soon as one
of their variables is at b, whatever the baselines of the M models, and they give its global
effects, its local attribution and its Shapley values as those of one surrogate model do.

The dividend is linear, so c_S is the weighted mean over the models of their dividends at b. For a model
with baseline a, truncation f^2_a and corrections A_j, A_jl, and writing f(., a) for f with the
coordinates not shown at a, those dividends are

    pair    f(x_j, x_l, a) - f(x_j, b_l, a) - f(b_j, x_l, a) + f(b_j, b_l, a)
            + A_jl(x_j, x_l) - A_jl(x_j, b_l) - A_jl(b_j, x_l) + A_jl(b_j, b_l),
    single  sum_{l != j} [f(x_j, b_l, a) - f(b_j, b_l, a)] - (d - 2) [f(x_j, a) - f(b_j, a)]
            + A_j(x_j) - A_j(b_j) + sum_{l != j} [A_jl(x_j, b_l) - A_jl(b_j, b_l)],

which takes d + 3 d (d - 1) / 2 evaluations of the model per point and model, against
1 + d + d (d - 1) / 2 for the prediction alone.
"""
from __future__ import annotations
from typing import Optional
import numpy as np

from .numerics import sum_terms, r2_score, fsum_1d
from .surrogate import HarsanyiARSurrogate, Predict

RIDGE = 1e-8        # of the mean squared residual, added to the diagonal: one minimizer when models coincide


def convex_weights(residuals) -> np.ndarray:
    """
    Weights w >= 0 that add up to one and minimize |residuals @ w|^2, for residuals of shape (n, M): the
    column m holds f - f~_m at n points, and residuals @ w is f minus the weighted mean of the M models.

    The objective is w' G w with G the Gram matrix of the columns, summed exactly. It is minimized by an
    active-set method: on the current support the minimizer with sum one solves a linear system, a weight
    that would turn negative leaves the support, and a model enters while its gradient is below that of
    the support. Equal weights if every residual is zero.
    """
    R = np.asarray(residuals, float)
    M = R.shape[1]
    G = np.empty((M, M))
    for a in range(M):
        for b in range(a, M):
            G[a, b] = G[b, a] = fsum_1d(R[:, a] * R[:, b])
    scale = float(np.trace(G)) / M
    if not scale > 0.0:
        return np.full(M, 1.0 / M)
    A = G / scale + RIDGE * np.eye(M)
    support = [int(np.argmin(np.diag(A)))]
    w = np.zeros(M)
    w[support[0]] = 1.0
    for _ in range(100 * M):
        z = np.linalg.solve(A[np.ix_(support, support)], np.ones(len(support)))
        z = z / z.sum()                                      # the minimizer on the support, sum one
        if np.all(z > 0.0):
            w = np.zeros(M)
            w[support] = z
            g = A @ w                                        # half the gradient: w' A w on the support
            rest = [m for m in range(M) if m not in support]
            if not rest:
                break
            m = min(rest, key=lambda k: g[k])
            if g[m] >= float(w @ g) - 1e-12:
                break
            support.append(m)
        else:                                                # towards z until a weight reaches zero
            ws = w[support]
            t = min(ws[i] / (ws[i] - z[i]) for i in range(len(support)) if z[i] <= 0.0)
            ws = ws + t * (z - ws)
            out = int(np.argmin(np.where(z <= 0.0, ws, np.inf)))
            ws[out] = 0.0
            w = np.zeros(M)
            w[support] = ws / ws.sum()
            support.pop(out)
    return w


def dividends_at(model: HarsanyiARSurrogate, X: np.ndarray, b: np.ndarray):
    """Harsanyi dividends at the baseline b of a fitted surrogate model, at the rows of X:
    its value at b, order one (N, d) and order two (N, P), the pairs in the order of model.pairs."""
    f, a, d, pairs = model._predict_model, model.baseline, model.d, model.pairs
    X = np.asarray(X, float)
    N = len(X)

    def at(cols, values):
        """f with the columns cols at the given values and the rest at a."""
        Z = np.tile(a, (N if np.ndim(values[0]) else 1, 1))
        for c, v in zip(cols, values):
            Z[:, c] = v
        return f(Z)

    f1x = np.column_stack([at([j], [X[:, j]]) for j in range(d)])           # f(x_j, a)
    f1b = np.array([at([j], [b[j]])[0] for j in range(d)])                  # f(b_j, a)
    c1 = -(d - 2) * (f1x - f1b[None, :])
    c2 = np.zeros((N, len(pairs)))
    value = float(f(a[None, :])[0]) * (d - 1) * (d - 2) / 2 - (d - 2) * f1b.sum()
    for p, (j, l) in enumerate(pairs):
        fxx = at([j, l], [X[:, j], X[:, l]])
        fxb = at([j, l], [X[:, j], np.full(N, b[l])])
        fbx = at([j, l], [np.full(N, b[j]), X[:, l]])
        fbb = at([j, l], [b[j], b[l]])[0]
        bj, bl = np.full(N, b[j]), np.full(N, b[l])
        axb = model._correction_2((j, l), X[:, j], bl)
        abx = model._correction_2((j, l), bj, X[:, l])
        abb = float(model._correction_2((j, l), bj[:1], bl[:1])[0])
        c2[:, p] = fxx - fxb - fbx + fbb + model._correction_2((j, l), X[:, j], X[:, l]) - axb - abx + abb
        c1[:, j] += fxb - fbb + axb - abb
        c1[:, l] += fbx - fbb + abx - abb
        value += fbb + abb
    for j in range(d):
        ab = float(model._correction_1(j, np.array([b[j]]))[0])
        c1[:, j] += model._correction_1(j, X[:, j]) - ab
        value += ab
    return value + model.kappa, c1, c2


class AveragedSurrogate:
    """
    predict   : the model, (N, d) -> (N,).
    baseline  : the baseline b at which the averaged surrogate model is decomposed.
    baselines : (M, d), the baselines of the M surrogate models, for instance rows of the fitting sample.
    shifts    : (M,), the shift of the quantile grids of each model, in bins (grid_shift of
                HarsanyiARSurrogate). None (default): m / M for the m-th model, so that the edges of the
                M grids are spread evenly. Zeros give every model the same grid.
    fixed     : indices of the variables whose grid is not shifted (None, the default: none). The
                categorical variables belong here: the edges of their grids are levels, and a shifted
                grid would put edges at levels with few rows.
    weights   : "fitted" (default): the weights of convex_weights on the fitting sample. "equal": 1 / M
                each, the plain mean. Or M numbers >= 0, used in proportion.
    options   : passed to every HarsanyiARSurrogate (n_bins, shrink, categorical, ...).

    After fit: `weights` (M,), `models` and `intercept`, the value at the baseline.
    """

    def __init__(self, predict: Predict, baseline, baselines, shifts=None, fixed=None, weights="fitted", **options):
        self._predict_model: Predict = lambda A: np.asarray(predict(A), float).ravel()
        self.baseline = np.asarray(baseline, float).ravel()
        self.baselines = np.atleast_2d(np.asarray(baselines, float))
        M, self.d = len(self.baselines), self.baseline.size
        self.shifts = np.arange(M) / M if shifts is None else np.asarray(shifts, float).ravel()
        if self.shifts.size != M:
            raise ValueError("one shift per baseline")
        if isinstance(weights, str):
            if weights not in ("fitted", "equal"):
                raise ValueError("weights must be 'fitted', 'equal' or M numbers")
            self.weights = np.full(M, 1.0 / M)
        else:
            self.weights = np.asarray(weights, float).ravel()
            if self.weights.size != M or np.any(self.weights < 0.0) or not self.weights.sum() > 0.0:
                raise ValueError("one weight >= 0 per baseline, not all zero")
            self.weights = self.weights / self.weights.sum()
        self._fit_weights = isinstance(weights, str) and weights == "fitted"
        moves = np.ones(self.d)
        moves[[int(j) for j in (fixed or ())]] = 0.0
        self.models = [HarsanyiARSurrogate(predict, a, grid_shift=s * moves, **options)
                       for a, s in zip(self.baselines, self.shifts)]
        self.pairs = self.models[0].pairs
        self.intercept: Optional[float] = None

    def residuals(self, Xfit) -> np.ndarray:
        """f - f~_m at the fitting rows, (n, M). Each fit keeps them when it estimates its intercept."""
        Xfit = np.asarray(Xfit, float)
        fx = None
        columns = []
        for model in self.models:
            r = model.residual_fit
            if r is None:
                fx = self._predict_model(Xfit) if fx is None else fx
                r = fx - model.predict(Xfit)
            columns.append(r)
        return np.column_stack(columns)

    def fit(self, Xfit):
        for model in self.models:
            model.fit(Xfit)
        if self._fit_weights:
            self.weights = convex_weights(self.residuals(Xfit))
        self.intercept = float(self.predict(self.baseline[None, :])[0])
        return self

    def _weighted(self):
        """The models with a weight above zero, with their weights."""
        return [(w, model) for w, model in zip(self.weights, self.models) if w > 0.0]

    def predict(self, X) -> np.ndarray:
        """Weighted mean of the predictions of the M models."""
        return sum_terms([w * model.predict(X) for w, model in self._weighted()])

    def fidelity(self, X) -> float:
        return r2_score(self._predict_model(np.asarray(X, float)), self.predict(X))

    def components(self, X):
        """Intercept fbar(b), order-one components (N, d), order-two components (N, P), pairs:
        the Harsanyi dividends of the averaged surrogate model at the baseline b."""
        X = np.asarray(X, float)
        parts = [(w, dividends_at(model, X, self.baseline)) for w, model in self._weighted()]
        return (sum(w * v for w, (v, _, _) in parts), sum_terms([w * c1 for w, (_, c1, _) in parts]),
                sum_terms([w * c2 for w, (_, _, c2) in parts]), self.pairs)

    def explain_local(self, X) -> dict:
        """As HarsanyiARSurrogate.explain_local, for the averaged surrogate model."""
        intercept, c1, c2, pairs = self.components(X)
        shap = c1.copy()
        for p, (i, j) in enumerate(pairs):
            shap[:, i] += 0.5 * c2[:, p]
            shap[:, j] += 0.5 * c2[:, p]
        pred = sum_terms([np.full(c1.shape[0], intercept)] + [c1[:, i] for i in range(c1.shape[1])]
                         + [c2[:, p] for p in range(c2.shape[1])])
        return {"intercept": intercept, "order1": c1, "order2": {pairs[p]: c2[:, p] for p in range(len(pairs))},
                "shapley": shap, "prediction": pred,
                "residual": self._predict_model(np.asarray(X, float)) - pred}

    def effect_1d(self, j: int, grid: np.ndarray) -> np.ndarray:
        """Order-one global effect of x_j on a grid of its values."""
        P = np.tile(self.baseline, (np.size(grid), 1))
        P[:, j] = grid
        return self.components(P)[1][:, j]
