"""
Checks of the properties stated in the paper. Run with `pytest` or `python tests/test_pipeline.py`.
Needs numpy only.
"""
from __future__ import annotations
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from harsanyi_ar import HarsanyiARSurrogate, truncated_prediction
from harsanyi_ar.numerics import sum_terms, cumsum0

D = 4
cosine3 = lambda X: np.cos(X[:, 0]) * np.cos(X[:, 1]) * np.cos(X[:, 2])


def _fit(f, n=3000, seed=0, **kw):
    rs = np.random.RandomState(seed)
    Xfit, Xte = rs.normal(size=(n, D)), rs.normal(size=(2000, D))
    return HarsanyiARSurrogate(f, np.zeros(D), **kw).fit(Xfit), Xfit, Xte


def test_compensated_summation():
    assert sum_terms([np.array([1e16]), np.array([1.0]), np.array([-1e16]), np.array([1.0])])[0] == 2.0
    incr = np.full(10_000, 0.1)
    assert abs(cumsum0(incr)[-1] - 1000.0) < 1e-12


def test_terrell_scott_rule():
    """K = ceil((2n)^(1/3)), exact on cubes: 2n = 1000 gives 10, 2n = 1002 gives 11."""
    from harsanyi_ar.ale import terrell_scott_bins
    for n, k in ((4, 2), (142, 7), (455, 10), (500, 10), (501, 11), (4000, 20),
                 (16512, 33), (1_000_000, 126)):
        assert terrell_scott_bins(n) == k, (n, terrell_scott_bins(n))
    sur, Xfit, Xte = _fit(cosine3, n=4000)
    assert sur.n_bins == 20
    fixed = HarsanyiARSurrogate(cosine3, np.zeros(D), n_bins=20).fit(Xfit)
    assert np.array_equal(sur.predict(Xte), fixed.predict(Xte))


def test_dividends_exact_for_order_two():
    f = lambda X: 1.0 + X[:, 0] - 2 * X[:, 3] ** 2 + X[:, 0] * X[:, 1] + np.sin(X[:, 2]) * X[:, 3]
    X = np.random.RandomState(1).normal(size=(500, D))
    assert np.max(np.abs(truncated_prediction(f, X, np.zeros(D)) - f(X))) < 1e-12


def test_no_residual_no_correction():
    f = lambda X: X[:, 0] * X[:, 1] + X[:, 2] * X[:, 3]
    sur, _, Xte = _fit(f)
    assert abs(sur.kappa) < 1e-12 and sur.fidelity(Xte) > 1 - 1e-12


def test_components_vanish_at_baseline():
    sur, _, _ = _fit(cosine3)
    _, c1, c2, _ = sur.components(np.zeros((1, D)))
    assert np.max(np.abs(c1)) < 1e-12 and np.max(np.abs(c2)) < 1e-12


def test_reanchored_surface_vanishes_on_the_baseline_axes():
    """Eq. (ap_ale_anclaje): L_S vanishes as soon as one variable of S returns to the baseline."""
    sur, _, _ = _fit(cosine3)
    t, zero = np.linspace(-2, 2, 21), np.zeros(21)
    for surface in sur.ar2.values():
        assert np.max(np.abs(surface.raw(t, zero))) < 1e-12
        assert np.max(np.abs(surface.raw(zero, t))) < 1e-12


def test_pseudo_orthogonality_of_the_estimators():
    """Section "Discounting the lower orders": the estimated operators are pseudo-orthogonal
    exactly, whatever the dependence. The ALE curve along x_i of AR_ij, estimated on the
    fitting points as in eq. (ap_ar_centrado), is identically zero; so is the one along x_j."""
    from harsanyi_ar.ale import cell_index, ale_curve_of_surface
    rs = np.random.RandomState(4)
    Z = rs.normal(size=(3000, D)) @ np.linalg.cholesky(0.3 * np.eye(D) + 0.7 * np.ones((D, D))).T
    sur = HarsanyiARSurrogate(cosine3, np.zeros(D)).fit(Z)                # dependent inputs
    for (i, j), ar in sur.ar2.items():
        g = lambda a, b: ar.evaluate(a, b)
        ei, ej = ar.ni, ar.nj
        iid, jid = cell_index(Z[:, i], ei), cell_index(Z[:, j], ej)
        ci = ale_curve_of_surface(g, Z[:, i], Z[:, j], ei, iid, 0.0, along_first=True)
        cj = ale_curve_of_surface(g, Z[:, j], Z[:, i], ej, jid, 0.0, along_first=False)
        assert np.max(np.abs(ci.nodes_v)) < 1e-10 and np.max(np.abs(cj.nodes_v)) < 1e-10
        assert abs(ar(np.zeros((1, D)))[0]) < 1e-12


def test_interpolated_mode():
    """local='interpolate': the components are read from the grids, the baseline is a node so
    they vanish there, and a bilinear function is reproduced exactly inside the grid."""
    rs = np.random.RandomState(0)
    Xfit, Xte = rs.normal(size=(4000, D)), rs.normal(size=(2000, D))
    f = lambda X: X[:, 0] * X[:, 1] + X[:, 2] * X[:, 3]
    sur = HarsanyiARSurrogate(f, np.zeros(D), local="interpolate").fit(Xfit)
    f0, c1, c2, _ = sur.components(np.zeros((1, D)))
    assert np.max(np.abs(c1)) < 1e-12 and np.max(np.abs(c2)) < 1e-12
    inside = np.all((Xte >= Xfit.min(0)) & (Xte <= Xfit.max(0)), axis=1)
    assert sur.fidelity(Xte[inside]) > 1 - 1e-10


def test_efficiency_of_shapley_values():
    sur, _, Xte = _fit(cosine3)
    e = sur.explain_local(Xte[:50])
    assert np.max(np.abs(e["intercept"] + e["shapley"].sum(1) - sur.predict(Xte[:50]))) < 1e-12


def test_kappa_is_mean_corrected_residual():
    sur, Xfit, _ = _fit(cosine3)
    assert abs(np.mean(cosine3(Xfit) - sur.predict(Xfit))) < 1e-12
    assert abs(sur.kappa - np.mean(cosine3(Xfit) - sur.predict_anchored(Xfit))) < 1e-12


def test_correction_improves_under_independence():
    sur, _, Xte = _fit(cosine3)
    assert sur.fidelity(Xte) > sur.fidelity_dividends_only(Xte) + 0.2


def test_residual_differences_identity():
    """Eq. (ap_deriv_cerrada) with k = 2, in finite differences: the corrections built from
    evaluations of f at masked points coincide with those built from the residual
    r = f - f^k evaluated directly at the corners of the cells. Without shrinkage, whose
    numerical tau^2 search would amplify rounding differences of 1e-16 to 1e-10."""
    from harsanyi_ar.ale import quantile_edges, cell_index, build_ar1, build_ar2
    sur, Xfit, _ = _fit(cosine3, shrink=False)
    b = np.zeros(D)
    r = lambda A: cosine3(A) - truncated_prediction(cosine3, A, b)
    for j in range(D):
        edges = quantile_edges(Xfit[:, j], sur.n_bins)
        idx = cell_index(Xfit[:, j], edges)
        A, B = Xfit.copy(), Xfit.copy()
        A[:, j], B[:, j] = edges[idx + 1], edges[idx]
        direct = build_ar1(edges, idx, r(A) - r(B), b[j], sur.tau2_method, sur.shrink)
        assert np.max(np.abs(direct.nodes_v - sur.ar1[j].nodes_v)) < 1e-10
    for (i, j) in sur.pairs:
        ei, ej = quantile_edges(Xfit[:, i], sur.n_bins), quantile_edges(Xfit[:, j], sur.n_bins)
        iid, jid = cell_index(Xfit[:, i], ei), cell_index(Xfit[:, j], ej)
        second = np.zeros(len(Xfit))
        for ai, aj, sign in ((ei[iid + 1], ej[jid + 1], 1.0), (ei[iid + 1], ej[jid], -1.0),
                             (ei[iid], ej[jid + 1], -1.0), (ei[iid], ej[jid], 1.0)):
            Y = Xfit.copy(); Y[:, i] = ai; Y[:, j] = aj
            second += sign * r(Y)
        direct = build_ar2(i, j, Xfit[:, i], Xfit[:, j], ei, ej, iid, jid, second,
                           b[i], b[j], sur.tau2_method, sur.shrink)
        got = sur.ar2[(i, j)]
        assert np.max(np.abs(direct.surface - got.surface)) < 1e-10
        assert np.max(np.abs(direct.disc_i.nodes_v - got.disc_i.nodes_v)) < 1e-10
        assert abs(direct.offset - got.offset) < 1e-10


def test_components_are_the_dividends_of_the_surrogate():
    """Eq. (componente), on dependent inputs: the components add up to the same prediction and
    the same intercept as dividends plus corrections AR_S; every component that contains a
    variable at its baseline value vanishes, so that variable receives a zero Shapley value.
    With reanchor=False the pair corrections do not vanish on the axes, and it does not."""
    rs = np.random.RandomState(5)
    L = np.linalg.cholesky(0.4 * np.eye(D) + 0.6 * np.ones((D, D)))
    Xfit, Xte = rs.normal(size=(3000, D)) @ L.T, rs.normal(size=(400, D)) @ L.T
    new = HarsanyiARSurrogate(cosine3, np.zeros(D)).fit(Xfit)
    old = HarsanyiARSurrogate(cosine3, np.zeros(D), reanchor=False).fit(Xfit)
    assert abs(new.kappa - old.kappa) < 1e-10
    assert np.max(np.abs(new.predict(Xte) - old.predict(Xte))) < 1e-10
    worst_old = 0.0
    for j in range(D):
        Xj = Xte.copy(); Xj[:, j] = 0.0
        _, c1, c2, pairs = new.components(Xj)
        assert np.max(np.abs(c1[:, j])) < 1e-12
        for p, (a, b) in enumerate(pairs):
            if j in (a, b):
                assert np.max(np.abs(c2[:, p])) < 1e-12
        e = new.explain_local(Xj)
        assert np.max(np.abs(e["shapley"][:, j])) < 1e-12
        assert np.max(np.abs(e["intercept"] + e["shapley"].sum(1) - new.predict(Xj))) < 1e-12
        worst_old = max(worst_old, float(np.max(np.abs(old.explain_local(Xj)["shapley"][:, j]))))
    assert worst_old > 1e-3, worst_old

def test_components_are_the_moebius_transform_of_the_surrogate():
    """Eq. (componente) from its definition: c_S(x_S) = sum_{T subset of S} (-1)^{|S \\ T|} f~(x_[T]),
    with f~ the surrogate prediction; dependent inputs, with and without shrinkage. The sums over
    the subsets of T give f~(x_[T]), eq. (juego_subrogado)."""
    rs = np.random.RandomState(7)
    L = np.linalg.cholesky(0.5 * np.eye(D) + 0.5 * np.ones((D, D)))
    Xfit, Xte = rs.normal(size=(2500, D)) @ L.T, rs.normal(size=(300, D)) @ L.T
    g = lambda X: cosine3(X) + 0.3 * X[:, 0] * X[:, 1] * X[:, 3] + np.sin(X[:, 2] + X[:, 3])
    for shrink in (False, True):
        sur = HarsanyiARSurrogate(g, np.zeros(D), shrink=shrink).fit(Xfit)

        def at(keep):                                      # f~ at the masked point x_[keep]
            Z = np.zeros_like(Xte); Z[:, keep] = Xte[:, keep]
            return sur.predict(Z)

        f0, c1, c2, pairs = sur.components(Xte)
        base = at([])
        assert np.max(np.abs(base - (f0 + sur.kappa))) < 1e-10
        for j in range(D):
            assert np.max(np.abs(c1[:, j] - (at([j]) - base))) < 1e-10
        for p, (i, j) in enumerate(pairs):
            assert np.max(np.abs(c2[:, p] - (at([i, j]) - at([i]) - at([j]) + base))) < 1e-10
        T = [0, 2, 3]
        partial = f0 + sur.kappa + c1[:, T].sum(1) + sum(c2[:, p] for p, (i, j) in enumerate(pairs) if i in T and j in T)
        assert np.max(np.abs(partial - at(T))) < 1e-10


def test_shifted_grid():
    """grid_shift moves the inner edges up by a fraction of a bin; zero leaves the plain grid."""
    from harsanyi_ar.ale import quantile_edges
    z = np.random.RandomState(2).normal(size=1000)
    plain = quantile_edges(z, 10)
    assert np.array_equal(plain, np.quantile(z, np.linspace(0, 1, 11)))
    assert np.array_equal(quantile_edges(z, 10, shift=0.0), plain)
    moved = quantile_edges(z, 10, shift=0.3)
    assert moved.size == 12 and moved[0] == z.min() and moved[-1] == z.max()
    assert np.allclose(moved[1:-1], np.quantile(z, (np.arange(10) + 0.3) / 10))
    rs = np.random.RandomState(0)
    Xfit, Xte = rs.normal(size=(3000, D)), rs.normal(size=(500, D))
    same = HarsanyiARSurrogate(cosine3, np.zeros(D), grid_shift=0.0).fit(Xfit)
    assert np.array_equal(same.predict(Xte), HarsanyiARSurrogate(cosine3, np.zeros(D)).fit(Xfit).predict(Xte))
    some = HarsanyiARSurrogate(cosine3, np.zeros(D), grid_shift=[0.5, 0.0, 0.5, 0.0]).fit(Xfit)   # one shift per variable
    assert some.ar1[0].nodes_x.size == same.ar1[0].nodes_x.size + 1
    assert np.array_equal(some.ar1[1].nodes_x, same.ar1[1].nodes_x)


def test_convex_weights():
    """The weights are in the simplex and satisfy the conditions of the minimum of |R w|^2 there: the
    gradient is the same on the support and not smaller off it. No vertex and no other point tried does better."""
    from harsanyi_ar.averaged import convex_weights
    rs = np.random.RandomState(3)
    for trial in range(40):
        n, M = rs.randint(30, 300), rs.randint(1, 8)
        R = rs.normal(size=(n, M)) * rs.uniform(0.2, 3.0, size=M) + rs.normal(size=(n, 1)) * rs.uniform(0.0, 2.0)
        if trial % 4 == 0 and M > 2:
            R[:, 1] = R[:, 0]                              # two equal models
        w = convex_weights(R)
        assert np.all(w >= 0.0) and abs(w.sum() - 1.0) < 1e-12
        G = R.T @ R
        g, on = G @ w, w > 0.0
        value = float(w @ g)
        scale = np.trace(G) / M
        assert np.max(np.abs(g[on] - value)) < 1e-6 * scale and np.all(g[~on] > value - 1e-6 * scale)
        others = [np.eye(M)[m] for m in range(M)] + [np.full(M, 1.0 / M)] + list(rs.dirichlet(np.ones(M), size=20))
        assert all(value <= float(v @ G @ v) + 1e-6 * scale for v in others)
    assert np.array_equal(convex_weights(np.zeros((5, 3))), np.full(3, 1.0 / 3))


def test_averaged_surrogate_at_one_baseline():
    """A weighted mean of several surrogate models, with different baselines and grids, is decomposed exactly by
    its Harsanyi dividends at one baseline: the components add up to its prediction, vanish when one of
    their variables is at that baseline, and are its differences over the masked points. The fitted weights
    are those of convex_weights on the residuals of the fits, and no model alone nor the plain mean is
    closer to the function on the fitting sample."""
    from harsanyi_ar.averaged import AveragedSurrogate, dividends_at, convex_weights
    rs = np.random.RandomState(7)
    L = np.linalg.cholesky(0.5 * np.eye(D) + 0.5 * np.ones((D, D)))
    Xfit, Xte = rs.normal(size=(2500, D)) @ L.T, rs.normal(size=(300, D)) @ L.T
    g = lambda X: cosine3(X) + 0.3 * X[:, 0] * X[:, 1] * X[:, 3] + np.sin(X[:, 2] + X[:, 3])
    b = np.array([0.2, -0.1, 0.0, 0.4])
    avg = AveragedSurrogate(g, b, Xfit[:6], fixed=[3]).fit(Xfit)
    assert np.allclose(avg.shifts, np.arange(6) / 6)
    assert np.allclose(avg.models[3].grid_shift, [0.5, 0.5, 0.5, 0.0])
    w = avg.weights
    assert np.all(w >= 0.0) and abs(w.sum() - 1.0) < 1e-12
    each = np.array([m.predict(Xte) for m in avg.models])
    assert np.max(np.abs(avg.predict(Xte) - w @ each)) < 1e-12
    R = avg.residuals(Xfit)
    assert np.max(np.abs(R - (g(Xfit)[:, None] - np.array([m.predict(Xfit) for m in avg.models]).T))) < 1e-10
    assert np.array_equal(w, convex_weights(R))
    error = lambda v: float(np.sum((R @ v) ** 2))
    assert error(w) <= min(error(np.eye(6)[m]) for m in range(6)) and error(w) <= error(np.full(6, 1 / 6))
    plain = AveragedSurrogate(g, b, Xfit[:6], fixed=[3], weights="equal").fit(Xfit)
    assert np.array_equal(plain.weights, np.full(6, 1 / 6))
    assert np.max(np.abs(plain.predict(Xte) - each.mean(axis=0))) < 1e-12
    given = AveragedSurrogate(g, b, Xfit[:6], fixed=[3], weights=[2, 0, 0, 1, 0, 1]).fit(Xfit)
    assert np.max(np.abs(given.predict(Xte) - (0.5 * each[0] + 0.25 * each[3] + 0.25 * each[5]))) < 1e-12

    def at(keep):                                          # the mean at the masked point x_[keep]
        Z = np.tile(b, (len(Xte), 1)); Z[:, keep] = Xte[:, keep]
        return avg.predict(Z)

    v, c1, c2, pairs = avg.components(Xte)
    base = at([])
    assert abs(v - avg.intercept) < 1e-10 and np.max(np.abs(base - v)) < 1e-10
    assert np.max(np.abs(v + c1.sum(1) + c2.sum(1) - avg.predict(Xte))) < 1e-10
    for j in range(D):
        assert np.max(np.abs(c1[:, j] - (at([j]) - base))) < 1e-10
    for p, (i, j) in enumerate(pairs):
        assert np.max(np.abs(c2[:, p] - (at([i, j]) - at([i]) - at([j]) + base))) < 1e-10
    Z = Xte.copy(); Z[:, 1] = b[1]                         # one variable at the baseline
    _, z1, z2, _ = avg.components(Z)
    assert np.max(np.abs(z1[:, 1])) < 1e-12
    assert max(np.max(np.abs(z2[:, p])) for p, pair in enumerate(pairs) if 1 in pair) < 1e-12
    e = avg.explain_local(Xte[:50])
    assert np.max(np.abs(e["intercept"] + e["shapley"].sum(1) - avg.predict(Xte[:50]))) < 1e-10
    # one model read at its own baseline: its components
    one = HarsanyiARSurrogate(g, b).fit(Xfit)
    w, o1, o2 = dividends_at(one, Xte, b)
    f0, k1, k2, _ = one.components(Xte)
    assert abs(w - (f0 + one.kappa)) < 1e-10 and np.max(np.abs(o1 - k1)) < 1e-10 and np.max(np.abs(o2 - k2)) < 1e-10


def test_averaged_option():
    """n_models = M fits the averaged surrogate model with M rows of the fitting sample as baselines: the same
    weighted mean as AveragedSurrogate with those rows, read through the methods of the surrogate model."""
    from harsanyi_ar import AveragedSurrogate, compute_dividends
    rs = np.random.RandomState(11)
    Xfit, Xte = rs.normal(size=(2000, D)), rs.normal(size=(200, D))
    g = lambda X: cosine3(X) + 0.3 * X[:, 0] * X[:, 1] * X[:, 3] + np.sin(X[:, 2] + X[:, 3])
    b = np.array([0.1, 0.0, -0.2, 0.3])
    sur = HarsanyiARSurrogate(g, b, n_models=5, seed=3).fit(Xfit)
    rows = np.random.RandomState(3).permutation(len(Xfit))[:5]
    avg = AveragedSurrogate(g, b, Xfit[rows]).fit(Xfit)
    assert np.array_equal(sur.predict(Xte), avg.predict(Xte))
    f0, c1, c2, pairs = sur.components(Xte)
    v, a1, a2, _ = avg.components(Xte)
    assert f0 == g(b[None, :])[0] and abs(f0 + sur.kappa - v) < 1e-12
    assert np.array_equal(c1, a1) and np.array_equal(c2, a2)
    assert np.max(np.abs(sur.predict_anchored(Xte) + sur.kappa - sur.predict(Xte))) < 1e-10
    e = sur.explain_local(Xte[:50])
    assert np.max(np.abs(e["intercept"] + e["shapley"].sum(1) - sur.predict(Xte[:50]))) < 1e-10
    assert np.max(np.abs(e["residual"] - (g(Xte[:50]) - sur.predict(Xte[:50])))) < 1e-10

    def at(cols, values):                                  # the mean with the columns cols at values, the rest at b
        Z = np.tile(b, (len(values[0]), 1))
        for c, z in zip(cols, values):
            Z[:, c] = z
        return sur.predict(Z)

    grid = np.linspace(-1.5, 1.5, 7)
    base = sur.predict(b[None, :])[0]
    dividend, component = sur.effect_1d(2, grid)
    Z = np.tile(b, (grid.size, 1)); Z[:, 2] = grid
    assert np.max(np.abs(dividend - (g(Z) - f0))) < 1e-12
    assert np.max(np.abs(component - (at([2], [grid]) - base))) < 1e-10
    gi, gj = np.linspace(-1.0, 1.0, 4), np.linspace(-1.2, 1.2, 5)
    surface = sur.effect_2d(3, 0, gi, gj)                  # the pair in either order of its variables
    GI, GJ = np.meshgrid(gi, gj)
    expected = (at([3, 0], [GI.ravel(), GJ.ravel()]) - at([3], [GI.ravel()]) - at([0], [GJ.ravel()]) + base)
    assert surface.shape == (5, 4) and np.max(np.abs(surface.ravel() - expected)) < 1e-10
    _, d1, d2, _ = compute_dividends(g, Xte[:20], b)       # the corrections: what the mean adds to the dividends
    k1, k2 = sur.corrections(Xte[:20])
    assert np.max(np.abs(d1 + k1 - c1[:20])) < 1e-12 and np.max(np.abs(d2 + k2 - c2[:20])) < 1e-12
    one, Xf, Xt = _fit(cosine3)
    assert np.array_equal(one.predict(Xt), HarsanyiARSurrogate(cosine3, np.zeros(D), n_models=1).fit(Xf).predict(Xt))
    for bad in ({"local": "interpolate"}, {"reanchor": False}, {"grid_shift": 0.5}):
        try:
            HarsanyiARSurrogate(g, b, n_models=3, **bad)
        except ValueError:
            continue
        raise AssertionError(bad)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} tests passed")
