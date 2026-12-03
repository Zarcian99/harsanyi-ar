"""
Checks of two experiments of the revision on small functions, without data:
  experiments/marginal_indices.py  the marginal game and its dividends (the indices against shapiq when installed);
  experiments/pair_bins.py         the surrogate model with a coarser grid for the pairs.
The experiments import torch through their helpers, so the file is skipped when torch is not installed.
Run with `pytest tests/test_revision_experiments.py`.
"""
from __future__ import annotations
import os
import sys
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
pytest.importorskip("torch")

from harsanyi_ar import HarsanyiARSurrogate
from projected_indices import game_values, moebius, index_matrices
from marginal_indices import marginal_values, moebius_low
from pair_bins import PairGridSurrogate

D = 4


def f(X):
    X = np.asarray(X, float)
    return X[:, 0] * X[:, 1] * X[:, 2] + np.sin(X[:, 0]) + X[:, 1] * X[:, 3] + 0.5 * X[:, 3] ** 2


def _data(n=300, seed=0):
    return np.random.default_rng(seed).normal(size=(n, D))


def test_marginal_game_with_the_baseline_as_only_row_is_the_game_of_the_paper():
    X = _data(20)
    assert np.allclose(marginal_values(f, X, np.zeros((1, D)), D), game_values(f, X, D), atol=0, rtol=0)


def test_marginal_game_is_the_mean_of_the_games_anchored_at_each_row():
    X, Z = _data(10), _data(7, seed=1)
    V = marginal_values(f, X, Z, D)
    masks = [np.array([(m >> j) & 1 for j in range(D)], bool) for m in range(2 ** D)]
    direct = np.array([[np.mean([f(np.where(mk, x, z)[None, :])[0] for z in Z]) for mk in masks] for x in X])
    assert np.allclose(V, direct, atol=1e-12)                  # v_x(S) = mean over z of f(x_S, z_-S)


def test_low_order_dividends_match_the_full_transform():
    X, Z = _data(15), _data(9, seed=2)
    sets, _, _ = index_matrices(D)
    low = [0] + [sum(1 << j for j in S) for S in sets]
    D_all = moebius(marginal_values(f, X, Z, D), D)
    D_low = moebius_low(marginal_values(f, X, Z, D, low), sets, D)
    assert np.allclose(D_low, D_all[:, low[1:]], atol=1e-12)


def test_indices_of_the_marginal_game_match_shapiq():
    shapiq = pytest.importorskip("shapiq")
    X, Z = _data(2), _data(5, seed=3)
    sets, ST, FS = index_matrices(D)
    Dm = moebius(marginal_values(f, X, Z, D), D)
    for i, x in enumerate(X):
        def game(C, x=x):
            C = np.asarray(C, bool).reshape(-1, D)
            P = np.where(C[:, None, :], x[None, None, :], Z[None, :, :])
            return f(P.reshape(-1, D)).reshape(len(C), len(Z)).mean(axis=1)
        ec = shapiq.ExactComputer(game, n_players=D)
        for name, M in (("STII", ST), ("FSII", FS)):
            ref = ec(index=name, order=2).dict_values
            mine = M @ Dm[i]
            for r, S in enumerate(sets):
                assert np.isclose(mine[r], ref.get(S, 0.0), atol=1e-8), (name, S)


def test_pair_grid_with_step_one_is_the_surrogate_of_the_package():
    X, T = _data(400), _data(200, seed=4)
    a = HarsanyiARSurrogate(f, np.zeros(D), None, None).fit(X).predict(T)
    c = PairGridSurrogate(f, np.zeros(D), None, None, step=1).fit(X).predict(T)
    assert np.max(np.abs(a - c)) < 1e-12


def test_coarse_pair_grid_keeps_nodes_of_the_variable_grid():
    X, T = _data(400), _data(100, seed=5)
    s = PairGridSurrogate(f, np.zeros(D), None, None, step=2).fit(X)        # the fit sets the number of bins
    for j in range(D):
        fine, coarse = s._edges(j, X[:, j]), s._pair_edges(j, X[:, j])
        assert np.all(np.isin(coarse, fine)) and coarse[0] == fine[0] and coarse[-1] == fine[-1]
        assert len(coarse) - 1 == int(np.ceil((len(fine) - 1) / 2))
    assert np.all(np.isfinite(s.predict(T)))
