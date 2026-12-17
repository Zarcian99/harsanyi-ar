"""
Projection Pi g onto the functions of at most two variables, in closed form, for a function g of the
random function generator of Friedman (2001) with independent standard normal inputs.

g(x) = sum_l a_l exp(-(z_l - mu_l)' V_l (z_l - mu_l) / 2), z_l = x restricted to a set S_l of s_l variables.
With independent N(0, 1) inputs, the conditional mean of one term given x_T, T a subset of S_l, U = S_l \\ T,
is a Gaussian integral over x_U:
    E[exp(-Q/2) | x_T] = det(P)^(-1/2) exp(-(w_T' V_TT w_T + mu_U' mu_U - h' P^-1 h) / 2),
    w_T = x_T - mu_T,  P = V_UU + I,  h = V_UT w_T + mu_U.
Summing the functional ANOVA components of order <= 2, the projection of one term is
    Pi g_l = sum_{j<k in S_l} E[g_l | x_j, x_k] + (2 - s_l) sum_{j in S_l} E[g_l | x_j] + (C(s_l, 2) - s_l + 1) E[g_l],
and Pi g = sum_l a_l Pi g_l. The terms are those of shapley_agreement.friedman_function.

    python experiments/friedman_projection.py      # checks against Monte Carlo
"""
from __future__ import annotations
import itertools
from math import comb
import numpy as np


def friedman_terms(rng, d, L, n_terms=20):
    """The terms (a, idx, mu, V) of shapley_agreement.friedman_function, drawn in the same order."""
    terms = []
    for _ in range(n_terms):
        a = rng.uniform(-1.0, 1.0)
        n_l = int(min(np.floor(1.5 + rng.exponential(2.0)), d))
        idx = rng.permutation(d)[:n_l]
        mu = (L @ rng.normal(size=d))[idx]
        Q, R = np.linalg.qr(rng.normal(size=(n_l, n_l)))
        Q = Q * np.sign(np.diag(R))
        V = (Q * rng.uniform(0.1, 2.0, size=n_l) ** 2) @ Q.T
        terms.append((a, idx, mu, V))
    return terms


def evaluate(terms, X):
    out = np.zeros(len(X))
    for a, idx, mu, V in terms:
        Z = X[:, idx] - mu
        out += a * np.exp(-0.5 * np.einsum("ni,ij,nj->n", Z, V, Z))
    return out


def conditional_mean(mu, V, T, XT):
    """E[exp(-(z - mu)' V (z - mu) / 2) | z_T = XT], z ~ N(0, I); T: positions within the term, XT: (n, |T|)."""
    s = len(mu)
    U = [p for p in range(s) if p not in T]
    T = list(T)
    n = len(XT)
    if not U:
        W = XT - mu[T]
        return np.exp(-0.5 * np.einsum("ni,ij,nj->n", W, V[np.ix_(T, T)], W))
    P = V[np.ix_(U, U)] + np.eye(len(U))
    Pinv = np.linalg.inv(P)
    det = np.linalg.det(P)
    muU = mu[U]
    if T:
        W = XT - mu[T]
        quad_T = np.einsum("ni,ij,nj->n", W, V[np.ix_(T, T)], W)
        H = W @ V[np.ix_(U, T)].T + muU
    else:
        quad_T = np.zeros(n)
        H = np.tile(muU, (n, 1))
    return det ** -0.5 * np.exp(-0.5 * (quad_T + muU @ muU - np.einsum("ni,ij,nj->n", H, Pinv, H)))


def projection(terms, X):
    """Pi g at the rows of X (independent N(0, 1) inputs)."""
    out = np.zeros(len(X))
    for a, idx, mu, V in terms:
        s = len(idx)
        part = np.zeros(len(X))
        for p, q in itertools.combinations(range(s), 2):
            part += conditional_mean(mu, V, (p, q), X[:, [idx[p], idx[q]]])
        if s != 2:
            for p in range(s):
                part += (2 - s) * conditional_mean(mu, V, (p,), X[:, [idx[p]]])
        c0 = comb(s, 2) - s + 1
        if c0:
            part += c0 * conditional_mean(mu, V, (), np.zeros((len(X), 0)))
        out += a * part
    return out


if __name__ == "__main__":
    rng = np.random.RandomState(0)
    d = 8
    terms = friedman_terms(rng, d, np.eye(d))
    X = rng.normal(size=(5, d))
    # conditional means against Monte Carlo
    worst = 0.0
    for a, idx, mu, V in terms:
        s = len(idx)
        for T in [(), (0,)] + ([(0, 1)] if s > 1 else []):
            Z = rng.normal(size=(400_000, s))
            for x in X[:2]:
                Z[:, list(T)] = x[idx[list(T)]]
                mc = np.exp(-0.5 * np.einsum("ni,ij,nj->n", Z - mu, V, Z - mu)).mean()
                cf = conditional_mean(mu, V, T, x[idx[list(T)]][None, :])[0]
                worst = max(worst, abs(mc - cf))
    print(f"largest difference to Monte Carlo over the terms: {worst:.2e}")
    # the projection is the identity on the terms of at most two variables, and the residual g - Pi g is
    # orthogonal to functions of one and of two variables (checked on a large sample)
    small = [t for t in terms if len(t[1]) <= 2]
    print("identity on terms of <= 2 variables:", np.allclose(projection(small, X), evaluate(small, X)))
    N = 400_000
    Xb = rng.normal(size=(N, d))
    r = evaluate(terms, Xb) - projection(terms, Xb)
    tests = [np.sin(Xb[:, 0]), Xb[:, 1] ** 2, np.cos(Xb[:, 2]) * Xb[:, 3], np.exp(-Xb[:, 4] ** 2) * Xb[:, 5] ** 2]
    print("mean of the residual:", f"{r.mean():.2e}", " correlations with functions of <= 2 variables:",
          " ".join(f"{np.corrcoef(r, t)[0, 1]:+.4f}" for t in tests), f"(sd of the estimate ~ {1 / np.sqrt(N):.4f})")
    print("share of Var g outside order two:", f"{np.var(r) / np.var(evaluate(terms, Xb)):.3f}")
