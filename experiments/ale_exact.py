"""
Exact ALE operators (eqs. ale-L and ale-H) for polynomials of Gaussian inputs X ~ N(0, C).

Given X_S = z_S, the other variables are Gaussian with mean linear in z_S, so the conditional mean of
a polynomial derivative is a polynomial in z_S, computed here symbolically (SymPy): substitute
X_-S = mu(z_S) + L eps, eps ~ N(0, I), and replace each monomial of eps by its moment. The
integrals start at 0 (their start does not affect H_S).

    ale_truncation(expr, xs, C, k)  ->  sum of H_S(expr) over |S| <= k, a SymPy expression
    as_numpy(expr, xs)              ->  callable on an (n, d) array

    python experiments/ale_exact.py      # checks: ALE^2 is the identity on F_2, and the
                                         # closed form of ALE^2(x1 x2 x3) under equicorrelation
"""
from __future__ import annotations
import itertools
import numpy as np
import sympy as sp


def _expect_eps(expr, eps):
    """E over eps ~ N(0, I) of a polynomial in eps."""
    expr = sp.expand(expr)
    if not eps:
        return expr
    P = sp.Poly(expr, *eps)
    tot = sp.Integer(0)
    for monom, coeff in P.terms():
        m = sp.Integer(1)
        for p in monom:
            if p % 2:
                m = sp.Integer(0)
                break
            m *= sp.factorial2(p - 1) if p > 0 else 1
        tot += coeff * m
    return sp.expand(tot)


class GaussianALE:
    def __init__(self, xs, C):
        self.xs = list(xs)
        self.d = len(self.xs)
        self.C = sp.Matrix(C)
        self.t = sp.symbols(f"t0:{self.d}")
        self.eps = sp.symbols(f"e0:{self.d}")

    def cond_exp(self, g, G):
        """E[g(X) | X_G = t_G], a polynomial in the symbols t_G."""
        F = [i for i in range(self.d) if i not in G]
        sub = {self.xs[i]: self.t[i] for i in G}
        if F:
            CFF = self.C.extract(F, F)
            if G:
                CFG, CGG = self.C.extract(F, list(G)), self.C.extract(list(G), list(G))
                A = CFG * CGG.inv()
                mu = A * sp.Matrix([self.t[i] for i in G])
                Sc = CFF - A * CFG.T
            else:
                mu, Sc = sp.zeros(len(F), 1), CFF
            L = Sc.cholesky(hermitian=False)
            for a, i in enumerate(F):
                sub[self.xs[i]] = mu[a] + sum(L[a, b] * self.eps[b] for b in range(len(F)))
        return _expect_eps(sp.expand(g).subs(sub, simultaneous=True), list(self.eps[:len(F)]))

    def L(self, g, S):
        if not S:
            return self.cond_exp(g, ())
        dg = g
        for j in S:
            dg = sp.diff(dg, self.xs[j])
        res = self.cond_exp(dg, tuple(S))
        for j in S:
            res = sp.integrate(res, (self.t[j], 0, self.xs[j]))
        return sp.expand(res)

    def H(self, g, S):
        LS = self.L(g, S)
        if not S:
            return LS
        out = LS
        for r in range(len(S)):
            for U in itertools.combinations(S, r):
                out -= self.H(LS, U)
        return sp.expand(out)


def ale_truncation(expr, xs, C, k=2):
    A = GaussianALE(xs, C)
    d = len(xs)
    return sp.expand(sum(A.H(expr, S) for r in range(k + 1) for S in itertools.combinations(range(d), r)))


def as_numpy(expr, xs):
    fn = sp.lambdify(xs, expr, "numpy")
    return lambda X: np.broadcast_to(np.asarray(fn(*[X[:, j] for j in range(len(xs))]), dtype=float),
                                     (len(X),)).copy()


def equicorrelation(d, rho):
    C = sp.ones(d, d) * rho
    for i in range(d):
        C[i, i] = 1
    return C


if __name__ == "__main__":
    xs = sp.symbols("x1:5")
    x1, x2, x3, x4 = xs
    rho = sp.Rational(7, 10)
    C = equicorrelation(4, rho)
    for g in (x1 * x2, x1 + x2 + x1 * x2, x1 ** 2 * x3 + x2 * x4):
        assert sp.simplify(ale_truncation(g, xs, C) - g) == 0, g
    print("ALE^2 is the identity on these elements of F_2: ok")
    beta = rho / (1 + rho)
    H1 = lambda x: (rho - rho ** 2) * x + rho ** 2 * x ** 3 / 3
    H2 = lambda u, v: beta * ((u ** 2 * v + u * v ** 2) / 2 - (rho + rho ** 2 / 2) * (u ** 3 + v ** 3) / 3
                              - (1 - rho ** 2) * (u + v) / 2)
    closed = H1(x1) + H1(x2) + H1(x3) + H2(x1, x2) + H2(x1, x3) + H2(x2, x3)
    got = ale_truncation(x1 * x2 * x3, xs, C)
    assert sp.simplify(got - closed) == 0
    print("ALE^2(x1 x2 x3), rho = 0.7:", got)
