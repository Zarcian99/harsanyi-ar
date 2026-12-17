"""
Estimation error against the known target as the fitting sample grows.

The surrogate model and pure ALE of order <= 2 (ALE2 of ale2_fidelity.py: ALE curves and surfaces of
f, same grids, differences, accumulation and discount, plus the mean) have the same population target,
ALE^2(f) (Proposition 2), which under independence is the projection Pi f onto F_2 (Proposition 1).
On the synthetic functions of tab:ar the target is known:
  independent  Pi f, as in table2_norms.py (closed forms, quadrature for the network, exact
               enumeration for the step function);
  correlated   ALE^2(f) = f^2 + ALE^2(r^2), exact for these polynomials (ale_exact.py); its
               distance to Pi f is printed too.
For n = 500 ... 16 000 fitting points drawn from the distribution (bins by the rule, no shrinkage,
baseline 0), each estimator is fitted on SEEDS fitting samples and read on one fixed test set:
  surrogate          the paper's default, dividends computed at each point (Section ssec:coste, way 2)
  surrogate, interp  components interpolated from the fitting points, no evaluation of f (way 1)
  ALE-2              read by interpolation, no evaluation of f.
Reported, relative to Var f on the test set: the mean squared error mse = mean over seeds of
||g_s - T||^2, its split into bias^2 = ||mean_s g_s - T||^2 and var = mse - bias^2.

Random functions (--friedman K). K functions of the random function generator of Friedman (2001), as in
shapley_agreement.py (twenty Gaussian terms, each of a random set of variables, interactions of any order),
on d = 8 independent N(0, 1) inputs, function k drawn with RandomState(9000 + k). The target is Pi f, in
closed form (friedman_projection.py). Same estimators, bins and baseline, R_FRIEDMAN fitting samples per n,
N_TEST test points; one line per function and n in known_truth_n_friedman.txt.

    python experiments/known_truth_n.py            # ~15 min on two cores; writes the .txt and the .npz
    python experiments/known_truth_n.py --friedman 20 [--worker 0 --workers 2]   # ~30 min on two cores
    python experiments/known_truth_n.py --friedman-summary
"""
from __future__ import annotations
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import time
import numpy as np
import sympy as sp

from common import Tee, TAU2, ROOT
from harsanyi_ar import HarsanyiARSurrogate
from table2_synthetic import ROWS, sample, D, q
from table2_norms import pi_cos, pi_net, pi_step, pi_step_cells, pi_correlated_cubic, OCT
from ale2_fidelity import ALE2
from local_options import interpolate_from_fitting_points
from ale_exact import ale_truncation, as_numpy, equicorrelation

NS = (500, 1000, 2000, 4000, 8000, 16000)
SEEDS = range(20)
N_TEST = 20_000
RHO = 0.7
EST = ("surrogate", "surrogate, interp", "ALE-2")
TAG = ""


def targets(name, f, rho, X):
    """Known target T at the rows of X and, under correlation, Pi f there."""
    if rho == 0.0:
        if name == "order-3 cosine":
            return pi_cos(X), None
        if name == "softplus neural network":
            return pi_net(X), None
        if name == "step function":
            I, Xc = pi_step_cells()
            idx = np.column_stack([np.searchsorted(OCT, q(X[:, j])) for j in range(3)])
            return pi_step(f, I, Xc, idx), None
        if name == "order-3 monomial":
            return np.zeros(len(X)), None
        if name == "additive + order 3":
            return 2 * (X[:, 0] + X[:, 1] + X[:, 2]), None
        return f(X), None                                   # pure order 2
    if name == "additive + order 2":
        return f(X), f(X)
    xs = sp.symbols(f"x1:{D + 1}")
    ale_r = as_numpy(ale_truncation(xs[0] * xs[1] * xs[2], xs, equicorrelation(D, sp.Rational(7, 10))), xs)
    proj, _, _ = pi_correlated_cubic(rho)
    fk = f(X) - X[:, 0] * X[:, 1] * X[:, 2]                 # the dividends of order <= 2 (baseline 0)
    return fk + ale_r(X), fk + proj(X)


D_FRIEDMAN, R_FRIEDMAN = 8, 5


def run_friedman(K, worker=0, workers=1):
    """Errors against Pi f on random functions, one .npz per function in results/known_truth_n_friedman/."""
    from friedman_projection import friedman_terms, evaluate, projection
    folder = os.path.join(ROOT, "results", "known_truth_n_friedman")
    os.makedirs(folder, exist_ok=True)
    for k in range(worker, K, workers):
        path = os.path.join(folder, f"function{k:02d}.npz")
        if os.path.exists(path):
            continue
        t0 = time.time()
        rng = np.random.RandomState(9000 + k)
        terms = friedman_terms(rng, D_FRIEDMAN, np.eye(D_FRIEDMAN))
        F = lambda Z: evaluate(terms, np.asarray(Z, float))
        Xt = rng.normal(size=(N_TEST, D_FRIEDMAN))
        T = projection(terms, Xt)
        V = float(np.var(F(Xt)))
        res = np.zeros((len(NS), len(EST), 3))
        for i, n in enumerate(NS):
            G = {e: [] for e in EST}
            for s in range(R_FRIEDMAN):
                Xf = np.random.RandomState(100_000 * (k + 1) + 1000 * n + s).normal(size=(n, D_FRIEDMAN))
                sur = HarsanyiARSurrogate(F, np.zeros(D_FRIEDMAN), None, TAU2).fit(Xf)
                G["surrogate"].append(sur.predict(Xt))
                G["surrogate, interp"].append(interpolate_from_fitting_points(sur, Xf, Xt))
                G["ALE-2"].append(ALE2(F).fit(Xf).predict_surrogate(Xt))
            for j, e in enumerate(EST):
                A = np.asarray(G[e])
                mse = float(np.mean((A - T) ** 2)) / V
                b2 = float(np.mean((A.mean(axis=0) - T) ** 2)) / V
                res[i, j] = (mse, b2, mse - b2)
        np.savez(path, ns=np.array(NS), est=np.array(EST), res=res, var_f=V,
                 outside=float(np.mean((F(Xt) - T) ** 2)) / V, max_order=max(len(t[1]) for t in terms))
        print(f"function {k:02d}: {time.time() - t0:.0f} s", flush=True)


def summary_friedman():
    folder = os.path.join(ROOT, "results", "known_truth_n_friedman")
    Z = [np.load(os.path.join(folder, f)) for f in sorted(os.listdir(folder)) if f.endswith(".npz")]
    ns, est = list(Z[0]["ns"]), list(Z[0]["est"])
    out = Tee("known_truth_n_friedman.txt")
    out(f"{len(Z)} random functions (Friedman's generator), d = {D_FRIEDMAN}, independent N(0, 1) inputs; target Pi f "
        f"in closed form; {R_FRIEDMAN} fitting samples per n; error = root of the mean squared error, in sd of f")
    out("share of Var f outside order two, per function: " + " ".join(f"{float(z['outside']):.3f}" for z in Z))
    out("largest order, per function: " + " ".join(str(int(z["max_order"])) for z in Z))
    s, a = est.index("surrogate"), est.index("ALE-2")
    for i, n in enumerate(ns):
        es = np.sqrt([z["res"][i, s, 0] for z in Z])
        ea = np.sqrt([z["res"][i, a, 0] for z in Z])
        r = ea / es
        out(f"n = {n:6d}  surrogate median {np.median(es):.4f} [{es.min():.4f}, {es.max():.4f}]   "
            f"ALE-2 median {np.median(ea):.4f} [{ea.min():.4f}, {ea.max():.4f}]   "
            f"ALE-2 / surrogate median {np.median(r):.2f} [{r.min():.2f}, {r.max():.2f}]   surrogate closer in {int(np.sum(es < ea))} of {len(Z)}")


def run():
    suffix = f"_{TAG}" if TAG else ""
    out = Tee(f"known_truth_n{suffix}.txt")
    out(f"seeds = {len(SEEDS)}; test set of {N_TEST}; n = {list(NS)}; bins by the rule; no shrinkage; baseline 0")
    out("errors relative to Var f on the test set: mse = bias^2 + var (bias^2 of the mean over the seeds)")
    store = {}
    for rho in (0.0, RHO):
        Xt = sample(np.random.RandomState(12345), N_TEST, rho)
        out(f"\n== {'independent' if rho == 0.0 else f'correlated (rho = {rho} pairwise)'} ==")
        for name, f, regimes in ROWS:
            if rho not in regimes:
                continue
            t0 = time.time()
            F = lambda Z, f=f: f(np.asarray(Z, float))
            T, P = targets(name, f, rho, Xt)
            V = float(np.var(f(Xt)))
            out(f"\n{name}   Var f = {V:.4f}" + ("" if P is None else
                f";  ||ALE^2 f - Pi f||^2 / Var f = {np.mean((T - P) ** 2) / V:.5f}"))
            out(f"  {'n':>6s}  " + "  ".join(f"{e:>30s}" for e in EST))
            out(f"  {'':6s}  " + "  ".join(f"{'mse':>10s}{'bias^2':>10s}{'var':>10s}" for _ in EST))
            for n in NS:
                G = {e: [] for e in EST}
                for s in SEEDS:
                    Xf = sample(np.random.RandomState(1000 * n + s), n, rho)
                    sur = HarsanyiARSurrogate(F, np.zeros(D), None, TAU2).fit(Xf)
                    G["surrogate"].append(sur.predict(Xt))
                    G["surrogate, interp"].append(interpolate_from_fitting_points(sur, Xf, Xt))
                    G["ALE-2"].append(ALE2(F).fit(Xf).predict_surrogate(Xt))
                row = []
                for e in EST:
                    A = np.asarray(G[e])
                    mse = float(np.mean((A - T) ** 2)) / V
                    b2 = float(np.mean((A.mean(axis=0) - T) ** 2)) / V
                    store[(rho, name, n, e)] = (mse, b2, mse - b2)
                    row.append(f"{mse:10.5f}{b2:10.5f}{mse - b2:10.5f}")
                out(f"  {n:6d}  " + "  ".join(row))
            out(f"  ({time.time() - t0:.0f} s)")
    keys = sorted(store, key=str)
    np.savez(os.path.join(ROOT, "results", f"known_truth_n{suffix}.npz"),
             keys=np.array([repr(k) for k in keys]), values=np.array([store[k] for k in keys]))
    summary(suffix)


def summary(suffix=""):
    """Numbers quoted in the text: error of ALE-2 over that of the surrogate at each n, and the share of
    the difference that is squared bias at the largest n."""
    import ast
    z = np.load(os.path.join(ROOT, "results", f"known_truth_n{suffix}.npz"))
    S = {ast.literal_eval(str(k)): v for k, v in zip(z["keys"], z["values"])}
    ns = sorted({k[2] for k in S})
    out = Tee(f"known_truth_n{suffix}_summary.txt")
    out(f"error of ALE-2 / error of the surrogate, n = {ns}; share of the difference that is bias^2 at n = {ns[-1]}")
    for rho, name in sorted({(k[0], k[1]) for k in S}):
        r = [S[(rho, name, n, "ALE-2")][0] / S[(rho, name, n, "surrogate")][0]
             if S[(rho, name, n, "surrogate")][0] > 1e-12 else np.inf for n in ns]
        s, a = S[(rho, name, ns[-1], "surrogate")], S[(rho, name, ns[-1], "ALE-2")]
        share = (a[1] - s[1]) / (a[0] - s[0]) if a[0] - s[0] > 1e-9 else float("nan")
        never = all(S[(rho, name, n, "surrogate")][0] <= S[(rho, name, n, "ALE-2")][0] + 1e-12 for n in ns)
        out(f"  rho = {rho}  {name:26s} " + " ".join(f"{v:5.2f}" for v in r)
            + f"   bias share {share:5.2f}   surrogate <= ALE-2 at every n: {never}")
        out(f"  {'':10s} {'':26s} root of the error, in sd of f: surrogate "
            + " ".join(f"{np.sqrt(S[(rho, name, n, 'surrogate')][0]):.3f}" for n in ns)
            + " | ALE-2 " + " ".join(f"{np.sqrt(S[(rho, name, n, 'ALE-2')][0]):.3f}" for n in ns))


def tails():
    """Order-3 cosine: share of the squared error against Pi f that comes from test points with some of
    x_1, x_2, x_3 in the first or last bin of its grid (same fitting samples as run())."""
    out = Tee("known_truth_n_tails.txt")
    f = dict((r[0], r[1]) for r in ROWS)["order-3 cosine"]
    F = lambda Z: f(np.asarray(Z, float))
    Xt = sample(np.random.RandomState(12345), N_TEST, 0.0)
    T = pi_cos(Xt)
    out(f"order-3 cosine, independent; {len(SEEDS)} fitting samples per n; share of the squared error from the"
        " first and last bins of x_1..x_3")
    out(f"  {'n':>6s} {'K':>4s} {'test points there':>18s} {'surrogate':>10s} {'ALE-2':>8s}")
    for n in NS:
        sh = {e: [] for e in ("surrogate", "ALE-2")}
        frac = []
        for s in SEEDS:
            Xf = sample(np.random.RandomState(1000 * n + s), n, 0.0)
            sur = HarsanyiARSurrogate(F, np.zeros(D), None, TAU2).fit(Xf)
            K = sur.n_bins
            lo = np.quantile(Xf[:, :3], 1 / K, axis=0)
            hi = np.quantile(Xf[:, :3], 1 - 1 / K, axis=0)
            outer = np.any((Xt[:, :3] < lo) | (Xt[:, :3] > hi), axis=1)
            frac.append(outer.mean())
            for e, g in (("surrogate", sur.predict(Xt)), ("ALE-2", ALE2(F).fit(Xf).predict_surrogate(Xt))):
                sq = (g - T) ** 2
                sh[e].append(sq[outer].sum() / sq.sum())
        out(f"  {n:6d} {K:4d} {np.mean(frac):18.3f} {np.mean(sh['surrogate']):10.3f} {np.mean(sh['ALE-2']):8.3f}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns", default=",".join(map(str, NS)))
    ap.add_argument("--seeds", type=int, default=len(SEEDS))
    ap.add_argument("--tag", default="")
    ap.add_argument("--summary", action="store_true", help="only the summary, from the saved .npz")
    ap.add_argument("--tails", action="store_true", help="only where the error on the cosine comes from")
    ap.add_argument("--friedman", type=int, default=0, help="number of random functions (Friedman's generator)")
    ap.add_argument("--friedman-summary", action="store_true")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    NS, SEEDS = tuple(int(v) for v in a.ns.split(",")), range(a.seeds)
    TAG = a.tag
    if a.friedman_summary:
        summary_friedman()
    elif a.friedman:
        run_friedman(a.friedman, a.worker, a.workers)
    elif a.summary:
        summary(f"_{TAG}" if TAG else "")
    elif a.tails:
        tails()
    else:
        run()
