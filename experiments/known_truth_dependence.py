"""
Known truth with dependence, through trained models.

Data: X ~ N(0, C) in R^8 with equal pairwise correlation rho in {0, 0.5, 0.8}, N = 20 000 rows (the
same standard normal draws for every rho), y = g(X) + N(0, 0.5^2) with g of order two,
    g(x) = sum_j sin(x_j) + x_1 x_2 + 0.5 x_3 x_4,
split 80/20 and standardised as in section 4.1. Base models: XGBoost (the California settings) and
networks with softplus and GELU activations (the California network), five seeds; fitting sample of
4000 training rows; k = 2, bins by the rule, no shrinkage, baseline 0 (the training mean).

Methods, each an order-two model of the base model f:
  dividends   f^2, the truncation of the anchored decomposition of f
  ALE         ALE of order <= 2 of f (ALE2 of ale2_fidelity.py)
  surrogate   the surrogate model of the paper (dividends at each point)
  EBM         an EBM fitted to the predictions of f on the fitting sample (interpret, default
              hyperparameters, random_state = seed, one thread), as in ebm_distilled.py; with d = 8
              the default keeps the 28 pairs.
To compare like with like, every method is decomposed at the baseline, eq. (dividendo): its
components are the dividends of its prediction, of order <= 2 (exact, since each is of order two;
for the surrogate they are its components d_S + AR_[S]).

Reference: the dividends of g at the baseline (g has order two, so they reconstruct it). Stored per
job, on the test set: for every component, the mean square difference to the reference and the
variance of the reference; for the local attributions (baseline Shapley values, from the components),
the mean square difference to the exact Shapley values of f (all 2^8 coalitions, on N_SHAP test
points) and to those of g; the fidelity to f, and the distance of f and of each method to g.

One file per (rho, model, seed) in results/known_truth_dependence/, so that an interrupted run
resumes; --summary aggregates them: every distance as a root mean square difference divided by the
standard deviation of its own reference (0.1 = a tenth of its typical size), and the surrogate model
against the best of the other three and against the EBM, paired by seed (better / tie / worse).

    python experiments/known_truth_dependence.py --worker 0 --workers 2 &   # 2 to 7 min per job (the EBM)
    python experiments/known_truth_dependence.py --worker 1 --workers 2
    python experiments/known_truth_dependence.py --summary
"""
from __future__ import annotations
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import itertools
import time
import warnings
import numpy as np

warnings.simplefilter("ignore")
from common import Split, train_mlp, fit_subsample, Tee, TAU2, NFIT, SEEDS, XGB_CALIFORNIA, RESULTS
from harsanyi_ar import HarsanyiARSurrogate, TorchModel
from harsanyi_ar.dividends import compute_dividends
from ale2_fidelity import ALE2

D, N, NOISE, N_SHAP = 8, 20_000, 0.5, 1000
RHOS = (0.0, 0.5, 0.8)
MODELS = ("xgb", "softplus", "gelu")
METHODS = ("dividends", "ALE", "surrogate", "EBM")
OUT = os.path.join(RESULTS, "known_truth_dependence")
EBM_ARGS = {}                 # default hyperparameters; --quick (pipeline check only) makes it cheap
PAIRS = list(itertools.combinations(range(D), 2))


def g(X):
    return np.sin(X).sum(axis=1) + X[:, 0] * X[:, 1] + 0.5 * X[:, 2] * X[:, 3]


def data(rho):
    rng = np.random.RandomState(2026)
    Z = rng.normal(size=(N, D))
    C = np.full((D, D), rho)
    np.fill_diagonal(C, 1.0)
    X = Z @ np.linalg.cholesky(C).T
    y = g(X) + NOISE * rng.normal(size=N)
    return Split(X, y, [f"x{j + 1}" for j in range(D)], "regression", 0.2, False)


def base_model(sp, which, seed):
    if which == "xgb":
        import xgboost as xgb
        m = xgb.XGBRegressor(random_state=seed, n_jobs=1, **XGB_CALIFORNIA).fit(sp.Ztr, sp.ytr)
        return lambda A, m=m: m.predict(np.asarray(A, np.float32)).astype(float)
    return TorchModel(train_mlp(sp, "california", which, seed), D).predict


def shapley_from_components(c1, c2):
    """Baseline Shapley values of an order-two model from its components, eq. (shapley)."""
    phi = c1.copy()
    for p, (i, j) in enumerate(PAIRS):
        phi[:, i] += 0.5 * c2[:, p]
        phi[:, j] += 0.5 * c2[:, p]
    return phi


def exact_shapley(f, X, b):
    """Exact baseline Shapley values of f at the rows of X, over all 2^D coalitions."""
    n = len(X)
    V = {}
    for r in range(D + 1):
        for T in itertools.combinations(range(D), r):
            A = np.tile(b, (n, 1))
            A[:, list(T)] = X[:, list(T)]
            V[T] = f(A)
    from math import factorial
    w = {s: factorial(s) * factorial(D - s - 1) / factorial(D) for s in range(D)}
    phi = np.zeros((n, D))
    for j in range(D):
        for T, v in V.items():
            if j in T:
                continue
            Tj = tuple(sorted(T + (j,)))
            phi[:, j] += w[len(T)] * (V[Tj] - v)
    return phi


def job(rho, which, seed):
    path = os.path.join(OUT, f"rho{rho}_{which}_seed{seed}.npz")
    if os.path.exists(path):
        return
    t0 = time.time()
    sp = data(rho)
    gz = lambda Z: g(sp.scaler.inverse_transform(np.asarray(Z, float)))
    b = np.zeros(D)
    Zt, Zs = sp.Zte, sp.Zte[:N_SHAP]
    f = base_model(sp, which, seed)
    Xfit = sp.Ztr[fit_subsample(len(sp.Ztr), NFIT, seed)]

    _, g1, g2, pairs = compute_dividends(gz, Zt, b)
    assert pairs == PAIRS
    fz, gt = f(Zt), gz(Zt)
    phi_f, phi_g = exact_shapley(f, Zs, b), shapley_from_components(g1[:N_SHAP], g2[:N_SHAP])

    sur = HarsanyiARSurrogate(f, b, None, TAU2).fit(Xfit)
    ale = ALE2(f).fit(Xfit)
    from interpret.glassbox import ExplainableBoostingRegressor
    ebm = ExplainableBoostingRegressor(random_state=seed, n_jobs=1, **EBM_ARGS).fit(Xfit, f(Xfit))
    predict = {"dividends": sur.predict_dividends_only, "ALE": ale.predict_surrogate,
               "surrogate": sur.predict, "EBM": lambda A: ebm.predict(np.asarray(A, float))}

    rec = {"sd_g": np.std(gt), "sd_f": np.std(fz), "f_vs_g": np.mean((fz - gt) ** 2),
           "var_g1": np.var(g1, axis=0), "var_g2": np.var(g2, axis=0),
           "shap_f_vs_g": np.mean((phi_f - phi_g) ** 2, axis=0), "var_phi_f": np.var(phi_f, axis=0)}
    for m in METHODS:
        if m == "surrogate":
            _, c1, c2, _ = sur.components(Zt)
        else:
            _, c1, c2, _ = compute_dividends(predict[m], Zt, b)
        p = predict[m](Zt)
        phi = shapley_from_components(c1[:N_SHAP], c2[:N_SHAP])
        rec[f"{m}:c1"] = np.mean((c1 - g1) ** 2, axis=0)
        rec[f"{m}:c2"] = np.mean((c2 - g2) ** 2, axis=0)
        rec[f"{m}:shap_f"] = np.mean((phi - phi_f) ** 2, axis=0)
        rec[f"{m}:shap_g"] = np.mean((phi - phi_g) ** 2, axis=0)
        rec[f"{m}:fid"] = 1 - np.mean((p - fz) ** 2) / np.var(fz)
        rec[f"{m}:vs_g"] = np.mean((p - gt) ** 2)
    # the surrogate's components are the dividends of its prediction (eq. dividendo_subrogado)
    _, s1, s2, _ = compute_dividends(sur.predict, Zt[:200], b)
    _, c1, c2, _ = sur.components(Zt[:200])
    rec["check_components"] = max(np.abs(s1 - c1).max(), np.abs(s2 - c2).max())
    os.makedirs(OUT, exist_ok=True)
    np.savez(path, **{k: np.asarray(v) for k, v in rec.items()})
    print(f"rho {rho} {which} seed {seed}: {time.time() - t0:.0f} s", flush=True)


def jobs():
    return [(rho, which, seed) for rho in RHOS for which in MODELS for seed in SEEDS]


def _word(a, b, lower=True, tol=0.001):
    """The surrogate model (a) against another explanation (b), paired by seed, with the rule of
    projected_indices.paired: tie when the 95% t interval of the difference contains zero or the mean
    difference is below tol; better or worse otherwise."""
    from scipy.stats import t as student_t
    diff = (np.asarray(b) - np.asarray(a)) if lower else (np.asarray(a) - np.asarray(b))   # > 0: surrogate better
    m = diff.mean()
    half = student_t.ppf(0.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff))
    return "tie" if (m - half <= 0 <= m + half or abs(m) < tol) else ("better" if m > 0 else "worse")


def per_seed(rho, which):
    """Per-seed values of each measure. Every distance is a root mean square difference divided by the
    standard deviation of its own reference (pooled over the variables or pairs), so 0.1 is a tenth of the
    typical size of the reference."""
    R = [dict(np.load(os.path.join(OUT, f"rho{rho}_{which}_seed{s}.npz"))) for s in SEEDS]
    sp = data(rho)                                             # g's Shapley values on the same test points
    gz = lambda Z: g(sp.scaler.inverse_transform(np.asarray(Z, float)))
    _, g1, g2, _ = compute_dividends(gz, sp.Zte[:N_SHAP], np.zeros(D))
    var_phi_g = np.var(shapley_from_components(g1, g2), axis=0).sum()
    v = {}
    for m in METHODS:
        v[m, "attr_model"] = np.array([np.sqrt(r[f"{m}:shap_f"].sum() / r["var_phi_f"].sum()) for r in R])
        v[m, "order1_g"] = np.array([np.sqrt(r[f"{m}:c1"].sum() / r["var_g1"].sum()) for r in R])
        v[m, "order2_g"] = np.array([np.sqrt(r[f"{m}:c2"].sum() / r["var_g2"].sum()) for r in R])
        v[m, "attr_g"] = np.array([np.sqrt(r[f"{m}:shap_g"].sum() / var_phi_g) for r in R])
        v[m, "fidelity"] = np.array([float(r[f"{m}:fid"]) for r in R])
        v[m, "pred_g"] = np.array([np.sqrt(float(r[f"{m}:vs_g"])) / float(r["sd_g"]) for r in R])
    v["model", "attr_g"] = np.array([np.sqrt(r["shap_f_vs_g"].sum() / var_phi_g) for r in R])
    v["model", "pred_g"] = np.array([np.sqrt(float(r["f_vs_g"])) / float(r["sd_g"]) for r in R])
    v["check"] = max(float(r["check_components"]) for r in R)
    return v


MEASURES = (("attr_model", "local attributions against the exact Shapley values of the model", True),
            ("order1_g", "components of order one against those of g", True),
            ("order2_g", "components of order two against those of g", True),
            ("attr_g", "local attributions against the Shapley values of g", True),
            ("fidelity", "fidelity to the model, R^2 (higher is better)", False),
            ("pred_g", "prediction against g, in sd of g", True))


def summary():
    out = Tee("known_truth_dependence.txt")
    cases = [(rho, w) for rho in RHOS for w in MODELS]
    A = {c: per_seed(*c) for c in cases}
    mean = lambda m, key, cs: float(np.mean([A[c][m, key].mean() for c in cs]))
    out(f"d = {D}, N = {N}, noise sd {NOISE}; g = sum sin x_j + x1 x2 + 0.5 x3 x4; seeds {list(SEEDS)}; "
        f"exact Shapley values on {N_SHAP} test points")
    out("distances: root mean square difference / standard deviation of the reference (0.1 = a tenth of its size);"
        " lower is closer")
    out(f"components of the surrogate = dividends of its prediction: max difference {max(A[c]['check'] for c in cases):.1e}")
    out("\n== mean over the nine cases (three base models x three correlations): the table of the paper")
    out(f"  {'explanation':12s} {'attributions vs model':>22s} {'order one vs g':>15s} {'order two vs g':>15s}")
    for m in METHODS:
        out(f"  {m:12s} {mean(m, 'attr_model', cases):22.3f} {mean(m, 'order1_g', cases):15.3f} "
            f"{mean(m, 'order2_g', cases):15.3f}")
    for key, title, lower in MEASURES:
        out(f"\n== {title}")
        out(f"  {'rho':>4s} {'model':9s} " + " ".join(f"{m:>10s}" for m in METHODS)
            + ("  the model" if (('model', key) in A[cases[0]]) else "")
            + "   surrogate against the best of the others | against the EBM")
        tally, tally_ebm = {}, {}
        for c in cases:
            v = A[c]
            mu = {m: v[m, key].mean() for m in METHODS}
            others = [m for m in METHODS if m != "surrogate"]
            bo = (min if lower else max)(others, key=lambda m: mu[m])
            w1 = _word(v["surrogate", key], v[bo, key], lower)
            w2 = _word(v["surrogate", key], v["EBM", key], lower)
            tally[w1] = tally.get(w1, 0) + 1
            tally_ebm[w2] = tally_ebm.get(w2, 0) + 1
            ref = f"  {v['model', key].mean():9.3f}" if ("model", key) in v else ""
            out(f"  {c[0]:4.1f} {c[1]:9s} " + " ".join(f"{mu[m]:10.3f}" for m in METHODS) + ref
                + f"   {w1:6s} ({bo})".ljust(24) + f" | {w2}")
        out(f"  surrogate against the best of the others: {tally}; against the EBM: {tally_ebm}")
        for rho in RHOS:
            cs = [c for c in cases if c[0] == rho]
            out(f"  mean at rho = {rho}: " + "  ".join(f"{m} {mean(m, key, cs):.3f}" for m in METHODS))
        for w in MODELS:
            cs = [c for c in cases if c[1] == w]
            out(f"  mean with {w:9s}: " + "  ".join(f"{m} {mean(m, key, cs):.3f}" for m in METHODS))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--quick", action="store_true", help="pipeline check: one job, cheap EBM, scratch folder")
    a = ap.parse_args()
    if a.quick:
        import tempfile
        OUT = tempfile.mkdtemp()
        EBM_ARGS.update(outer_bags=1, max_rounds=200)
        job(0.8, "xgb", 0)
        r = dict(np.load(os.path.join(OUT, "rho0.8_xgb_seed0.npz")))
        print({k: (np.round(v, 4) if np.ndim(v) == 0 else np.round(v[:3], 4)) for k, v in r.items()})
    elif a.summary:
        summary()
    else:
        for i, jb in enumerate(jobs()):
            if i % a.workers == a.worker:
                job(*jb)
