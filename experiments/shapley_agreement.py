"""
Do the local attributions resemble the model?

Reference: the exact Shapley values of the model, game (vS) at the baseline, from its 2^d coalitions.
Compared: the local attributions (eq. shapley) of four explanations of order two of the same model,
  dividends   the dividends of order <= 2 alone (the truncation f^2)
  ALE         ALE of order <= 2 of the model (ALE2 of ale2_fidelity.py)
  EBM         an EBM fitted to the predictions on the fitting sample (interpret, default hyperparameters,
              random_state = seed, one thread; a regressor on the logit in classification)
  XGB2        XGBoost with trees of depth two fitted to the same predictions (xgb2 of cheap_distillation.py:
              learning rate 0.1, trees added until the error on 15% of the fitting rows stops falling)
  surrogate   the surrogate model of the paper,
all decomposed at the same baseline (eq. dividendo; for the surrogate these are its components), and
  averaged    the averaged surrogate model (harsanyi_ar/averaged.py): a weighted mean of M_AVERAGED surrogate
              models, each with a fitting row as its baseline and its own grid, with the weights that
              leave the smallest squared error on the fitting sample, as in averaged_surrogate.py. Its
              components are those of the weighted mean at the same baseline.

Cases, none built around a function chosen by hand:
  data sets   the six cases of tab:ale2: California (d = 8), cancer (d = 10) and Wine (d = 13, three
              logits), with XGBoost and the softplus network, five seeds (protocol of common.py);
  random      K_RANDOM problems. Each draws a function from the random function generator of Friedman
              (2001, section 6.1: a sum of twenty Gaussian functions, each of a random subset of the
              variables, with random centre, shape and sign), on d = 8 Gaussian variables with pairwise
              correlation rho ~ U(0, 0.9); N = 20 000 rows, noise of standard deviation 0.25 sd(g);
              split, standardisation, fitting sample of 4000 rows and both base models as on California.

Distance of an explanation to the model: root mean square difference between its attributions and the
exact Shapley values, on up to 1000 test points, divided by the standard deviation of the exact values
(pooled over the variables): 0.1 is a tenth of their size. On Wine, mean over the three logits; on the
data sets, mean over the five seeds. The fidelity (R^2 to the model on the test set) is stored too.

One file per case and stage in results/shapley_agreement/ (resumable):
    python experiments/shapley_agreement.py --stage core               # ~10 min
    python experiments/shapley_agreement.py --stage ebm --worker 0 --workers 2 &    # 70 jobs, median 5 min each
    python experiments/shapley_agreement.py --stage ebm --worker 1 --workers 2      # (--only name,name: chosen cases)
    python experiments/shapley_agreement.py --stage averaged --worker 0 --workers 2 &   # the averaged surrogate model,
    python experiments/shapley_agreement.py --stage averaged --worker 1 --workers 2     # ~1 min each
    python experiments/shapley_agreement.py --stage xgb2 --worker 0 --workers 2 &       # XGBoost of depth two fitted to
    python experiments/shapley_agreement.py --stage xgb2 --worker 1 --workers 2         # the predictions, ~1 min each
    python experiments/shapley_agreement.py --stage marginal           # the three cheap explanations under the marginal game
    python experiments/shapley_agreement.py --stage marginal_ebm --worker 0 --workers 2   # the EBM under it (fitted again,
    python experiments/shapley_agreement.py --stage marginal_ebm --worker 1 --workers 2   # kept in cache/shapley_agreement/)
    python experiments/shapley_agreement.py --stage marginal_xgb2 --worker 0 --workers 2 &   # XGBoost of depth two under it
    python experiments/shapley_agreement.py --stage marginal_xgb2 --worker 1 --workers 2
    python experiments/shapley_agreement.py --summary
"""
from __future__ import annotations
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import time
import warnings
from math import factorial
import numpy as np

warnings.simplefilter("ignore")
from common import (Split, load, train_mlp, fit_subsample, Tee, TAU2, NFIT, SEEDS, TEST_SIZE, XGB_CALIFORNIA,
                    RESULTS)
from harsanyi_ar import AveragedSurrogate, HarsanyiARSurrogate, TorchModel
from harsanyi_ar.dividends import compute_dividends
from ale2_fidelity import ALE2, outputs

D_RANDOM, N_RANDOM, K_RANDOM, NOISE_SHARE, RHO_MAX, N_SHAP = 8, 20_000, 20, 0.25, 0.9, 1000
RHO_SPLIT = 0.65              # every case where the surrogate is not the closest has rho above it (summary)
N_MARG, B_MARG = 100, 30      # marginal game: test points and background rows (10 rows when d > 10)
DATASETS, MODELS = ("california", "cancer", "wine"), ("xgb", "net")
CHEAP, METHODS = ("dividends", "ALE", "surrogate"), ("dividends", "ALE", "EBM", "XGB2", "surrogate")
FIVE = METHODS + ("averaged",)      # with the averaged surrogate model
M_AVERAGED = 10                     # its models, drawn as in averaged_surrogate.py
OUT = os.path.join(RESULTS, "shapley_agreement")
CACHE = os.path.join(os.path.dirname(RESULTS), "cache", "shapley_agreement")     # fitted EBMs (not results)


# ------------------------------------------------------------------ random problems
def friedman_function(rng, d, L):
    """A function of the random function generator of Friedman (2001), section 6.1:
    g(x) = sum_{l=1}^{20} a_l exp(-(z_l - mu_l)' V_l (z_l - mu_l) / 2), with a_l ~ U[-1, 1], z_l a random
    subset of the variables of size floor(1.5 + r), r ~ Exp(mean 2), mu_l drawn from the distribution of the
    inputs, V_l = U D U' with U a random orthonormal matrix and the square roots of the eigenvalues ~ U[0.1, 2]."""
    terms = []
    for _ in range(20):
        a = rng.uniform(-1.0, 1.0)
        n_l = int(min(np.floor(1.5 + rng.exponential(2.0)), d))
        idx = rng.permutation(d)[:n_l]
        mu = (L @ rng.normal(size=d))[idx]
        Q, R = np.linalg.qr(rng.normal(size=(n_l, n_l)))
        Q = Q * np.sign(np.diag(R))
        V = (Q * rng.uniform(0.1, 2.0, size=n_l) ** 2) @ Q.T
        terms.append((a, idx, mu, V))

    def g(X):
        out = np.zeros(len(X))
        for a, idx, mu, V in terms:
            Z = X[:, idx] - mu
            out += a * np.exp(-0.5 * np.einsum("ni,ij,nj->n", Z, V, Z))
        return out
    return g, [len(t[1]) for t in terms]


def random_problem(k):
    rng = np.random.RandomState(7000 + k)
    d = D_RANDOM
    rho = rng.uniform(0.0, RHO_MAX)
    C = np.full((d, d), rho)
    np.fill_diagonal(C, 1.0)
    L = np.linalg.cholesky(C)
    g, sizes = friedman_function(rng, d, L)
    X = rng.normal(size=(N_RANDOM, d)) @ L.T
    gx = g(X)
    y = gx + NOISE_SHARE * gx.std() * rng.normal(size=N_RANDOM)
    return Split(X, y, [f"x{j + 1}" for j in range(d)], "regression", TEST_SIZE, False), rho, sizes


# ------------------------------------------------------------------ Shapley values
def exact_shapley(f, X, b, max_rows=300_000):
    """Exact baseline Shapley values of f at the rows of X: all 2^d coalitions, absent variables at b."""
    n, d = X.shape
    m = 1 << d
    masks = ((np.arange(m)[:, None] >> np.arange(d)) & 1).astype(bool)
    V = np.empty((m, n))
    step = max(1, max_rows // n)
    for s in range(0, m, step):
        M = masks[s:s + step]
        A = np.where(M[:, None, :], X[None, :, :], b[None, None, :]).reshape(-1, d)
        V[s:s + step] = np.asarray(f(A), float).reshape(len(M), n)
    size = masks.sum(axis=1)
    w = np.array([factorial(s) * factorial(d - s - 1) / factorial(d) for s in range(d)])
    idx = np.arange(m)
    phi = np.zeros((n, d))
    for j in range(d):
        T = idx[~masks[:, j]]
        phi[:, j] = (w[size[T]][:, None] * (V[T | (1 << j)] - V[T])).sum(axis=0)
    return phi, float(np.abs(phi.sum(axis=1) - (V[m - 1] - V[0])).max())


def attributions(c1, c2, pairs):
    """Shapley values of an order-two model from its components at the baseline, eq. (shapley)."""
    phi = c1.copy()
    for p, (i, j) in enumerate(pairs):
        phi[:, i] += 0.5 * c2[:, p]
        phi[:, j] += 0.5 * c2[:, p]
    return phi


# ------------------------------------------------------------------ one model output
def evaluate(f, Xfit, Zt, seed, stage):
    d = Xfit.shape[1]
    b = np.zeros(d)
    Zs = Zt[:N_SHAP]
    phi_f, eff = exact_shapley(f, Zs, b)
    fz = f(Zt)
    rec = {"var_phi": float(np.var(phi_f, axis=0).sum()), "efficiency": eff}

    def add(name, c1, c2, pairs, pred):
        rec[f"{name}:sse"] = float(np.mean((attributions(c1, c2, pairs) - phi_f) ** 2, axis=0).sum())
        rec[f"{name}:fid"] = float(1 - np.mean((pred - fz) ** 2) / np.var(fz))

    if stage == "core":
        sur = HarsanyiARSurrogate(f, b, None, TAU2).fit(Xfit)
        ale = ALE2(f).fit(Xfit)
        _, c1, c2, pairs = compute_dividends(f, Zs, b)
        add("dividends", c1, c2, pairs, sur.predict_dividends_only(Zt))
        _, c1, c2, pairs = compute_dividends(ale.predict_surrogate, Zs, b)
        add("ALE", c1, c2, pairs, ale.predict_surrogate(Zt))
        _, c1, c2, pairs = sur.components(Zs)
        add("surrogate", c1, c2, pairs, sur.predict(Zt))
    elif stage == "averaged":
        rows = np.random.RandomState(1000 + seed).permutation(len(Xfit))[:M_AVERAGED]
        avg = AveragedSurrogate(f, b, Xfit[rows], n_bins=None, tau2_method=TAU2).fit(Xfit)
        _, c1, c2, pairs = avg.components(Zs)
        add("averaged", c1, c2, pairs, avg.predict(Zt))
    elif stage == "xgb2":
        from cheap_distillation import fit_xgb2
        t0 = time.time()
        m = fit_xgb2(Xfit, f(Xfit), seed)
        rec["XGB2:fit_s"] = time.time() - t0
        p = lambda A: m.predict(np.asarray(A, np.float32)).astype(float)
        _, c1, c2, pairs = compute_dividends(p, Zs, b)
        add("XGB2", c1, c2, pairs, p(Zt))
    else:
        from interpret.glassbox import ExplainableBoostingRegressor
        t0 = time.time()
        ebm = ExplainableBoostingRegressor(random_state=seed, n_jobs=1).fit(Xfit, f(Xfit))
        rec["EBM:fit_s"] = time.time() - t0
        p = lambda A: ebm.predict(np.asarray(A, float))
        _, c1, c2, pairs = compute_dividends(p, Zs, b)
        add("EBM", c1, c2, pairs, p(Zt))
    return rec


def evaluate_marginal(f, Xfit, Zt, seed):
    """The same comparison with the other usual definition of the game: an absent variable takes the
    values of a background sample instead of the baseline (the marginal game of SHAP). Its Shapley values
    are the mean, over the background rows z, of the Shapley values of the game with baseline z; for a
    function of order two these follow from its dividends at z. Reference: the model, all 2^d coalitions.
    The explanations are the same functions as in the core stage (the surrogate is still built at b = 0)."""
    d = Xfit.shape[1]
    b = np.zeros(d)
    Zs = Zt[:N_MARG]
    B = B_MARG if d <= 10 else 10
    bg = Xfit[np.random.RandomState(900 + seed).choice(len(Xfit), B, replace=False)]
    sur = HarsanyiARSurrogate(f, b, None, TAU2).fit(Xfit)
    ale = ALE2(f).fit(Xfit)
    F = {"dividends": sur.predict_dividends_only, "ALE": ale.predict_surrogate, "surrogate": sur.predict}
    ref = np.mean([exact_shapley(f, Zs, z)[0] for z in bg], axis=0)
    rec = {"var_phi": float(np.var(ref, axis=0).sum()), "background": B}
    for m, fn in F.items():
        phi = np.mean([attributions(*compute_dividends(fn, Zs, z)[1:]) for z in bg], axis=0)
        rec[f"{m}:sse"] = float(np.mean((phi - ref) ** 2, axis=0).sum())
    return rec


def evaluate_marginal_ebm(f, Xfit, Zt, seed, tag):
    """The EBM under the marginal game of evaluate_marginal: the same background rows and reference. The EBM
    is the one of the ebm stage (same data, random_state and thread count), fitted again and kept in
    cache/shapley_agreement/ so that it is not fitted a third time."""
    import pickle
    from interpret.glassbox import ExplainableBoostingRegressor
    d = Xfit.shape[1]
    Zs = Zt[:N_MARG]
    B = B_MARG if d <= 10 else 10
    bg = Xfit[np.random.RandomState(900 + seed).choice(len(Xfit), B, replace=False)]
    path = os.path.join(CACHE, f"ebm_{tag}.pkl")
    if os.path.exists(path):
        with open(path, "rb") as fh:
            ebm = pickle.load(fh)
    else:
        ebm = ExplainableBoostingRegressor(random_state=seed, n_jobs=1).fit(Xfit, f(Xfit))
        os.makedirs(CACHE, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(ebm, fh)
    p = lambda A: ebm.predict(np.asarray(A, float))
    ref = np.mean([exact_shapley(f, Zs, z)[0] for z in bg], axis=0)
    phi = np.mean([attributions(*compute_dividends(p, Zs, z)[1:]) for z in bg], axis=0)
    fz = f(Zt)
    return {"var_phi": float(np.var(ref, axis=0).sum()), "background": B,
            "EBM:sse": float(np.mean((phi - ref) ** 2, axis=0).sum()),
            "EBM:fid": float(1 - np.mean((p(Zt) - fz) ** 2) / np.var(fz))}


def evaluate_marginal_xgb2(f, Xfit, Zt, seed):
    """XGBoost of depth two under the marginal game of evaluate_marginal: the model of the xgb2 stage
    (fit_xgb2 gives the same model for the same seed), the same background rows and reference."""
    from cheap_distillation import fit_xgb2
    d = Xfit.shape[1]
    Zs = Zt[:N_MARG]
    B = B_MARG if d <= 10 else 10
    bg = Xfit[np.random.RandomState(900 + seed).choice(len(Xfit), B, replace=False)]
    m = fit_xgb2(Xfit, f(Xfit), seed)
    p = lambda A: m.predict(np.asarray(A, np.float32)).astype(float)
    ref = np.mean([exact_shapley(f, Zs, z)[0] for z in bg], axis=0)
    phi = np.mean([attributions(*compute_dividends(p, Zs, z)[1:]) for z in bg], axis=0)
    fz = f(Zt)
    return {"var_phi": float(np.var(ref, axis=0).sum()), "background": B,
            "XGB2:sse": float(np.mean((phi - ref) ** 2, axis=0).sum()),
            "XGB2:fid": float(1 - np.mean((p(Zt) - fz) ** 2) / np.var(fz))}


# ------------------------------------------------------------------ cases
def jobs():
    J = [("random", k, w) for k in range(K_RANDOM) for w in MODELS]
    J += [(ds, s, w) for ds in DATASETS for w in MODELS for s in SEEDS]
    return J


def name(job):
    kind, a, w = job
    return f"random{a:02d}_{w}" if kind == "random" else f"{kind}_{w}_seed{a}"


def run(job, stage):
    path = os.path.join(OUT, f"{stage}_{name(job)}.npz")
    if os.path.exists(path):
        return
    t0 = time.time()
    kind, a, w = job
    extra = {}
    if kind == "random":
        sp, rho, sizes = random_problem(a)
        extra = {"rho": rho, "max_order": max(sizes)}
        if w == "xgb":
            import xgboost as xgb
            m = xgb.XGBRegressor(random_state=a, n_jobs=1, **XGB_CALIFORNIA).fit(sp.Ztr, sp.ytr)
            fs = [lambda A, m=m: m.predict(np.asarray(A, np.float32)).astype(float)]
        else:
            fs = [TorchModel(train_mlp(sp, "california", "softplus", a), sp.d).predict]
        Xfit, seed = sp.Ztr[fit_subsample(len(sp.Ztr), NFIT, a)], a
    else:
        sp, seed = load(kind), a
        fs = [lambda A, p=p: np.asarray(p(A), float) for p in outputs(sp, kind, w, seed)]
        Xfit = sp.Ztr[fit_subsample(len(sp.Ztr), NFIT, seed)] if kind == "california" else sp.Ztr
    recs = [evaluate_marginal(f, Xfit, sp.Zte, seed) if stage == "marginal" else
            evaluate_marginal_ebm(f, Xfit, sp.Zte, seed, f"{name(job)}_{k}") if stage == "marginal_ebm" else
            evaluate_marginal_xgb2(f, Xfit, sp.Zte, seed) if stage == "marginal_xgb2" else
            evaluate(f, Xfit, sp.Zte, seed, stage) for k, f in enumerate(fs)]
    os.makedirs(OUT, exist_ok=True)
    np.savez(path, **{k: np.array([r[k] for r in recs]) for k in recs[0]}, **extra)
    print(f"{stage} {name(job)}: {time.time() - t0:.0f} s", flush=True)


# ------------------------------------------------------------------ summary
def case_values():
    """{case label: {method: (distance, fidelity)}}; data sets: mean over the seeds (and the logits)."""
    def read(job):
        vals = {}
        for stage, methods in (("core", CHEAP), ("ebm", ("EBM",)), ("averaged", ("averaged",)), ("xgb2", ("XGB2",))):
            path = os.path.join(OUT, f"{stage}_{name(job)}.npz")
            if not os.path.exists(path):
                continue
            r = np.load(path)
            for m in methods:
                vals[m] = (float(np.mean(np.sqrt(r[f"{m}:sse"] / r["var_phi"]))), float(np.mean(r[f"{m}:fid"])))
            if stage == "core":
                vals["_"] = {k: float(r[k]) for k in ("rho", "max_order") if k in r}
                vals["_"]["efficiency"] = float(np.max(r["efficiency"]))
        return vals

    cases = {}
    for ds in DATASETS:
        for w in MODELS:
            V = [read((ds, s, w)) for s in SEEDS]
            cases[f"{ds}, {w}"] = {m: tuple(np.mean([v[m] for v in V], axis=0)) for m in FIVE
                                   if all(m in v for v in V)}
            cases[f"{ds}, {w}"]["_"] = {"efficiency": max(v["_"]["efficiency"] for v in V if "_" in v)} \
                if any("_" in v for v in V) else {}
    for k in range(K_RANDOM):
        for w in MODELS:
            v = read(("random", k, w))
            if v:
                cases[f"random {k:02d}, {w}"] = v
    return cases


def summary(tie=0.005):
    out = Tee("shapley_agreement.txt")
    C = case_values()
    have = [m for m in METHODS if all(m in v for v in C.values())]
    out(f"distance of the local attributions to the exact Shapley values of the model, / sd of the exact values "
        f"(0.1 = a tenth of their size); methods complete in every case: {have}")
    out(f"\n{'case':22s} " + " ".join(f"{m:>10s}" for m in METHODS) + "   closest (within %.3f)" % tie
        + "      fidelity: " + " ".join(f"{m:>9s}" for m in METHODS))
    wins = {m: 0 for m in have}
    for label, v in C.items():
        d = {m: v[m][0] for m in have}
        best = min(d.values())
        close = [m for m in have if d[m] <= best + tie]
        for m in close:
            wins[m] += 1
        info = v.get("_", {})
        tag = f"  rho {info['rho']:.2f}, max order {int(info['max_order'])}" if "rho" in info else ""
        out(f"{label:22s} " + " ".join((f"{v[m][0]:10.3f}" if m in v else f"{'--':>10s}") for m in METHODS)
            + f"   {', '.join(close):28s}" + " ".join((f"{v[m][1]:9.3f}" if m in v else f"{'--':>9s}") for m in METHODS)
            + tag)
    groups = {"all": list(C), "data sets": [c for c in C if not c.startswith("random")],
              "random problems": [c for c in C if c.startswith("random")]}
    for gname, labels in groups.items():
        if not labels:
            continue
        out(f"\n== {gname}: {len(labels)} cases")
        out(f"  {'explanation':12s} {'median':>8s} {'mean':>8s} {'max':>8s} {'closest in':>11s} {'median fidelity':>16s}")
        for m in have:
            x = np.array([C[c][m][0] for c in labels])
            fid = np.array([C[c][m][1] for c in labels])
            w = sum(C[c][m][0] <= min(C[c][q][0] for q in have) + tie for c in labels)
            out(f"  {m:12s} {np.median(x):8.3f} {x.mean():8.3f} {x.max():8.3f} {w:6d} of {len(labels):2d} {np.median(fid):16.3f}")
    if "surrogate" in have:
        out("\n== cases where another explanation is closer than the surrogate model by more than the tie")
        for label, v in C.items():
            d = {m: v[m][0] for m in have}
            if d["surrogate"] > min(d.values()) + tie:
                info = v.get("_", {})
                out(f"  {label:22s} " + "  ".join(f"{m} {d[m]:.3f}" for m in have)
                    + "  | fidelity: " + "  ".join(f"{m} {v[m][1]:.3f}" for m in have)
                    + (f"  | rho {info['rho']:.2f}" if "rho" in info else ""))
        out("\n== fidelity to the model (R^2 on the test set): cases where each explanation is the most faithful"
            " (within 0.001)")
        for gname, labels in groups.items():
            if labels:
                out(f"  {gname:16s} " + "  ".join(
                    f"{m} {sum(C[c][m][1] >= max(C[c][q][1] for q in have) - 0.001 for c in labels)}" for m in have)
                    + f"  of {len(labels)}")
        net_hi = [c for c in C if c.startswith("random") and c.endswith("net") and C[c]["_"]["rho"] >= 0.65]
        out(f"  networks on random problems with rho >= 0.65 ({len(net_hi)} cases): ALE more faithful than the "
            f"surrogate in {sum(C[c]['ALE'][1] > C[c]['surrogate'][1] + 0.001 for c in net_hi)}")
    if len(have) == len(METHODS):
        out(f"\n== the table of the paper: cases in which the surrogate model is the closest of the four to the model"
            f" (fidelity within 0.001 of the highest; distance of the attributions within {tie} of the smallest)")
        rho = lambda c: C[c]["_"]["rho"]
        rnd = [c for c in C if c.startswith("random")]
        rows = [("data sets (the six cases of tab:ale2)", [c for c in C if not c.startswith("random")]),
                (f"random problems, rho < {RHO_SPLIT}", [c for c in rnd if rho(c) < RHO_SPLIT]),
                (f"random problems, rho > {RHO_SPLIT}, XGBoost", [c for c in rnd if rho(c) >= RHO_SPLIT and c.endswith("xgb")]),
                (f"random problems, rho > {RHO_SPLIT}, network", [c for c in rnd if rho(c) >= RHO_SPLIT and c.endswith("net")])]
        out(f"  {'cases':42s} {'most faithful':>14s} {'closest attributions':>21s} {'median distance':>16s} {'median fidelity':>16s}")
        for label, cs in rows + [("all", list(C))]:
            mf = sum(C[c]["surrogate"][1] >= max(C[c][m][1] for m in METHODS) - 0.001 for c in cs)
            ca = sum(C[c]["surrogate"][0] <= min(C[c][m][0] for m in METHODS) + tie for c in cs)
            out(f"  {label:42s} {mf:8d} of {len(cs):2d} {ca:15d} of {len(cs):2d} "
                f"{np.median([C[c]['surrogate'][0] for c in cs]):16.3f} {np.median([C[c]['surrogate'][1] for c in cs]):16.3f}")
        rr = sorted({round(rho(c), 2) for c in rnd})
        out(f"  correlations of the twenty random problems: {rr}")
        out("  cases where the surrogate model is not the most faithful: "
            + "; ".join(f"{c} (rho {rho(c):.2f}): surrogate {C[c]['surrogate'][1]:.3f}, best "
                        f"{max(METHODS, key=lambda m: C[c][m][1])} {max(C[c][m][1] for m in METHODS):.3f}"
                        if c.startswith('random') else f"{c}: surrogate {C[c]['surrogate'][1]:.3f}, best "
                        f"{max(METHODS, key=lambda m: C[c][m][1])} {max(C[c][m][1] for m in METHODS):.3f}"
                        for c in C if C[c]["surrogate"][1] < max(C[c][m][1] for m in METHODS) - 0.001))
        fits = [float(np.sum(np.load(os.path.join(OUT, f)) ["EBM:fit_s"])) for f in sorted(os.listdir(OUT)) if f.startswith("ebm_")]
        out(f"  EBM: {len(fits)} jobs, fit time per job median {np.median(fits):.0f} s, total {np.sum(fits) / 3600:.1f} h (one thread)")
        if all("averaged" in v for v in C.values()):
            # the averaged surrogate model takes the place of the surrogate model in the comparison of four
            place = ("dividends", "ALE", "EBM", "averaged")
            out(f"\n== the averaged surrogate model (M = {M_AVERAGED}) in the place of the surrogate model: the same counts, and "
                "those of the EBM with each of the two")
            out(f"  {'cases':42s} {'most faithful':>14s} {'closest attributions':>21s} {'median distance':>16s} "
                f"{'median fidelity':>16s}   EBM most faithful: with the surrogate model, with the averaged one")
            for label, cs in rows + [("all", list(C))]:
                mf = sum(C[c]["averaged"][1] >= max(C[c][m][1] for m in place) - 0.001 for c in cs)
                ca = sum(C[c]["averaged"][0] <= min(C[c][m][0] for m in place) + tie for c in cs)
                e4 = sum(C[c]["EBM"][1] >= max(C[c][m][1] for m in METHODS) - 0.001 for c in cs)
                e5 = sum(C[c]["EBM"][1] >= max(C[c][m][1] for m in place) - 0.001 for c in cs)
                out(f"  {label:42s} {mf:8d} of {len(cs):2d} {ca:15d} of {len(cs):2d} "
                    f"{np.median([C[c]['averaged'][0] for c in cs]):16.3f} {np.median([C[c]['averaged'][1] for c in cs]):16.3f}"
                    f"   {e4:2d}, {e5:2d}")
            gain = np.array([C[c]["averaged"][1] - C[c]["surrogate"][1] for c in C])
            near = np.array([C[c]["surrogate"][0] - C[c]["averaged"][0] for c in C])
            out(f"  against the surrogate model, over the {len(C)} cases: fidelity higher by more than 0.001 in {int((gain > 0.001).sum())} "
                f"and lower in {int((gain < -0.001).sum())}, attributions closer by more than {tie} in {int((near > tie).sum())} "
                f"and further in {int((near < -tie).sum())}")
    eff = max(v["_"]["efficiency"] for v in C.values() if v.get("_"))
    out(f"\nefficiency of the exact values, max |sum phi - (f(x) - f(b))| over the cases: {eff:.1e}")
    rhos = [v["_"]["rho"] for c, v in C.items() if c.endswith("xgb") and "rho" in v.get("_", {})]
    if rhos:
        out(f"random problems: rho from {min(rhos):.2f} to {max(rhos):.2f}; "
            f"{sum(r >= 0.5 for r in rhos)} of {len(rhos)} with rho >= 0.5")


def summary_marginal(tie=0.005):
    """The comparison of the attributions under the marginal game, next to that under the baseline game."""
    out = Tee("shapley_agreement_marginal.txt")
    C = case_values()

    def read(job):
        path = os.path.join(OUT, f"marginal_{name(job)}.npz")
        if not os.path.exists(path):
            return None
        r = np.load(path)
        v = {m: float(np.mean(np.sqrt(r[f"{m}:sse"] / r["var_phi"]))) for m in METHODS if f"{m}:sse" in r}
        e = os.path.join(OUT, f"marginal_ebm_{name(job)}.npz")          # the EBM, from --stage marginal_ebm
        if os.path.exists(e):
            re_ = np.load(e)
            assert np.allclose(re_["var_phi"], r["var_phi"], rtol=1e-9), name(job)     # same reference
            v["EBM"] = float(np.mean(np.sqrt(re_["EBM:sse"] / re_["var_phi"])))
        x = os.path.join(OUT, f"marginal_xgb2_{name(job)}.npz")         # XGBoost of depth two, from --stage marginal_xgb2
        if os.path.exists(x):
            rx = np.load(x)
            assert np.allclose(rx["var_phi"], r["var_phi"], rtol=1e-9), name(job)
            v["XGB2"] = float(np.mean(np.sqrt(rx["XGB2:sse"] / rx["var_phi"])))
        return v

    M = {}
    for ds in DATASETS:
        for w in MODELS:
            V = [read((ds, s, w)) for s in SEEDS]
            if all(v is not None for v in V):
                M[f"{ds}, {w}"] = {m: float(np.mean([v[m] for v in V])) for m in V[0] if all(m in v for v in V)}
    for k in range(K_RANDOM):
        for w in MODELS:
            v = read(("random", k, w))
            if v is not None:
                M[f"random {k:02d}, {w}"] = v
    have = [m for m in METHODS if M and all(m in v for v in M.values())]
    n_ebm = sum("EBM" in v for v in M.values())
    if 0 < n_ebm < len(M):
        out(f"(the EBM under the marginal game is ready in {n_ebm} of {len(M)} cases: left out until it is in all)")
    out("marginal game: an absent variable takes the values of a background sample of the fitting rows "
        f"({B_MARG} rows; 10 when d > 10), on {N_MARG} test points; reference: the exact Shapley values of the model")
    out(f"methods in every case: {have}; distance / sd of the exact values; closest: within {tie}")
    out(f"\n{'case':22s} " + " ".join(f"{m:>10s}" for m in have) + "   closest (marginal game)        closest (baseline game, same methods)")
    rho = lambda c: C[c]["_"].get("rho")
    for c, v in M.items():
        best = min(v[m] for m in have)
        close = [m for m in have if v[m] <= best + tie]
        bb = min(C[c][m][0] for m in have)
        close_b = [m for m in have if C[c][m][0] <= bb + tie]
        out(f"{c:22s} " + " ".join(f"{v[m]:10.3f}" for m in have) + f"   {', '.join(close):30s} {', '.join(close_b)}"
            + (f"   rho {rho(c):.2f}" if rho(c) is not None else ""))
    rnd = [c for c in M if c.startswith("random")]
    rows = [("data sets", [c for c in M if not c.startswith("random")]),
            (f"random, rho < {RHO_SPLIT}", [c for c in rnd if rho(c) < RHO_SPLIT]),
            (f"random, rho > {RHO_SPLIT}, XGBoost", [c for c in rnd if rho(c) >= RHO_SPLIT and c.endswith("xgb")]),
            (f"random, rho > {RHO_SPLIT}, network", [c for c in rnd if rho(c) >= RHO_SPLIT and c.endswith("net")]),
            ("all", list(M))]
    out(f"\n{'cases':32s} {'n':>3s}   closest under the marginal game" + " " * 22 + "closest under the baseline game (same methods)")
    for label, cs in rows:
        def count(val):
            w = {m: 0 for m in have}
            for c in cs:
                best = min(val(c, m) for m in have)
                for m in have:
                    w[m] += val(c, m) <= best + tie
            return ", ".join(f"{m} {k}" for m, k in sorted(w.items(), key=lambda t: -t[1]) if k)
        out(f"{label:32s} {len(cs):3d}   {count(lambda c, m: M[c][m]):52s} {count(lambda c, m: C[c][m][0])}")
    out("\nmedian distance over the cases: " + ", ".join(f"{m} {np.median([M[c][m] for c in M]):.3f}" for m in have)
        + "   (baseline game: " + ", ".join(f"{m} {np.median([C[c][m][0] for c in M]):.3f}" for m in have) + ")")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("core", "ebm", "averaged", "xgb2", "marginal", "marginal_ebm", "marginal_xgb2"),
                    default="core")
    ap.add_argument("--budget", type=float, default=0.0, help="minutes after which no new case is started (0: no limit)")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--reverse", action="store_true", help="take the jobs of this worker from the last one")
    ap.add_argument("--only", default="", help="comma-separated case names, e.g. california_xgb_seed2")
    a = ap.parse_args()
    if a.summary:
        summary()
        if any(f.startswith("marginal_") for f in os.listdir(OUT)):
            summary_marginal()
    else:
        mine = [jb for i, jb in enumerate(jobs()) if i % a.workers == a.worker]
        if a.only:
            mine = [jb for jb in jobs() if name(jb) in a.only.split(",")]
        t_start = time.time()
        for jb in (mine[::-1] if a.reverse else mine):
            if a.budget and time.time() - t_start > 60 * a.budget:
                break
            run(jb, a.stage)
