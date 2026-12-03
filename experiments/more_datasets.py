"""
More data sets, larger and with mixed variables, with the treatment of
categorical variables (levels in the order of their mean response, baseline at the mode).

Data sets (prepare_more_datasets.py; d from 12 to 81):
  bike (12, 6 categorical), adult (14, 8), bank (16, 9), house_16H (16), cpu_act (21), credit (23, 3),
  pol (26) and superconductivity (81). Regression targets are standardised with the training rows.

Protocol, that of section 4.1: the same 80/20 split for every seed (stratified in classification), five
seeds, a fitting sample of 4000 training rows drawn with the seed, k = 2, bins by the rule, no shrinkage.
Base models with the settings of California: XGBoost (200 trees of depth 4) and the softplus network
(two hidden layers of 64 units, 120 epochs); the explained output is the prediction in regression and
the logit in classification.

Categorical variables. Each is one variable of the model and one player of the game. Its levels are
coded 0, 1, ... in the order of their mean response on the training rows, the code is standardised like
any other column and the baseline coordinate is the mode, so that the masked points are valid inputs.
The grid is the quantile grid of the code, as for any other variable: levels with few rows share a
cell. --stage levels fits the alternative, one node per level (categorical=...), which is as faithful
with XGBoost and less faithful with the network on bank (see the summary). XGBoost takes the code as a
number; the network takes one indicator per level (the levels of the training rows; any other value goes
to the nearest level).

Compared, as models of order two of each base model: the dividends alone, ALE of order <= 2, the
surrogate model and an EBM fitted to the predictions on the fitting sample (interpret, default
hyperparameters, one thread, random_state = seed).
  fidelity      R^2 to the base model on the first N_TEST = 2000 test rows (stages core and ebm);
  attributions  distance of the local attributions to the exact Shapley values of the model, game (vS)
                at the baseline, as in shapley_agreement.py (stage shapley): all 2^d coalitions, on 200
                test points up to d = 16, 20 at d = 21, 12 at d = 23 and 4 at d = 26; out of reach at
                d = 81. Shapley-Taylor and Faith-Shap need the same coalitions at every fitting point
                and are left out.
Times are wall-clock on one thread (stage time: one case at a time on a free core); evaluations are rows
passed to the model.

One file per case and stage in results/more_datasets/ (resumable); the fitted EBMs are kept in
cache/more_datasets/ (not results):
    python experiments/more_datasets.py --stage core [--datasets a,b] [--models xgb,net] [--seeds 0,1]
    python experiments/more_datasets.py --stage ebm --seeds 0,1,2,3,4 [--budget MINUTES]
    python experiments/more_datasets.py --stage shapley --seeds 0,1,2,3,4      # needs the EBMs of stage ebm
    python experiments/more_datasets.py --stage levels --datasets bike,adult,bank,credit --seeds 0,1,2,3,4
    python experiments/more_datasets.py --stage time --datasets superconductivity   # seed 0, alone
    python experiments/more_datasets.py --stage median         # seed 0: baseline at the median of each numeric variable
    python experiments/more_datasets.py --stage qt             # seed 0: numeric inputs mapped to normal quantiles first
    python experiments/more_datasets.py --stage allrows        # seed 0: every training row as fitting sample
    python experiments/more_datasets.py --summary              # more_datasets.txt, _who.txt, _attributions.txt
    python experiments/more_datasets.py --latex                # the rows of tab:datos
The EBM of superconductivity takes about an hour a fit and has one seed.
"""
from __future__ import annotations
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import pickle
import time
import warnings
import numpy as np
from sklearn.model_selection import train_test_split

warnings.simplefilter("ignore")
from common import (Split, train_mlp, fit_subsample, Tee, TAU2, NFIT, SEEDS, TEST_SIZE, SPLIT_SEED,
                    XGB_CALIFORNIA, RESULTS, ROOT)
import harsanyi_ar.dividends as _dividends
from harsanyi_ar import HarsanyiARSurrogate, TorchModel
from harsanyi_ar.dividends import compute_dividends
from ale2_fidelity import ALE2

_dividends.MAX_ROWS = 200_000          # rows per model call: bounds the memory at d = 81 (the values do not change)
DATASETS = ("bike", "adult", "bank", "house_16H", "cpu_act", "credit", "pol", "superconductivity")
MODELS = ("xgb", "net")
CHEAP = ("dividends", "ALE", "surrogate")
N_TEST = 2000
OUT = os.path.join(RESULTS, "more_datasets")
CACHE = os.path.join(ROOT, "cache", "more_datasets")     # fitted EBMs, to reuse them (not results)


# ------------------------------------------------------------------ data
def load_more(name, transform=None):
    """Split of a prepared data set, the indices of its categorical variables and the baseline.
    transform="quantile": every numeric variable is first mapped to the normal quantiles of its training
    rows (sklearn QuantileTransformer), a usual preprocessing for networks on heavy-tailed inputs."""
    z = np.load(os.path.join(ROOT, "data", "more", f"{name}.npz"))
    X, y, cat, task = z["X"].astype(float).copy(), z["y"].astype(float), z["categorical"], str(z["task"])
    stratify = task == "binary"
    tr, _ = train_test_split(np.arange(len(X)), test_size=TEST_SIZE, random_state=SPLIT_SEED,
                             stratify=y if stratify else None)
    if transform == "quantile":
        from sklearn.preprocessing import QuantileTransformer
        num = np.flatnonzero(~cat)
        qt = QuantileTransformer(n_quantiles=min(1000, len(tr)), output_distribution="normal", random_state=0)
        qt.fit(X[tr][:, num])
        X[:, num] = qt.transform(X[:, num])
    for j in np.flatnonzero(cat):                    # levels in the order of their mean response (training rows)
        levels = np.unique(X[:, j])
        mean = [y[tr][X[tr, j] == v].mean() if np.any(X[tr, j] == v) else np.inf for v in levels]
        rank = np.empty(len(levels))
        rank[np.argsort(mean, kind="stable")] = np.arange(len(levels))
        X[:, j] = rank[np.searchsorted(levels, X[:, j])]
    if task == "regression":
        y = (y - y[tr].mean()) / y[tr].std()
    sp = Split(X, y if task == "regression" else y.astype(int), [str(s) for s in z["names"]], task, TEST_SIZE,
               stratify)
    assert np.array_equal(sp.idx_train, tr)
    cat_idx = [int(j) for j in np.flatnonzero(cat)]
    b = np.zeros(sp.d)
    for j in cat_idx:                                # the mode, in the standardised coding
        v, c = np.unique(sp.Ztr[:, j], return_counts=True)
        b[j] = v[np.argmax(c)]
    return sp, cat_idx, b


# ------------------------------------------------------------------ base models
class _Design:
    """Inputs of the network when there are categorical variables: the numeric columns and one
    indicator per level of each categorical variable."""

    def __init__(self, sp, cat_idx):
        self.num = [j for j in range(sp.d) if j not in cat_idx]
        self.cat = list(cat_idx)
        self.levels = {j: np.unique(sp.Ztr[:, j]) for j in self.cat}
        self.mid = {j: (self.levels[j][:-1] + self.levels[j][1:]) / 2 for j in self.cat}
        self.eye = {j: np.eye(len(self.levels[j])) for j in self.cat}

    def __call__(self, Z):
        Z = np.asarray(Z, float)
        return np.hstack([Z[:, self.num]] + [self.eye[j][np.searchsorted(self.mid[j], Z[:, j])] for j in self.cat])


class _Inputs:
    """What train_mlp reads of a split, with other inputs."""

    def __init__(self, Ztr, ytr, task):
        self.Ztr, self.ytr, self.task, self.d = Ztr, ytr, task, Ztr.shape[1]


def xgb_model(sp, seed):
    """The XGBoost base model of a split, fitted (settings of California)."""
    import xgboost as xgb
    if sp.task == "regression":
        return xgb.XGBRegressor(random_state=seed, n_jobs=1, **XGB_CALIFORNIA).fit(sp.Ztr, sp.ytr)
    return xgb.XGBClassifier(random_state=seed, n_jobs=1, eval_metric="logloss", **XGB_CALIFORNIA).fit(sp.Ztr, sp.ytr)


def base_model(sp, cat_idx, which, seed):
    """The explained output of the base model as a function of the standardised inputs."""
    if which == "xgb":
        m = xgb_model(sp, seed)
        if sp.task == "regression":
            return lambda A, m=m: m.predict(np.asarray(A, np.float32)).astype(float)
        return lambda A, m=m: m.predict(np.asarray(A, np.float32), output_margin=True).astype(float)
    if not cat_idx:
        return TorchModel(train_mlp(sp, "california", "softplus", seed), sp.d).predict
    design = _Design(sp, cat_idx)
    D = design(sp.Ztr)
    net = TorchModel(train_mlp(_Inputs(D, sp.ytr, sp.task), "california", "softplus", seed), D.shape[1])
    return lambda A: net.predict(design(A))


def performance(sp, f):
    """Test R^2 in regression; accuracy and AUC in classification (f is the logit)."""
    p = f(sp.Zte)
    if sp.task == "regression":
        return {"test_r2": float(1 - np.mean((sp.yte - p) ** 2) / np.var(sp.yte))}
    from sklearn.metrics import roc_auc_score
    return {"test_accuracy": float(np.mean((p > 0) == (sp.yte == 1))), "test_auc": float(roc_auc_score(sp.yte, p))}


class Counted:
    """The model, counting the rows it is asked for."""

    def __init__(self, f):
        self.f, self.rows = f, 0

    def __call__(self, A):
        self.rows += len(A)
        return self.f(A)


def n_shapley(d):
    """Test points at which the exact Shapley values are computed (2^d evaluations each); 0: out of reach."""
    return 200 if d <= 16 else 20 if d <= 21 else 12 if d <= 23 else 4 if d <= 26 else 0


def exact_shapley(f, X, b, chunk_rows=400_000):
    """Exact Shapley values of the game (vS) of f at the rows of X, absent variables at b: all 2^d
    coalitions, accumulated without storing them. phi_j = sum_S c(S, j) v(S), with c = w(|S| - 1) if j is
    in S and -w(|S|) otherwise, w(s) = s! (d - s - 1)! / d!. Also returns the largest efficiency error."""
    from math import factorial
    n, d = X.shape
    m = 1 << d
    w = np.array([factorial(k) * factorial(d - k - 1) / factorial(d) for k in range(d)])
    phi, bits = np.zeros((n, d)), np.arange(d)
    step = max(1, chunk_rows // n)
    v_empty = v_full = None
    for s0 in range(0, m, step):
        ids = np.arange(s0, min(m, s0 + step))
        M = ((ids[:, None] >> bits) & 1).astype(bool)
        A = np.where(M[:, None, :], X[None, :, :], b[None, None, :]).reshape(-1, d)
        V = np.asarray(f(A), float).reshape(len(ids), n)
        size = M.sum(axis=1)
        w_in = np.where(size > 0, w[np.maximum(size - 1, 0)], 0.0)
        w_out = np.where(size < d, w[np.minimum(size, d - 1)], 0.0)
        phi += V.T @ np.where(M, w_in[:, None], -w_out[:, None])
        if s0 == 0:
            v_empty = V[0].copy()
        if ids[-1] == m - 1:
            v_full = V[-1].copy()
    return phi, float(np.abs(phi.sum(axis=1) - (v_full - v_empty)).max())


def order_two_shapley(c1, c2, pairs):
    """Shapley values of an order-two model from its components at the baseline, eq. (shapley)."""
    phi = c1.copy()
    for p, (i, j) in enumerate(pairs):
        phi[:, i] += 0.5 * c2[:, p]
        phi[:, j] += 0.5 * c2[:, p]
    return phi


# ------------------------------------------------------------------ one case
def name_of(job):
    return f"{job[0]}_{job[1]}_seed{job[2]}"


def run(job, stage):
    path = os.path.join(OUT, f"{stage}_{name_of(job)}.npz")
    if os.path.exists(path):
        return
    t00 = time.time()
    dataset, which, seed = job
    sp, cat_idx, b = load_more(dataset, "quantile" if stage == "qt" else None)
    f0 = base_model(sp, cat_idx, which, seed)
    Xfit = sp.Ztr[fit_subsample(len(sp.Ztr), NFIT, seed)]
    if stage == "allrows":                                  # diagnostic: every training row as fitting sample
        Xfit = sp.Ztr
    Zt = sp.Zte[:N_TEST]
    fz = f0(Zt)
    fid = lambda p: float(1 - np.mean((p - fz) ** 2) / np.var(fz))
    rec = {"d": sp.d, "n": len(sp.X), "n_categorical": len(cat_idx), "n_test": len(Zt)}
    if stage in ("core", "levels", "median", "qt", "time", "allrows"):
        rec.update(performance(sp, f0))
        rec["n_fit"] = len(Xfit)
        cat = cat_idx if stage == "levels" else None        # levels: one node per level; the baseline is the mode in both
        if stage == "median":                               # sensitivity to the baseline: median instead of mean
            num = [j for j in range(sp.d) if j not in cat_idx]
            b = b.copy()
            b[num] = np.median(sp.Ztr[:, num], axis=0)
        f = Counted(f0)
        t = time.time()
        sur = HarsanyiARSurrogate(f, b, None, TAU2, categorical=cat).fit(Xfit)
        rec["surrogate:fit_s"], rec["surrogate:fit_rows"] = time.time() - t, f.rows
        f.rows, t = 0, time.time()
        ps = sur.predict(Zt)
        rec["surrogate:predict_s"], rec["surrogate:predict_rows"] = time.time() - t, f.rows
        rec["surrogate:fid"] = fid(ps)
        rec["dividends:fid"] = fid(sur.predict_dividends_only(Zt))
        f.rows, t = 0, time.time()
        ale = ALE2(f, categorical=cat).fit(Xfit)
        rec["ALE:fit_s"], rec["ALE:fit_rows"] = time.time() - t, f.rows
        rec["ALE:fid"] = fid(ale.predict_surrogate(Zt))
    elif stage == "shapley":
        # local attributions of the four explanations against the exact Shapley values of the model, as in
        # shapley_agreement.py; the EBM is the one fitted by --stage ebm (read from the cache)
        ns = n_shapley(sp.d)
        ebm_path = os.path.join(CACHE, f"ebm_{name_of(job)}.pkl")
        if ns == 0 or not os.path.exists(ebm_path):
            print(f"shapley {name_of(job)}: skipped ({'2^d out of reach' if ns == 0 else 'no fitted EBM'})", flush=True)
            return
        Zs = Zt[:ns]
        t = time.time()
        phi, eff = exact_shapley(f0, Zs, b)
        rec["n_shapley"], rec["efficiency"], rec["exact_s"] = len(Zs), eff, time.time() - t
        rec["var_phi"] = float(np.var(phi, axis=0).sum())
        sur = HarsanyiARSurrogate(f0, b, None, TAU2).fit(Xfit)
        ale = ALE2(f0).fit(Xfit)
        with open(ebm_path, "rb") as fh:
            ebm = pickle.load(fh)
        parts = {"dividends": compute_dividends(f0, Zs, b), "ALE": compute_dividends(ale.predict_surrogate, Zs, b),
                 "EBM": compute_dividends(lambda A: ebm.predict(np.asarray(A, float)), Zs, b),
                 "surrogate": sur.components(Zs)}
        for m_, (_, c1, c2, pairs) in parts.items():
            rec[f"{m_}:sse"] = float(np.mean((order_two_shapley(c1, c2, pairs) - phi) ** 2, axis=0).sum())
            rec[f"{m_}:dist"] = float(np.sqrt(rec[f"{m_}:sse"] / rec["var_phi"]))
    else:
        from interpret.glassbox import ExplainableBoostingRegressor
        t = time.time()
        ebm = ExplainableBoostingRegressor(random_state=seed, n_jobs=1).fit(Xfit, f0(Xfit))
        rec["EBM:fit_s"], rec["EBM:fit_rows"] = time.time() - t, len(Xfit)
        rec["EBM:fid"] = fid(ebm.predict(Zt))
        rec["EBM:terms"] = len(ebm.term_features_)
        os.makedirs(CACHE, exist_ok=True)
        with open(os.path.join(CACHE, f"ebm_{name_of(job)}.pkl"), "wb") as fh:
            pickle.dump(ebm, fh)
    os.makedirs(OUT, exist_ok=True)
    np.savez(path, **{k: np.asarray(v) for k, v in rec.items()})
    print(f"{stage} {name_of(job)}: {time.time() - t00:.0f} s  " +
          "  ".join(f"{k.split(':')[0]} {float(v):.3f}" for k, v in rec.items() if k.endswith((":fid", ":dist"))), flush=True)


# ------------------------------------------------------------------ summary
def _word(a, b, tol=0.001):
    """The surrogate (a) against another explanation (b), fidelities paired by seed: the rule of
    projected_indices.paired (tie: the 95% t interval of the difference contains zero, or |mean| < tol)."""
    from scipy.stats import t as student_t
    diff = np.asarray(a) - np.asarray(b)
    if len(diff) < 2:
        return "-"
    m = diff.mean()
    half = student_t.ppf(0.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff))
    return "tie" if (m - half <= 0 <= m + half or abs(m) < tol) else ("better" if m > 0 else "worse")


def summary():
    out = Tee("more_datasets.txt")
    out("fidelity to the base model (R^2 on up to 2000 test rows): mean +- sd over the seeds available; EBM on its own seeds")
    out(f"{'data set':18s} {'d':>3s} {'cat':>3s} {'model':5s} {'test':>6s} {'seeds':>5s} {'dividends':>15s} {'ALE':>15s} "
        f"{'surrogate':>15s} {'vs best':>7s} {'EBM':>15s} {'vs EBM':>7s} | fit s: {'surr.':>6s} {'ALE':>6s} {'EBM':>6s} | "
        f"{'rows, fit':>10s} {'rows/test pt':>12s}")
    ms = lambda v: f"{np.mean(v):.3f} +- {np.std(v):.3f}" if len(v) else f"{'--':>15s}"
    for ds in DATASETS:
        for w in MODELS:
            R = {s: dict(np.load(os.path.join(OUT, f"core_{ds}_{w}_seed{s}.npz"))) for s in SEEDS
                 if os.path.exists(os.path.join(OUT, f"core_{ds}_{w}_seed{s}.npz"))}
            if not R:
                continue
            E = {s: dict(np.load(os.path.join(OUT, f"ebm_{ds}_{w}_seed{s}.npz"))) for s in SEEDS
                 if os.path.exists(os.path.join(OUT, f"ebm_{ds}_{w}_seed{s}.npz"))}
            r0 = next(iter(R.values()))
            perf = np.mean([float(r.get("test_r2", r.get("test_auc"))) for r in R.values()])
            fidv = {m: [float(R[s][f"{m}:fid"]) for s in R] for m in CHEAP}
            best = max(("dividends", "ALE"), key=lambda m: np.mean(fidv[m]))
            both = [s for s in R if s in E]
            vs_ebm = _word([float(R[s]["surrogate:fid"]) for s in both], [float(E[s]["EBM:fid"]) for s in both]) \
                if len(both) >= 2 else ("-" if not both else
                                        f"{float(R[both[0]]['surrogate:fid']) - float(E[both[0]]['EBM:fid']):+.3f}")
            out(f"{ds:18s} {int(r0['d']):3d} {int(r0['n_categorical']):3d} {w:5s} {perf:6.3f} {len(R):5d} "
                f"{ms(fidv['dividends']):>15s} {ms(fidv['ALE']):>15s} {ms(fidv['surrogate']):>15s} "
                f"{_word(fidv['surrogate'], fidv[best]):>7s} {ms([float(e['EBM:fid']) for e in E.values()]):>15s} {vs_ebm:>7s} | "
                f"        {np.mean([float(r['surrogate:fit_s']) for r in R.values()]):6.0f} "
                f"{np.mean([float(r['ALE:fit_s']) for r in R.values()]):6.0f} "
                + (f"{np.mean([float(e['EBM:fit_s']) for e in E.values()]):6.0f}" if E else f"{'--':>6s}")
                + f" | {np.mean([float(r['surrogate:fit_rows']) for r in R.values()]):10.3g} "
                  f"{np.mean([float(r['surrogate:predict_rows']) / float(r['n_test']) for r in R.values()]):12.0f}")
    mfiles = [f for f in sorted(os.listdir(OUT)) if f.startswith("median_")] if os.path.isdir(OUT) else []
    if mfiles:
        out("\nbaseline of the numeric variables, mean against median (dividends / surrogate, same seed):")
        for f in mfiles:
            a = dict(np.load(os.path.join(OUT, f)))
            c = os.path.join(OUT, f.replace("median_", "core_"))
            if os.path.exists(c):
                cdict = dict(np.load(c))
                out(f"  {f[7:-4]:32s} mean {float(cdict['dividends:fid']):7.3f} / {float(cdict['surrogate:fid']):.3f}   "
                    f"median {float(a['dividends:fid']):7.3f} / {float(a['surrogate:fid']):.3f}   "
                    f"(ALE {float(cdict['ALE:fid']):.3f})")
    qfiles = [f for f in sorted(os.listdir(OUT)) if f.startswith("qt_")] if os.path.isdir(OUT) else []
    if qfiles:
        out("\nnumeric inputs standardised (the protocol) against mapped to normal quantiles first "
            "(test performance; dividends / ALE / surrogate; same seed):")
        for f in qfiles:
            a = dict(np.load(os.path.join(OUT, f)))
            c = os.path.join(OUT, f.replace("qt_", "core_"))
            if os.path.exists(c):
                cd = dict(np.load(c))
                pf = lambda r: float(r.get("test_r2", r.get("test_auc")))
                out(f"  {f[3:-4]:32s} standardised {pf(cd):.3f}; {float(cd['dividends:fid']):7.3f} / {float(cd['ALE:fid']):.3f} / "
                    f"{float(cd['surrogate:fid']):.3f}   quantiles {pf(a):.3f}; {float(a['dividends:fid']):7.3f} / "
                    f"{float(a['ALE:fid']):.3f} / {float(a['surrogate:fid']):.3f}")
    def cases(prefix):
        """{(data set, model): {seed: record}} of a stage, with the core record of the same case."""
        got = {}
        for f in sorted(os.listdir(OUT)) if os.path.isdir(OUT) else []:
            if f.startswith(prefix + "_"):
                ds, w, sd = f[len(prefix) + 1:-4].rsplit("_", 2)
                c = os.path.join(OUT, f"core_{ds}_{w}_{sd}.npz")
                if os.path.exists(c):
                    got.setdefault((ds, w), {})[int(sd[4:])] = (dict(np.load(os.path.join(OUT, f))), dict(np.load(c)))
        return got

    lev = cases("levels")
    if lev:
        out("\ncategorical variables: quantile grid of the ordered levels (the protocol) against one node per level "
            "(mean +- sd over the seeds; last word, levels against quantiles, paired by seed):")
        out(f"  {'case':14s} {'seeds':>5s} {'surrogate: quantiles':>22s} {'levels':>15s} {'':>6s}   {'ALE: quantiles':>16s} {'levels':>15s}")
        for (ds, w), R in lev.items():
            g = lambda i, k: [float(R[sd][i][k]) for sd in sorted(R)]
            out(f"  {ds + ' ' + w:14s} {len(R):5d} {ms(g(1, 'surrogate:fid')):>22s} {ms(g(0, 'surrogate:fid')):>15s} "
                f"{_word(g(0, 'surrogate:fid'), g(1, 'surrogate:fid')):>6s}   {ms(g(1, 'ALE:fid')):>16s} {ms(g(0, 'ALE:fid')):>15s} "
                f"{_word(g(0, 'ALE:fid'), g(1, 'ALE:fid')):>6s}")
    al = cases("allrows")
    if al:
        out("\nfitting sample: 4000 training rows (the protocol) against every training row, seed 0 "
            "(dividends / ALE / surrogate; the dividends do not depend on it):")
        for (ds, w), R in al.items():
            a, c = R[min(R)]
            out(f"  {ds + ' ' + w:22s} n = 4000, K = 20: {float(c['dividends:fid']):7.3f} / {float(c['ALE:fid']):.3f} / "
                f"{float(c['surrogate:fid']):.3f}    n = {int(a['n_fit']):5d}: {float(a['dividends:fid']):7.3f} / "
                f"{float(a['ALE:fid']):.3f} / {float(a['surrogate:fid']):.3f}   fit {float(a['surrogate:fit_s']):.0f} s")


TITLES = {"bike": "Bike Sharing", "adult": "Adult", "bank": "Bank Marketing", "house_16H": r"house\_16H",
          "cpu_act": r"cpu\_act", "credit": "Credit Default", "pol": "pol", "superconductivity": "Superconductivity"}
CITES = {"bike": "fanaee2014event", "adult": "kohavi1996scaling", "bank": "moro2014data", "house_16H": "olson2017pmlb",
         "cpu_act": "olson2017pmlb", "credit": "yeh2009comparisons", "pol": "olson2017pmlb",
         "superconductivity": "hamidieh2018data"}
ORDER4 = ("dividends", "ALE", "EBM", "surrogate")


def table_values():
    """Per case, the fidelities of the four explanations by seed: {method: {seed: value}} and the shape of
    the data. The EBM may have fewer seeds than the other three (its fit takes about an hour at d = 81)."""
    T = {}
    for ds in DATASETS:
        for w in MODELS:
            V, info = {m: {} for m in ORDER4}, None
            for sd in SEEDS:
                c, e = (os.path.join(OUT, f"{st}_{ds}_{w}_seed{sd}.npz") for st in ("core", "ebm"))
                if os.path.exists(c):
                    rc = dict(np.load(c))
                    for m in CHEAP:
                        V[m][sd] = float(rc[f"{m}:fid"])
                    info = {"d": int(rc["d"]), "n": int(rc["n"]), "cat": int(rc["n_categorical"])}
                if os.path.exists(e):
                    V["EBM"][sd] = float(dict(np.load(e))["EBM:fid"])
            if info and V["EBM"]:
                T[(ds, w)] = (V, info)
    return T


def _verdict(V):
    """The surrogate against the most faithful of the other three (by mean): paired by seed when the EBM
    has every seed; otherwise by the means, flagged."""
    mean = {m: float(np.mean(list(V[m].values()))) for m in ORDER4}
    best = max((m for m in ORDER4 if m != "surrogate"), key=lambda m: mean[m])
    common = sorted(set(V["surrogate"]) & set(V[best]))
    if len(common) == len(SEEDS):
        return _word([V["surrogate"][sd] for sd in common], [V[best][sd] for sd in common]), False
    diff = mean["surrogate"] - mean[best]
    return ("tie" if abs(diff) < 0.001 else "better" if diff > 0 else "worse"), True


def who_wins(tie=0.001):
    """The count of the table 'which explanation is the closest to the model': per case, the explanations
    whose mean fidelity over the seeds is within `tie` of the highest; a tie counts for each."""
    T = table_values()
    out = Tee("more_datasets_who.txt")
    out("most faithful explanation per case (mean fidelity over the seeds within 0.001 of the highest):")
    for w in MODELS:
        wins = {m: [] for m in ORDER4}
        for (ds, ww), (V, info) in T.items():
            if ww != w:
                continue
            mean = {m: float(np.mean(list(V[m].values()))) for m in ORDER4}
            for m in ORDER4:
                if mean[m] >= max(mean.values()) - tie:
                    wins[m].append(ds)
            word, flag = _verdict(V)
            out(f"  {ds + ' ' + w:22s} " + "  ".join(f"{m} {mean[m]:7.3f}" for m in ORDER4)
                + f"   EBM seeds {len(V['EBM'])}   surrogate - EBM {mean['surrogate'] - mean['EBM']:+.3f}   {word}{' (means)' if flag else ''}")
        n = sum(1 for k in T if k[1] == w)
        out(f"{w}: {n} cases")
        for m in sorted(ORDER4, key=lambda m: -len(wins[m])):
            if wins[m]:
                out(f"   {m:10s} {len(wins[m])}: {', '.join(wins[m])}")


def attribution_values():
    """Per case, the distance of the attributions of each explanation to the exact Shapley values, by seed."""
    T = {}
    for ds in DATASETS:
        for w in MODELS:
            R = {}
            for sd in SEEDS:
                f = os.path.join(OUT, f"shapley_{ds}_{w}_seed{sd}.npz")
                if os.path.exists(f):
                    r = dict(np.load(f))
                    R[sd] = {m: float(r[f"{m}:dist"]) for m in ORDER4} | {"n": int(r["n_shapley"]), "eff": float(r["efficiency"])}
            if R:
                T[(ds, w)] = R
    return T


def who_is_closest(tie=0.005):
    """Local attributions against the exact Shapley values of the model (stage shapley): per case, mean over
    the seeds of the distance (root mean square difference over the standard deviation of the exact values),
    and the explanations within `tie` of the closest; a tie counts for each."""
    T = attribution_values()
    if not T:
        return
    out = Tee("more_datasets_attributions.txt")
    out("distance of the local attributions to the exact Shapley values of the model, mean over the seeds "
        "(points per seed: 200 up to d = 16, 20 at d = 21, 12 at d = 23, 4 at d = 26; d = 81 is out of reach)")
    out(f"  {'case':22s} {'seeds':>5s} {'points':>6s} " + " ".join(f"{m:>10s}" for m in ORDER4) + "   closest")
    wins = {w: {m: [] for m in ORDER4} for w in MODELS}
    for (ds, w), R in T.items():
        mean = {m: float(np.mean([r[m] for r in R.values()])) for m in ORDER4}
        best = [m for m in ORDER4 if mean[m] <= min(mean.values()) + tie]
        for m in best:
            wins[w][m].append(ds)
        out(f"  {ds + ' ' + w:22s} {len(R):5d} {next(iter(R.values()))['n']:6d} " + " ".join(f"{mean[m]:10.3f}" for m in ORDER4)
            + "   " + ", ".join(best) + f"   (efficiency error {max(r['eff'] for r in R.values()):.1e})")
    for w in MODELS:
        n = sum(1 for k in T if k[1] == w)
        out(f"{w}: {n} cases")
        for m in sorted(ORDER4, key=lambda m: -len(wins[w][m])):
            if wins[w][m]:
                out(f"   {m:10s} {len(wins[w][m])}: {', '.join(wins[w][m])}")


def latex():
    """Rows of the table of the appendix (tab:datos). A dagger marks an EBM with fewer than five seeds."""
    T = table_values()
    num = lambda v: f"${v:.3f}$" if v >= 0 else f"$-{abs(v):.3f}$"
    for ds in DATASETS:
        got = [T[(ds, w)] for w in MODELS if (ds, w) in T]
        if not got:
            continue
        r = got[0][1]
        n = f"{r['n']:,}".replace(",", r"\,")
        cat = f", ${r['cat']}$ categorical" if r["cat"] else ""
        print(rf"\multicolumn{{6}}{{@{{}}l}}{{\emph{{{TITLES[ds]}}}: ${n}$ rows, ${r['d']}$ variables{cat} \citep{{{CITES[ds]}}}}}\\")
        for w, label in (("xgb", "XGBoost"), ("net", "network")):
            if (ds, w) not in T:
                continue
            V = T[(ds, w)][0]
            mean = {m: float(np.mean(list(V[m].values()))) for m in ORDER4}
            top = max(mean.values())
            word, flag = _verdict(V)
            cells = []
            for m in ORDER4:
                c = rf"$\mathbf{{{mean[m]:.3f}}}$" if mean[m] >= top - 0.001 else num(mean[m])
                if m == "EBM" and len(V["EBM"]) < len(SEEDS):
                    c = c[:-1] + r"^{\dagger}$"
                cells.append(c)
            print(f"{label} & " + " & ".join(cells) + f" & {word}" + (r"$^{\dagger}$" if flag else "") + " \\\\")
        if ds != DATASETS[-1]:
            print(r"\addlinespace[2pt]")


def jobs(datasets, seeds):
    return [(ds, w, s) for ds in datasets for s in seeds for w in MODELS]


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("core", "ebm", "levels", "median", "qt", "time", "shapley", "allrows"), default="core")
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--seeds", default="")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--latex", action="store_true", help="rows of the table of the appendix, from the results")
    ap.add_argument("--budget", type=float, default=0.0, help="minutes after which no new case is started (0: no limit)")
    a = ap.parse_args()
    if a.summary:
        summary()
        who_wins()
        who_is_closest()
    elif a.latex:
        latex()
    else:
        default_seeds = SEEDS if a.stage == "core" else (0,)
        seeds = tuple(int(s) for s in a.seeds.split(",")) if a.seeds else default_seeds
        J = [jb for jb in jobs(a.datasets.split(","), seeds) if jb[1] in a.models.split(",")]
        t_start = time.time()
        for i, jb in enumerate(J):
            if a.budget and time.time() - t_start > 60 * a.budget:
                break
            if i % a.workers == a.worker:
                run(jb, a.stage)
