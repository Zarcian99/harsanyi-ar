"""
Stability of the order-one components across the five seeds (California, k = 2), for the surrogate
model and for an order-2 EBM fitted to the same predictions on the same fitting rows (as in
ebm_distilled.py: interpret, default hyperparameters, random_state = seed, one thread).

The seeds retrain the base model on the same training data (network: initialization and batch order;
XGBoost: rows and columns sampled per tree) and draw the fitting subsample, the inputs at which the base
model is evaluated (no labels), as everywhere in the paper. For each variable j and each pair of seeds (s, s'), the distance between the two
components on the test set, each one minus its mean there (the constant is a convention: the surrogate
model anchors its components at the baseline, the EBM centres them):

    dist_j(s, s') = sqrt(mean_test[(c_s - mean c_s) - (c_s' - mean c_s')]^2) / sd(f),

with sd(f) the standard deviation of the base model's predictions on the test set, averaged over the
seeds. Reported: the mean over the ten pairs, per variable and over the variables. Surrogate component
of order one: d_j + AR_[j] (eq. componente); EBM: its main-effect term of x_j.

    python experiments/stability_components.py
    python experiments/stability_components.py --models xgb --tag xgb    # one base model (~25 min each)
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
from common import load, fit_subsample, train_mlp, Tee, N_BINS, TAU2, NFIT, SEEDS, XGB_CALIFORNIA
from harsanyi_ar import HarsanyiARSurrogate, TorchModel


def base_model(sp, which, seed):
    if which == "net":
        return TorchModel(train_mlp(sp, "california", "softplus", seed), sp.d).predict
    import xgboost as xgb
    m = xgb.XGBRegressor(random_state=seed, **XGB_CALIFORNIA).fit(sp.Ztr, sp.ytr)
    return lambda A, m=m: m.predict(np.asarray(A, np.float32)).astype(float)


def order_one(sp, predict, Xfit, seed):
    """Order-one components on the test set (N, d): surrogate model and distilled EBM."""
    from interpret.glassbox import ExplainableBoostingRegressor
    _, c1, _, _ = HarsanyiARSurrogate(predict, np.zeros(sp.d), N_BINS, TAU2).fit(Xfit).components(sp.Zte)
    ebm = ExplainableBoostingRegressor(random_state=seed, n_jobs=1).fit(Xfit, predict(Xfit))
    T = ebm.eval_terms(sp.Zte)
    main = {feats[0]: t for t, feats in enumerate(ebm.term_features_) if len(feats) == 1}
    e1 = np.column_stack([T[:, main[j]] if j in main else np.zeros(len(sp.Zte)) for j in range(sp.d)])
    return c1, e1


def distances(C, sd):
    """Mean over the pairs of seeds of the centred RMS distance, per variable, relative to sd."""
    Cc = [c - c.mean(axis=0) for c in C]
    D = [np.sqrt(np.mean((a - b) ** 2, axis=0)) / sd for a, b in itertools.combinations(Cc, 2)]
    return np.mean(D, axis=0)


def main(models=("net", "xgb"), tag=""):
    out = Tee(f"stability_components{('_' + tag) if tag else ''}.txt")
    sp = load("california")
    out(f"seeds = {list(SEEDS)}; California; order-one components on the test set; mean over the "
        f"{len(list(itertools.combinations(SEEDS, 2)))} pairs of seeds of the distance between two seeds "
        "(each component minus its mean), relative to sd of the base model's predictions")
    names = sp.names
    for which in models:
        S, E, sds = [], [], []
        for seed in SEEDS:
            t0 = time.time()
            predict = base_model(sp, which, seed)
            Xfit = sp.Ztr[fit_subsample(len(sp.Ztr), NFIT, seed)]
            c1, e1 = order_one(sp, predict, Xfit, seed)
            S.append(c1); E.append(e1); sds.append(np.std(predict(sp.Zte)))
            out(f"  {which} seed {seed}: {time.time() - t0:.0f} s")
        sd = float(np.mean(sds))
        ds, de = distances(S, sd), distances(E, sd)
        out(f"\n{'softplus network' if which == 'net' else 'XGBoost'} (sd of the predictions {sd:.3f})")
        out(f"  {'variable':12s} {'surrogate':>10s} {'EBM':>10s}")
        for j in range(sp.d):
            out(f"  {names[j]:12s} {ds[j]:10.3f} {de[j]:10.3f}")
        out(f"  {'mean':12s} {ds.mean():10.3f} {de.mean():10.3f}")
        out(f"  surrogate below the EBM in {int((ds < de).sum())} of {sp.d} variables\n")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="net,xgb")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    main(tuple(a.models.split(",")), a.tag)
