"""
Where the variation of the order-one components between seeds comes from (California, k = 2): the
companion of stability_components.py, with the same distance (each curve minus its mean on the test
set, RMS of the difference between two seeds, relative to sd of the base model's predictions, mean over
the ten pairs of seeds).

  dividends        d_j of the base model of each seed: exact evaluations of the model, f(x_[j]) - f(b),
                   so their variation is that of the models themselves;
  model fixed      the components d_j + AR_[j] of the surrogate model of the seed-0 base model, fitted
                   on the five fitting subsamples: the variation of the estimate alone.

    python experiments/stability_sources.py
"""
from __future__ import annotations
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import warnings
import numpy as np

warnings.simplefilter("ignore")
from common import load, fit_subsample, Tee, N_BINS, TAU2, NFIT, SEEDS
from harsanyi_ar import HarsanyiARSurrogate
from stability_components import base_model, distances


def dividends_1(predict, X, d):
    """d_j(x_j) = f(x_[j]) - f(b) at the rows of X, with b = 0 (the mean of the standardized features)."""
    f0 = float(predict(np.zeros((1, d)))[0])
    D = np.zeros((len(X), d))
    for j in range(d):
        M = np.zeros_like(X); M[:, j] = X[:, j]
        D[:, j] = predict(M) - f0
    return D


def main():
    out = Tee("stability_sources.txt")
    sp = load("california")
    out(f"seeds = {list(SEEDS)}; California; same distance as stability_components.txt")
    for which in ("net", "xgb"):
        preds = [base_model(sp, which, s) for s in SEEDS]
        sd = float(np.mean([np.std(p(sp.Zte)) for p in preds]))
        div = distances([dividends_1(p, sp.Zte, sp.d) for p in preds], sd)
        fixed = []
        for s in SEEDS:
            Xfit = sp.Ztr[fit_subsample(len(sp.Ztr), NFIT, s)]
            _, c1, _, _ = HarsanyiARSurrogate(preds[0], np.zeros(sp.d), N_BINS, TAU2).fit(Xfit).components(sp.Zte)
            fixed.append(c1)
        fix = distances(fixed, sd)
        out(f"\n{'softplus network' if which == 'net' else 'XGBoost'} (sd of the predictions {sd:.3f})")
        out(f"  {'variable':12s} {'dividends':>10s} {'model fixed':>12s}")
        for j in range(sp.d):
            out(f"  {sp.names[j]:12s} {div[j]:10.3f} {fix[j]:12.3f}")
        out(f"  {'mean':12s} {div.mean():10.3f} {fix.mean():12.3f}")


if __name__ == "__main__":
    main()
