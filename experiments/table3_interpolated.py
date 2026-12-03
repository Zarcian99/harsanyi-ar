"""
Rows of the surrogate model in the table "Predictive performance against the data" (tab:predictores),
in the two ways of predicting at a new point (Section "Cost"):

  interpolated  the surrogate as a standalone predictor: its components at the fitting points,
                interpolated linearly to the new point (local_options.interpolate_from_fitting_points),
                with no evaluation of the base model at prediction time;
  recomputed    the dividends recomputed at the point, eq. (dividendo), as in the rest of the article
                (HarsanyiARSurrogate.predict), 1 + d + d(d-1)/2 evaluations of the base model per point.

Same base models, seeds, fitting samples and settings as table3_predictors.py. Classification: one
surrogate per logit (three on Wine); predicted class = argmax, probabilities = softmax.

    python experiments/table3_interpolated.py
    python experiments/table3_interpolated.py --datasets california --models xgb --seeds 0
"""
from __future__ import annotations
import argparse
import time
import warnings
import numpy as np

warnings.simplefilter("ignore")
from common import load, fit_subsample, train_mlp, mean_std, Tee, N_BINS, TAU2, NFIT, XGB
from harsanyi_ar import HarsanyiARSurrogate, TorchModel, r2_score
from sklearn.metrics import roc_auc_score, accuracy_score, log_loss
from local_options import interpolate_from_fitting_points
from table3_predictors import softmax


def base_logits(dataset, which, sp, seed):
    """Prediction functions of the base model, as in table3_predictors.py: one for California and
    cancer (the margin on cancer), one per class margin on Wine."""
    if which == "xgb":
        import xgboost as xgb
        if dataset == "california":
            m = xgb.XGBRegressor(random_state=seed, **XGB[dataset]).fit(sp.Ztr, sp.ytr)
            return [lambda A, m=m: m.predict(np.asarray(A, np.float32))]
        metric = "logloss" if dataset == "cancer" else "mlogloss"
        m = xgb.XGBClassifier(random_state=seed, eval_metric=metric, **XGB[dataset]).fit(sp.Ztr, sp.ytr)
        if dataset == "cancer":
            return [lambda A, m=m: m.predict(np.asarray(A, np.float32), output_margin=True)]
        return [lambda A, m=m, c=c: m.predict(np.asarray(A, np.float32), output_margin=True)[:, c]
                for c in range(3)]
    net = train_mlp(sp, dataset, "softplus", seed)
    if dataset == "wine":
        return [TorchModel(net, sp.d, output_index=c).predict for c in range(3)]
    return [TorchModel(net, sp.d).predict]


def score(dataset, y, S):
    """Metric of the table, and the log-loss on Wine."""
    if dataset == "california":
        return r2_score(y, S[:, 0]), None
    if dataset == "cancer":
        return roc_auc_score(y, S[:, 0]), None
    return accuracy_score(y, S.argmax(1)), log_loss(y, softmax(S), labels=[0, 1, 2])


def run(dataset, which, seeds, out):
    sp = load(dataset)
    R = {k: [] for k in ("interp", "recomp", "base", "ll_interp", "ll_recomp", "fid_interp", "fid_recomp")}
    for seed in seeds:
        t0 = time.time()
        Xfit = sp.Ztr[fit_subsample(len(sp.Ztr), NFIT, seed)] if dataset == "california" else sp.Ztr
        preds = base_logits(dataset, which, sp, seed)
        I = np.zeros((len(sp.Zte), len(preds))); C = np.zeros_like(I); F = np.zeros_like(I)
        for c, pred in enumerate(preds):
            sur = HarsanyiARSurrogate(pred, np.zeros(sp.d), N_BINS, TAU2).fit(Xfit)
            I[:, c] = interpolate_from_fitting_points(sur, Xfit, sp.Zte)
            C[:, c] = sur.predict(sp.Zte)
            F[:, c] = pred(sp.Zte)
        (mi, li), (mc, lc), (mb, _) = score(dataset, sp.yte, I), score(dataset, sp.yte, C), score(dataset, sp.yte, F)
        R["interp"].append(mi); R["recomp"].append(mc); R["base"].append(mb)
        if li is not None:
            R["ll_interp"].append(li); R["ll_recomp"].append(lc)
        R["fid_interp"].append(np.mean([r2_score(F[:, c], I[:, c]) for c in range(F.shape[1])]))
        R["fid_recomp"].append(np.mean([r2_score(F[:, c], C[:, c]) for c in range(F.shape[1])]))
        out(f"  {dataset:10s} {which:3s} seed {seed}: base {mb:.4f}  interpolated {mi:.4f}  recomputed {mc:.4f}  "
            f"fidelity {R['fid_interp'][-1]:.4f} / {R['fid_recomp'][-1]:.4f}  ({time.time() - t0:.0f} s)")
    metric = {"california": "R2", "cancer": "AUC", "wine": "accuracy"}[dataset]
    name = "XGBoost" if which == "xgb" else "network"
    out(f"{dataset:10s} {name:8s} {metric:8s}  base {mean_std(R['base'])}  interpolated {mean_std(R['interp'])}"
        f"  recomputed {mean_std(R['recomp'])}")
    if R["ll_interp"]:
        out(f"{'':10s} {'':8s} log-loss  interpolated {mean_std(R['ll_interp'])}  recomputed {mean_std(R['ll_recomp'])}")
    out(f"{'':10s} {'':8s} fidelity  interpolated {mean_std(R['fid_interp'])}  recomputed {mean_std(R['fid_recomp'])}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="california,cancer,wine")
    ap.add_argument("--models", default="xgb,net")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    out = Tee(f"table3_interpolated{('_' + a.tag) if a.tag else ''}.txt")
    out(f"seeds = {seeds}; metric against the data on the test set; fidelity = R2 to the base model "
        f"(mean over the logits on Wine)")
    for dataset in a.datasets.split(","):
        for which in a.models.split(","):
            run(dataset, which, seeds, out)
