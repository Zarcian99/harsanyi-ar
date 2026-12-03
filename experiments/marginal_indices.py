"""
Table "tab:ale2" with the marginal game: the dividends and the interaction indices of the
game in which an absent variable takes the values of a background sample, instead of the baseline.

On California and cancer, with XGBoost and the softplus network of the paper (five seeds; the fitting rows of the
paper: 4000 on California, the whole training set on cancer). Wine is left out: the projected indices and the
surrogate model are already at 0.999 or 1.000 there, and its three logits at 2^13 coalitions would cost several
times the rest.
  game          v_x(S) = mean over the background rows z of f(x_S, z_-S), with B = 100 background rows drawn from the
                fitting rows (RandomState(seed)); the baseline game of the paper is the case B = 1, z = b;
  dividends     the Moebius transform of v_x: m_S(x_S) = sum over V in S of (-1)^(|S|-|V|) v_x(V), the components
                that glex computes for trees (glex_compare.py); "dividends alone" is their truncation at order two;
  indices       Shapley-Taylor and Faith-Shap of order two of v_x, from all 2^d coalitions (the matrices of
                projected_indices.py), projected onto their own variables as in Appendix "proyeccion" (the same
                Projection class, grids and intercept);
  fidelity      R^2 to the model on the test set.
The baseline-game models of tab:ale2 are recomputed on the same models, so that the two games are compared seed by
seed.

One file per data set, model and seed in results/marginal_indices/ (resumable):
    python experiments/marginal_indices.py [--datasets california,cancer] [--worker 0 --workers 2]
    python experiments/marginal_indices.py --summary          # results/marginal_indices.txt
"""
from __future__ import annotations
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import argparse
import time
import warnings
import numpy as np

warnings.simplefilter("ignore")
from common import load, fit_subsample, mean_std, Tee, N_BINS, TAU2, NFIT, SEEDS, RESULTS
from harsanyi_ar.ale import terrell_scott_bins
from harsanyi_ar.numerics import r2_score
from projected_indices import (index_matrices, moebius, Projection, outputs, fidelities, paired)

OUT = os.path.join(RESULTS, "marginal_indices")
B = 100
MAX_ROWS = 1_000_000


def marginal_values(predict, X, Z, d, sets=None):
    """v_x(S) for every row x of X: the mean over the rows z of Z of f(x_S, z_-S); all 2^d coalitions, or the
    coalitions in `sets` (as bit masks)."""
    masks = np.array([[(m >> j) & 1 for j in range(d)] for m in (range(2 ** d) if sets is None else sets)], dtype=bool)
    V = np.zeros((len(X), len(masks)))
    step = max(1, MAX_ROWS // (len(X) * len(masks)))
    for a in range(0, len(Z), step):
        zz = Z[a:a + step]
        P = np.where(masks[None, None, :, :], X[None, :, None, :], zz[:, None, None, :])      # (z, x, mask, d)
        V += predict(P.reshape(-1, d)).reshape(len(zz), len(X), len(masks)).sum(axis=0)
    return V / len(Z)


def run(dataset, which, seed):
    path = os.path.join(OUT, f"{dataset}_{which}_seed{seed}.npz")
    if os.path.exists(path):
        return
    import torch
    torch.set_num_threads(1)
    t0 = time.time()
    sp = load(dataset)
    d = sp.d
    predict = outputs(sp, dataset, which, seed)[0]
    Xfit = sp.Ztr[fit_subsample(len(sp.Ztr), NFIT, seed)] if dataset == "california" else sp.Ztr
    Z = Xfit[np.random.RandomState(seed).choice(len(Xfit), B, replace=False)]
    sets, ST, FS = index_matrices(d)
    rec = {f"baseline:{k}": v for k, v in fidelities(sp, predict, Xfit, True, sets, ST, FS).items()}
    fte = predict(sp.Zte)
    # the marginal game at the fitting rows (all coalitions) and at the test rows (coalitions of at most two)
    V = marginal_values(predict, Xfit, Z, d)
    D = moebius(V, d)
    low = [0] + [sum(1 << j for j in S) for S in sets]
    Vte = marginal_values(predict, sp.Zte, Z, d, low)
    Dte = moebius_low(Vte, sets, d)
    f0 = float(np.mean(predict(Z)))
    rec["marginal:div"] = r2_score(fte, f0 + Dte.sum(axis=1))
    K = terrell_scott_bins(len(Xfit)) if N_BINS is None else N_BINS
    for key, M in (("st", ST), ("fs", FS)):
        pr = Projection(sets, M, K).fit(Xfit, D, f0, predict(Xfit))
        rec[f"marginal:{key}"] = r2_score(fte, pr.predict(sp.Zte, Dte))
    rec["seconds"] = time.time() - t0
    os.makedirs(OUT, exist_ok=True)
    np.savez(path, **rec)
    print(f"{dataset} {which} seed {seed}: " + "  ".join(f"{k} {v:.4f}" for k, v in rec.items() if k != "seconds")
          + f"  ({rec['seconds']:.0f} s)", flush=True)


def moebius_low(V, sets, d):
    """Dividends of the sets of size one and two from v at the empty set (column 0) and at those sets."""
    col = {(): 0}
    for r, S in enumerate(sets, start=1):
        col[S] = r
    out = np.zeros((len(V), len(sets)))
    for r, S in enumerate(sets):
        if len(S) == 1:
            out[:, r] = V[:, col[S]] - V[:, 0]
        else:
            i, j = S
            out[:, r] = V[:, col[S]] - V[:, col[(i,)]] - V[:, col[(j,)]] + V[:, 0]
    return out


def summary():
    out = Tee("marginal_indices.txt")
    out(f"Fidelity on the test set, mean +- sd over the seeds; marginal game with B = {B} background rows drawn from the")
    out("fitting rows. Paired by seed (95% t interval, seeds where the first is higher, the word of tab:ale2).")
    out("mean of 20 baselines: the surrogate models built at 20 rows of the fitting sample, averaged (baseline_rule.py).")
    keys = [("div", "dividends alone"), ("st", "Shapley-Taylor projected"), ("fs", "Faith-Shap projected")]
    BR = {("california", "xgb"): "california_xgb", ("california", "net"): "california_softplus",
          ("cancer", "xgb"): "cancer_xgb", ("cancer", "net"): "cancer_net"}
    for dataset in ("california", "cancer"):
        sp = load(dataset)
        d = sp.d
        per_row, per_point = 2 ** d * B, (1 + d + d * (d - 1) // 2) * B
        out(f"\n#### {dataset}: d = {d}; the marginal models evaluate the model {per_row} times per fitting row and "
            f"{per_point} per instance explained ({B} times the {per_point // B} of the surrogate model)")
        for which, label in (("xgb", "XGBoost"), ("net", "network")):
            files = [os.path.join(OUT, f"{dataset}_{which}_seed{s}.npz") for s in SEEDS]
            R = [dict(np.load(f)) for f in files if os.path.exists(f)]
            if not R:
                continue
            g = lambda k: np.array([float(r[k]) for r in R])
            pair = lambda a, b: paired(a, b, True) if len(R) > 1 else ""
            out(f"\n== {dataset}, {label} ({len(R)} seeds) ==")
            out(f"{'model':32s} {'baseline game':>16s} {'marginal game':>16s}   marginal - baseline")
            for k, name in keys:
                a, b = g(f"marginal:{k}"), g(f"baseline:{k}")
                out(f"{name:32s} {mean_std(b):>16s} {mean_std(a):>16s}   {pair(a, b)}")
            sur = g("baseline:sur")
            out(f"{'surrogate model':32s} {mean_std(sur):>16s}")
            br = [os.path.join(RESULTS, "baseline_rule", f"{BR[dataset, which]}_seed{s}.npz") for s in SEEDS[:len(R)]]
            avg = np.array([float(np.load(f)["avg20:fid"]) for f in br]) if all(os.path.exists(f) for f in br) else None
            if avg is not None:
                out(f"{'surrogate, mean of 20 baselines':32s} {mean_std(avg):>16s}")
            best = max((k for k, _ in keys), key=lambda k: g(f"marginal:{k}").mean())
            out(f"surrogate model - most faithful marginal model ({best}): {pair(sur, g('marginal:' + best))}")
            if avg is not None:
                out(f"mean of 20 baselines - most faithful marginal model ({best}): {pair(avg, g('marginal:' + best))}")
            out(f"seconds per seed: {np.mean(g('seconds')):.0f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--datasets", default="california,cancer")
    a = ap.parse_args()
    if a.summary:
        summary()
    else:
        J = [(ds, w, s) for ds in a.datasets.split(",") for s in SEEDS for w in ("xgb", "net")]
        for i, (ds, w, s) in enumerate(J):
            if i % a.workers == a.worker:
                run(ds, w, s)
