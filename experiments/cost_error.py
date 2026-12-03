"""
The error that goes with the cost of Figure "fig:coste": how far the local attributions of each
method of that figure are from one common reference, the exact Shapley values of the model in the game of the
paper (absent variables at the baseline 0), at the budget with which the figure times each method.

Same models, instances and calls as timing_total.py: California with its XGBoost (d = 8), and the synthetic
XGBoost models with d = 20 and 50; the first 200 instances of the test rows that timing_total.py cycles through.

  reference         d = 8 and 20: all 2^d coalitions (shapley_agreement.exact_shapley); d = 50: the Shapley values
                    by tree traversal, interventional, with the baseline as the only reference row (shapiq.TreeExplainer,
                    index "SV"), which is exact for a tree ensemble in this game; at d = 8 and 20 it is checked against
                    the 2^d coalitions. (shap.TreeExplainer refuses these models with xgboost 3.4.1.)
  attributions      KernelSHAP: its estimate of the Shapley values. The interaction indices of order two (exact,
                    estimated, TreeSHAP-IQ) and the models of order two (the surrogate model, ALE): the Shapley
                    values of the model of order two they define, phi_j = I_j + 1/2 sum_l I_jl (eq. shapley of the
                    paper; for Shapley-Taylor these are the Shapley values of the model itself).
  distance          sqrt( sum_j mean_i (phi^_ij - phi_ij)^2 / sum_j var_i phi_ij ), as in tab:parecido: the root
                    mean square difference in units of the standard deviation of the exact values.

One file per setting in results/cost_error/ (resumable):
    python experiments/cost_error.py --setting A        # California (a few minutes)
    python experiments/cost_error.py --setting 20       # ~10 min (the 2^20 coalitions)
    python experiments/cost_error.py --setting 50       # ~15 min
    python experiments/cost_error.py --summary          # results/cost_error.txt (--latex: the rows of the table)
"""
from __future__ import annotations
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import argparse
import time
import warnings
from math import comb
import numpy as np

warnings.simplefilter("ignore")
from common import load, fit_subsample, Tee, TAU2, NFIT, XGB, RESULTS
from harsanyi_ar import HarsanyiARSurrogate
from harsanyi_ar.dividends import compute_dividends
from ale2_fidelity import ALE2
from timing_total import masked_game
from shapley_agreement import exact_shapley, attributions

OUT = os.path.join(RESULTS, "cost_error")
N_LOCAL = 200
METHODS = ("surrogate", "ALE", "ST_exact", "FS_exact", "ST_perm", "FS_regression", "KernelSHAP", "TreeSHAP-IQ")


def setting(label):
    """Model, prediction function, fitting rows and the 200 instances, as in timing_total.py."""
    import xgboost as xgb
    if label == "A":
        ca = load("california")
        m = xgb.XGBRegressor(random_state=0, n_jobs=1, **XGB["california"]).fit(ca.Ztr, ca.ytr)
        return m, (lambda A: m.predict(np.asarray(A, np.float32))), ca.Ztr[fit_subsample(len(ca.Ztr), NFIT, 0)], ca.Zte[:N_LOCAL], ca.d
    d = int(label)
    rs = np.random.RandomState(d)
    X = rs.normal(size=(20_000, d))
    y = (X[:, 0] * X[:, 1] + np.sin(X[:, 2]) * X[:, 3] + 0.5 * X[:, :5].sum(1) ** 2 / 5
         + 0.3 * X[:, 1] * X[:, 2] * X[:, 3] + rs.normal(scale=0.5, size=len(X)))
    m = xgb.XGBRegressor(random_state=0, n_jobs=1, **XGB["california"]).fit(X[:16_000], y[:16_000])
    return m, (lambda A: m.predict(np.asarray(A, np.float32))), X[:NFIT], X[16_000:16_000 + N_LOCAL], d


def from_indices(iv, d):
    """Shapley values of the model of order two defined by interaction values of order <= 2."""
    v = iv.dict_values
    phi = np.array([v.get((j,), 0.0) for j in range(d)], float)
    for (key, val) in v.items():
        if len(key) == 2:
            phi[key[0]] += 0.5 * val
            phi[key[1]] += 0.5 * val
    return phi


def distance(phi_hat, phi):
    return float(np.sqrt(np.mean((phi_hat - phi) ** 2, axis=0).sum() / np.var(phi, axis=0).sum()))


def run(label):
    path = os.path.join(OUT, f"{label}.npz")
    if os.path.exists(path):
        return
    import shap, shapiq
    model, f, Xfit, X, d = setting(label)
    b = np.zeros(d)
    budget, budget_perm = 2 * d + 2048, 2 * (4 * comb(d, 2) + 2 * d)
    if d == 50:
        budget_perm = 10_000                                 # two complete rounds (text of the cost study)
    rec, t0 = {"d": d, "budget": budget, "budget_perm": budget_perm}, time.time()
    # reference
    tsv = shapiq.TreeExplainer(model=model, mode="interventional", reference_dataset=b[None, :], index="SV", max_order=1)
    tree_phi = np.array([from_indices(tsv.explain(x), d) for x in X])
    if d <= 20:
        phi, eff = exact_shapley(f, X, b)
        rec["tree_vs_exact"] = float(np.max(np.abs(tree_phi - phi)))
        rec["efficiency"] = eff
    else:
        phi = np.asarray(tree_phi, float)
    rec["reference_seconds"] = time.time() - t0
    print(f"{label}: reference ({time.time() - t0:.0f} s)" + (f", TreeSHAP within {rec['tree_vs_exact']:.1e} of the 2^d coalitions" if d <= 20 else ""), flush=True)
    P = {}
    sur = HarsanyiARSurrogate(f, b, None, TAU2).fit(Xfit)
    P["surrogate"] = sur.explain_local(X)["shapley"]
    ale = ALE2(f).fit(Xfit)
    _, c1, c2, pairs = compute_dividends(ale.predict_surrogate, X, b)
    P["ALE"] = attributions(c1, c2, pairs)
    if d <= 8:
        for index, key in (("STII", "ST_exact"), ("FSII", "FS_exact")):
            P[key] = np.array([from_indices(shapiq.ExactComputer(masked_game(f, x, d), n_players=d)(index=index, order=2), d) for x in X])
    # also at d = 8, where the regression is exact (its budget exceeds 2^d) but the permutation sampling is not
    P["ST_perm"] = np.array([from_indices(shapiq.PermutationSamplingSTII(n=d, max_order=2, random_state=0).approximate(budget_perm, masked_game(f, x, d)), d) for x in X])
    print(f"{label}: Shapley-Taylor estimated ({time.time() - t0:.0f} s)", flush=True)
    P["FS_regression"] = np.array([from_indices(shapiq.RegressionFSII(n=d, max_order=2, random_state=0).approximate(budget, masked_game(f, x, d)), d) for x in X])
    print(f"{label}: Faith-Shap estimated ({time.time() - t0:.0f} s)", flush=True)
    P["KernelSHAP"] = np.asarray(shap.KernelExplainer(f, b[None, :]).shap_values(X, silent=True), float)
    tx = shapiq.TreeExplainer(model=model, mode="interventional", reference_dataset=b[None, :], index="STII", max_order=2)
    P["TreeSHAP-IQ"] = np.array([from_indices(tx.explain(x), d) for x in X])
    for k, v in P.items():
        rec[f"{k}:dist"] = distance(v, phi)
    rec["var_phi"] = float(np.var(phi, axis=0).sum())
    rec["seconds"] = time.time() - t0
    os.makedirs(OUT, exist_ok=True)
    np.savez(path, **rec)
    print(f"{label}: " + "  ".join(f"{k} {rec[k + ':dist']:.4f}" for k in P) + f"  ({rec['seconds']:.0f} s)", flush=True)


# ------------------------------------------------------------------ summary
LABELS = {"surrogate": "surrogate model", "ALE": "ALE, order $\\le 2$", "ST_exact": "Shapley--Taylor, exact",
          "ST_perm": "Shapley--Taylor, estimated", "FS_exact": "Faith--Shap, exact", "FS_regression": "Faith--Shap, estimated",
          "KernelSHAP": "KernelSHAP", "TreeSHAP-IQ": "TreeSHAP-IQ"}
SETTINGS = ("A", "20", "50")


def read(label):
    path = os.path.join(OUT, f"{label}.npz")
    return {k: float(v) for k, v in dict(np.load(path)).items()} if os.path.exists(path) else None


def summary():
    out = Tee("cost_error.txt")
    out("Distance of the local attributions of each method of fig:coste to the exact Shapley values of the model (game at")
    out("the baseline 0), on the 200 instances of timing_total.py, at the budget with which the figure times the method:")
    out("root mean square difference over the instances, summed over the variables, in standard deviations of the exact")
    out("values. '-': out of reach (Faith-Shap exact beyond d = 8, Shapley-Taylor exact beyond d = 20).")
    R = {s: read(s) for s in SETTINGS}
    out(f"\n{'method':28s} " + " ".join(f"{('d = 8' if s == 'A' else 'd = ' + s):>10s}" for s in SETTINGS))
    for m in METHODS:
        out(f"{m:28s} " + " ".join(f"{(R[s][m + ':dist'] if R[s] and m + ':dist' in R[s] else float('nan')):10.4f}" for s in SETTINGS))
    for s in SETTINGS:
        if R[s]:
            extra = f", TreeSHAP within {R[s]['tree_vs_exact']:.1e} of the 2^d coalitions" if "tree_vs_exact" in R[s] else ", reference by TreeSHAP"
            out(f"{s}: budget {R[s]['budget']:.0f}, permutation sampling {R[s]['budget_perm']:.0f} evaluations per instance{extra}")


def latex():
    R = {s: read(s) for s in SETTINGS}
    cell = lambda s, m: (f"${R[s][m + ':dist']:.3f}$" if R[s] and m + ":dist" in R[s] else "---")
    for m in METHODS:
        print(f"{LABELS[m]} & " + " & ".join(cell(s, m) for s in SETTINGS) + r" \\")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", choices=SETTINGS)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--latex", action="store_true")
    a = ap.parse_args()
    if a.summary:
        summary()
    elif a.latex:
        latex()
    else:
        run(a.setting)
