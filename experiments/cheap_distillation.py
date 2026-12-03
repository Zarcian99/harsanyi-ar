"""
Cheap distillations of order two as baselines.

A distillation fits a new model of order two to the predictions of the base model. The paper compares
the surrogate model with an EBM with its default hyperparameters (14 outer bags), which takes minutes.
Here the same is done with two cheap students:

  xgb2      XGBoost with trees of depth two, which is a model of order two by construction (a tree of
            depth two is a sum of functions of at most two variables): learning rate 0.1, trees added
            until the error on 15% of the rows, held out, has not improved in 50 rounds (at most 20 000);
  ebm1      EBM without bagging (outer_bags = 1), the rest by default (see EBM_DEFAULTS below);
  ebm1_10   the same with ten pairs (interactions = 10) instead of every pair.

Stage california. The base models of the activation table (tab:activacion), six networks, and the
XGBoost of California, five seeds each. Students fitted to the predictions on
  fit   the 4000 fitting rows of the surrogate model (4000 evaluations of the base model), and
  all   every training row (16 512 evaluations: all the inputs the data give).
For each: fidelity (R^2 to the base model on the test set) and time on one thread (predictions of the
base model on those rows + fit + predictions on the test set). The surrogate model is fitted on the same
case (baseline 0, as in the table), with the number of evaluations of the base model that its fit makes.

Stage budget. The random problems of shapley_agreement.py (functions of Friedman's generator, each with
XGBoost and with the network; Gaussian inputs with a known correlation, so inputs can be drawn at will).
xgb2 gets the budget of the surrogate model: as many evaluations of the base model as its fit makes
(1 620 002 with d = 8 and 4000 fitting rows), at fresh inputs drawn from the distribution of the data.
Besides the fidelity and the time, the distance of the local attributions of each student to the exact
Shapley values of the base model, as in shapley_agreement.py. A fit with the whole budget takes 12 to
16 minutes, so the paper runs the first five functions (--only random00_xgb,random00_net,...,random04_net).
With --ebm-budget the EBM with one bag gets the same inputs: 9 to 15 minutes a case with the network as
base model and 39 to 68 with XGBoost, so the paper runs the first three functions.

Stage path. With the whole budget the error on the held-out rows is still falling at the limit of 20 000
trees, so the limit, and not the early stopping, ends the fit. This stage fits xgb2 with the whole budget and
a limit of 40 000 trees, and gives its fidelity and the distance of its attributions with the first 2500,
5000, ..., 40 000 trees: what a longer fit would give. Needs the file of the case from the stage budget.
The paper runs random02_xgb.

One file per case in results/cheap_distillation/ (resumable):
    python experiments/cheap_distillation.py --stage california [--worker 0 --workers 2] [--seeds 0]
    python experiments/cheap_distillation.py --stage budget --only random00_xgb,random00_net [--worker 0 --workers 2]
    python experiments/cheap_distillation.py --stage budget --ebm-budget --only random00_xgb,random00_net
    python experiments/cheap_distillation.py --stage path --only random02_xgb
    python experiments/cheap_distillation.py --summary        # cheap_distillation.txt and cheap_distillation_budget.txt
"""
from __future__ import annotations
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"                     # one thread for every library, so that the times compare
import argparse
import time
import warnings
import numpy as np

warnings.simplefilter("ignore")
from common import load, fit_subsample, train_mlp, mean_std, Tee, N_BINS, TAU2, NFIT, SEEDS, RESULTS, XGB_CALIFORNIA
from harsanyi_ar import HarsanyiARSurrogate, TorchModel

OUT = os.path.join(RESULTS, "cheap_distillation")
ACTIVATIONS = ("softplus", "sigmoid", "tanh", "silu", "mish", "gelu")
BASES = ACTIVATIONS + ("xgb",)
STUDENTS = ("xgb2", "ebm1", "ebm1_10")
EBM_DEFAULTS = ("interpret-core 0.7.8, ExplainableBoostingRegressor: outer_bags 14, inner_bags 0, interactions '5x' "
                "(five pairs per variable, at most all of them: the 28 pairs with d = 8), learning_rate 0.04, "
                "max_rounds 50000, early_stopping_rounds 100 (tolerance 1e-5), validation_size 0.15, "
                "smoothing_rounds 500, interaction_smoothing_rounds 100, greedy_ratio 10, max_bins 1024, "
                "max_interaction_bins 64, min_samples_leaf 4, max_leaves 2")
XGB2 = dict(max_depth=2, learning_rate=0.1, n_estimators=20000, early_stopping_rounds=50, tree_method="hist", n_jobs=1)
VALIDATION = 0.15
PATH_TREES = (2500, 5000, 10000, 20000, 30000, 40000)


class Counted:
    """Counts the rows passed to the model."""
    def __init__(self, f):
        self.f, self.rows = f, 0

    def __call__(self, A):
        self.rows += len(A)
        return self.f(A)


def fit_xgb2(X, y, seed, trees=None):
    """XGBoost with trees of depth two, fitted on 85% of the rows and stopped by the error on the other 15%
    (or by the limit of trees, that of XGB2 unless another is given)."""
    import xgboost as xgb
    hold = np.random.RandomState(seed).permutation(len(X))[:int(round(VALIDATION * len(X)))]
    keep = np.setdiff1d(np.arange(len(X)), hold)
    conf = dict(XGB2, n_estimators=trees) if trees else XGB2
    return xgb.XGBRegressor(random_state=seed, **conf).fit(X[keep], y[keep], eval_set=[(X[hold], y[hold])], verbose=False)


def fit_student(kind, X, y, seed):
    """A student fitted to the targets y at the inputs X. Returns its predict function and a note (xgb2: the
    number of trees; EBM: the number of pairs)."""
    if kind == "xgb2":
        m = fit_xgb2(X, y, seed)
        return m.predict, float(m.best_iteration + 1)
    from interpret.glassbox import ExplainableBoostingRegressor
    extra = {"ebm1": {}, "ebm1_10": {"interactions": 10}, "ebm": {"outer_bags": 14}}[kind]
    m = ExplainableBoostingRegressor(random_state=seed, n_jobs=1, **{"outer_bags": 1, **extra}).fit(X, y)
    return (lambda A: m.predict(np.asarray(A, float))), float(sum(len(t) == 2 for t in m.term_features_))


def distil(kind, f, X, Zt, ft, seed, distance=None):
    """Fidelity and times of a student fitted to f at the rows X: labels, fit, predictions on Zt. With
    `distance` (see budget_case), also the distance of its local attributions to the exact Shapley values."""
    t = time.perf_counter(); y = f(X); t_label = time.perf_counter() - t
    t = time.perf_counter(); predict, note = fit_student(kind, X, y, seed); t_fit = time.perf_counter() - t
    t = time.perf_counter(); p = predict(Zt); t_pred = time.perf_counter() - t
    r = {"fid": float(1 - np.mean((p - ft) ** 2) / np.var(ft)), "label_s": t_label, "fit_s": t_fit,
         "predict_s": t_pred, "time_s": t_label + t_fit + t_pred, "rows": float(len(X)), "note": note}
    if distance is not None:
        r["dist"] = distance(predict)
    return r


def surrogate(f, b, Xfit, Zt, ft):
    c = Counted(f)
    t = time.perf_counter(); s = HarsanyiARSurrogate(c, b, N_BINS, TAU2).fit(Xfit); t_fit = time.perf_counter() - t
    rows = c.rows
    t = time.perf_counter(); p = s.predict(Zt); t_pred = time.perf_counter() - t
    return {"fid": float(1 - np.mean((p - ft) ** 2) / np.var(ft)), "fit_s": t_fit, "predict_s": t_pred,
            "time_s": t_fit + t_pred, "rows": float(rows)}


def read(path):
    """The record of a case as {method: {key: value}} plus its scalars."""
    rec = {}
    for key, v in dict(np.load(path)).items():
        if ":" in key:
            rec.setdefault(key.split(":")[0], {})[key.split(":")[1]] = float(v)
        else:
            rec[key] = float(v)
    return rec


def save(path, rec):
    os.makedirs(OUT, exist_ok=True)
    flat = {f"{m}:{k}": v for m, r in rec.items() if isinstance(r, dict) for k, v in r.items()}
    flat.update({k: v for k, v in rec.items() if not isinstance(v, dict)})
    np.savez(path, **flat)


# ------------------------------------------------------------------ California
def california_model(sp, base, seed):
    if base == "xgb":
        import xgboost as xgb
        m = xgb.XGBRegressor(random_state=seed, n_jobs=1, **XGB_CALIFORNIA).fit(sp.Ztr, sp.ytr)
        return lambda A: m.predict(np.asarray(A, dtype=np.float32)).astype(float)
    return TorchModel(train_mlp(sp, "california", base, seed), sp.d, 0).predict


def run_california(base, seed):
    path = os.path.join(OUT, f"california_{base}_seed{seed}.npz")
    keys = [f"{kind}@{tag}" for kind in STUDENTS for tag in ("fit", "all")]
    rec = read(path) if os.path.exists(path) else {}
    if all(k in rec for k in keys):
        return
    import torch
    torch.set_num_threads(1)
    sp = load("california")
    f = california_model(sp, base, seed)
    Xfit = sp.Ztr[fit_subsample(len(sp.Ztr), NFIT, seed)]
    Zt = sp.Zte
    ft = f(Zt)
    if "surrogate" not in rec:
        rec.update({"r2": float(1 - np.mean((ft - sp.yte) ** 2) / np.var(sp.yte)),
                    "surrogate": surrogate(f, np.zeros(sp.d), Xfit, Zt, ft)})
    for kind in STUDENTS:
        for tag, X in (("fit", Xfit), ("all", sp.Ztr)):
            if f"{kind}@{tag}" not in rec:
                rec[f"{kind}@{tag}"] = distil(kind, f, X, Zt, ft, seed)
    save(path, rec)
    print(f"california {base} seed {seed}: surrogate {rec['surrogate']['fid']:.3f} ({rec['surrogate']['time_s']:.1f} s, "
          f"{rec['surrogate']['rows']:.0f} ev.)  " + "  ".join(
              f"{k} {rec[k]['fid']:.3f} ({rec[k]['time_s']:.1f} s)" for k in rec if "@" in k), flush=True)


# ------------------------------------------------------------------ equal budget, random problems
def budget_case(k, w):
    """Random problem k of shapley_agreement.py with base model w, trained as there (seed k). Returns the
    problem, its correlation, the model, the fitting rows of the surrogate model, the predictions of the model
    on the test set, the baseline, and a function that gives the distance of the local attributions of a model
    of order two to the exact Shapley values of the base model, at the test points of shapley_agreement.py."""
    import torch
    torch.set_num_threads(1)
    import shapley_agreement as sa
    from harsanyi_ar.dividends import compute_dividends
    sp, rho, _ = sa.random_problem(k)
    if w == "xgb":
        import xgboost as xgb
        m = xgb.XGBRegressor(random_state=k, n_jobs=1, **XGB_CALIFORNIA).fit(sp.Ztr, sp.ytr)
        f = lambda A: m.predict(np.asarray(A, np.float32)).astype(float)
    else:
        f = TorchModel(train_mlp(sp, "california", "softplus", k), sp.d).predict
    Xfit = sp.Ztr[fit_subsample(len(sp.Ztr), NFIT, k)]
    ft = f(sp.Zte)
    b = np.zeros(sp.d)
    Zs = sp.Zte[:sa.N_SHAP]
    phi, _ = sa.exact_shapley(f, Zs, b)
    var_phi = float(np.var(phi, axis=0).sum())

    def distance(predict):
        _, c1, c2, pairs = compute_dividends(predict, Zs, b)
        return float(np.sqrt(np.mean((sa.attributions(c1, c2, pairs) - phi) ** 2, axis=0).sum() / var_phi))

    return sp, rho, f, Xfit, ft, b, distance


def fresh_inputs(sp, rho, n, k):
    """n inputs drawn from the distribution of the data of random problem k: Gaussian with correlation rho."""
    C = np.full((sp.d, sp.d), rho)
    np.fill_diagonal(C, 1.0)
    return sp.scaler.transform(np.random.RandomState(9000 + k).normal(size=(n, sp.d)) @ np.linalg.cholesky(C).T)


def run_budget(k, w, with_ebm=False):
    """Random problem k with base model w: the students with the budget of the surrogate model, at fresh
    inputs drawn from the distribution of the data (Gaussian with the correlation of the problem)."""
    path = os.path.join(OUT, f"budget_random{k:02d}_{w}.npz")
    if os.path.exists(path) and not with_ebm:
        return
    sp, rho, f, Xfit, ft, b, distance = budget_case(k, w)
    Zt = sp.Zte
    rec = read(path) if os.path.exists(path) else {"rho": float(rho), "surrogate": surrogate(f, b, Xfit, Zt, ft)}
    B = int(rec["surrogate"]["rows"])
    Xnew = fresh_inputs(sp, rho, B, k)
    todo = [("xgb2", "fit", Xfit), ("xgb2", "budget", Xnew), ("ebm1", "fit", Xfit)] + ([("ebm1", "budget", Xnew)] if with_ebm else [])
    for kind, tag, X in todo:
        if f"{kind}@{tag}" not in rec:
            rec[f"{kind}@{tag}"] = distil(kind, f, X, Zt, ft, k, distance)
    save(path, rec)
    print(f"budget random{k:02d} {w} (rho {rho:.2f}): surrogate {rec['surrogate']['fid']:.3f} ({rec['surrogate']['time_s']:.1f} s, {B} ev.)  "
          + "  ".join(f"{key} {r['fid']:.3f} / {r['dist']:.3f} ({r['time_s']:.0f} s)" for key, r in rec.items() if "@" in key), flush=True)


def run_path(k, w):
    """xgb2 with the whole budget and a limit of max(PATH_TREES) trees: fidelity, distance of the attributions
    and error on the held-out rows with the first n trees, n in PATH_TREES."""
    path = os.path.join(OUT, f"path_random{k:02d}_{w}.npz")
    if os.path.exists(path):
        return
    B = int(read(os.path.join(OUT, f"budget_random{k:02d}_{w}.npz"))["surrogate"]["rows"])
    sp, rho, f, Xfit, ft, b, distance = budget_case(k, w)
    Xnew = fresh_inputs(sp, rho, B, k)
    t = time.perf_counter()
    m = fit_xgb2(Xnew, f(Xnew), k, trees=max(PATH_TREES))
    rec = {"rho": float(rho), "trees": float(m.best_iteration + 1), "time_s": time.perf_counter() - t}
    rmse = m.evals_result()["validation_0"]["rmse"]
    for n in PATH_TREES:
        if n <= rec["trees"]:
            predict = lambda A, n=n: m.predict(A, iteration_range=(0, n))
            rec[f"trees{n}"] = {"fid": float(1 - np.mean((predict(sp.Zte) - ft) ** 2) / np.var(ft)),
                                "dist": distance(predict), "rmse": float(rmse[n - 1])}
    save(path, rec)
    print(f"path random{k:02d} {w} (rho {rho:.2f}): {rec['trees']:.0f} trees, {rec['time_s']:.0f} s  "
          + "  ".join(f"{key[5:]}: {r['fid']:.4f} / {r['dist']:.4f}" for key, r in rec.items() if isinstance(r, dict)), flush=True)


# ------------------------------------------------------------------ summary
def summary():
    out = Tee("cheap_distillation.txt")
    out("Cheap distillations of order two, fitted to the predictions of the base model, against the surrogate model.")
    out("xgb2: XGBoost, depth two, learning rate 0.1, early stopping on 15% of the rows. ebm1: EBM with one outer bag.")
    out("ebm1_10: the same with ten pairs. Defaults of the EBM: " + EBM_DEFAULTS + ".")
    out("Fidelity: R^2 to the base model on the test set, mean +- sd over the seeds. Time: labels + fit + predictions on")
    out("the test set, one thread; median [min, max] over the seeds, in seconds.")
    files = sorted(os.listdir(OUT)) if os.path.isdir(OUT) else []
    cols = ["surrogate"] + [f"{k}@{b}" for b in ("fit", "all") for k in STUDENTS]
    for stage in ("california",):
        R = {}
        for fn in files:
            if fn.startswith(stage + "_"):
                base, sd = fn[len(stage) + 1:-4].rsplit("_seed", 1)
                R.setdefault(base, {})[int(sd)] = dict(np.load(os.path.join(OUT, fn)))
        if not R:
            continue
        out(f"\n{stage}: students on the fitting rows (@fit, 4000 evaluations) and on every training row (@all)")
        out(f"{'base model':10s} {'seeds':>5s} {'R^2':>7s} " + " ".join(f"{c:>15s}" for c in cols))
        for base in BASES:
            if base not in R:
                continue
            r = R[base]
            g = lambda k: [float(r[s][k]) for s in sorted(r)]
            out(f"{base:10s} {len(r):5d} {np.mean(g('r2')):7.3f} " + " ".join(f"{mean_std(g(c + ':fid')):>15s}" for c in cols))
        out(f"\n{'time (s)':10s} {'':>13s} " + " ".join(f"{c:>15s}" for c in cols))
        for base in BASES:
            if base not in R:
                continue
            r = R[base]
            g = lambda k: [float(r[s][k]) for s in sorted(r)]
            tm = lambda c: f"{np.median(g(c + ':time_s')):.1f} [{min(g(c + ':time_s')):.0f},{max(g(c + ':time_s')):.0f}]"
            out(f"{base:10s} {'':>13s} " + " ".join(f"{tm(c):>15s}" for c in cols))
        out("\nevaluations of the base model in the fit: surrogate "
            + ", ".join(f"{b} {np.mean([float(R[b][s]['surrogate:rows']) for s in R[b]]):.0f}" for b in BASES if b in R)
            + "; students: 4000 (@fit), 16512 (@all)")
        out("trees kept by xgb2 (mean): " + ", ".join(
            f"{b} {np.mean([float(R[b][s]['xgb2@fit:note']) for s in R[b]]):.0f} / {np.mean([float(R[b][s]['xgb2@all:note']) for s in R[b]]):.0f}"
            for b in BASES if b in R) + "  (@fit / @all)")


def summary_budget(out):
    """Equal budget on the random problems: the students with as many evaluations as the surrogate model."""
    files = sorted(f for f in (os.listdir(OUT) if os.path.isdir(OUT) else []) if f.startswith("budget_"))
    if not files:
        return
    sa_dir = os.path.join(RESULTS, "shapley_agreement")
    out("\nequal budget, random problems: the students with the evaluations of the fit of the surrogate model, at fresh")
    out("inputs drawn from the distribution of the data. Per method: fidelity / distance of its local attributions to the")
    out("exact Shapley values of the base model (as in shapley_agreement.py) / time in seconds. The distance of the")
    out("surrogate model is that of shapley_agreement.py.")
    cols = ("xgb2@fit", "ebm1@fit", "xgb2@budget", "ebm1@budget")
    out(f"{'case':16s} {'rho':>5s} {'budget':>9s} {'surrogate':>22s} " + " ".join(f"{c:>22s}" for c in cols))
    rows = []
    for fn in files:
        r = read(os.path.join(OUT, fn))
        case = fn[len("budget_"):-4]
        core = np.load(os.path.join(sa_dir, f"core_{case}.npz"))
        ds = float(np.sqrt(core["surrogate:sse"] / core["var_phi"])[0])
        cell = lambda m: (f"{r[m]['fid']:.3f} / {r[m]['dist']:.3f} / {r[m]['time_s']:5.0f}" if m in r else "-")
        out(f"{case:16s} {r['rho']:5.2f} {r['surrogate']['rows']:9.0f} "
            f"{r['surrogate']['fid']:.3f} / {ds:.3f} / {r['surrogate']['time_s']:5.1f}".ljust(55) + " ".join(f"{cell(c):>22s}" for c in cols))
        rows.append((case, r, ds))
    for kind in ("xgb2", "ebm1"):
        done = [(c, r, ds) for c, r, ds in rows if f"{kind}@budget" in r]
        if not done:
            continue
        g = lambda m, key: np.array([r[m][key] for _, r, _ in done])
        fs, ff, fb = g("surrogate", "fid"), g(f"{kind}@fit", "fid"), g(f"{kind}@budget", "fid")
        d_s, d_b = np.array([ds for _, _, ds in done]), g(f"{kind}@budget", "dist")
        ts, tb = g("surrogate", "time_s"), g(f"{kind}@budget", "time_s")
        out(f"\n{kind}, {len(done)} cases with the whole budget. Fidelity, median: surrogate {np.median(fs):.3f}, {kind} with 4000 rows "
            f"{np.median(ff):.3f}, {kind} with the budget {np.median(fb):.3f}.")
        out(f"{kind} with the budget against the surrogate, fidelity within 0.001: higher in {int(np.sum(fb > fs + 0.001))}, "
            f"equal in {int(np.sum(np.abs(fb - fs) <= 0.001))}, lower in {int(np.sum(fb < fs - 0.001))} "
            f"(differences from {np.min(fb - fs):+.3f} to {np.max(fb - fs):+.3f}).")
        out(f"attributions: closer for the surrogate (by more than 0.005) in {int(np.sum(d_s < d_b - 0.005))}, within 0.005 in "
            f"{int(np.sum(np.abs(d_s - d_b) <= 0.005))}, closer for {kind} with the budget in {int(np.sum(d_b < d_s - 0.005))}; "
            f"median distance: surrogate {np.median(d_s):.3f}, {kind} with the budget {np.median(d_b):.3f}.")
        out(f"time, median: surrogate {np.median(ts):.1f} s, {kind} with the budget {np.median(tb):.0f} s "
            f"(from {tb.min():.0f} to {tb.max():.0f}).")
        if kind == "xgb2":
            trees = g("xgb2@budget", "note")
            out(f"trees of xgb2 with the budget: from {trees.min():.0f} to {trees.max():.0f}; at the limit of {XGB2['n_estimators']} in "
                f"{int(np.sum(trees == XGB2['n_estimators']))} of the {len(done)} (with 4000 rows, from {g('xgb2@fit', 'note').min():.0f} "
                f"to {g('xgb2@fit', 'note').max():.0f}).")
    paths = sorted(f for f in os.listdir(OUT) if f.startswith("path_"))
    if paths:
        out("\nxgb2 with the whole budget along its fit (limit of 40 000 trees): fidelity / distance of the attributions with")
        out("the first n trees.")
        for fn in paths:
            r = read(os.path.join(OUT, fn))
            out(f"{fn[len('path_'):-4]:16s} {r['rho']:5.2f}  " + "  ".join(
                f"{n}: {r[f'trees{n}']['fid']:.4f} / {r[f'trees{n}']['dist']:.4f}" for n in PATH_TREES if f"trees{n}" in r)
                + f"  (trees used: {r['trees']:.0f}; {r['time_s']:.0f} s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("california", "budget", "path"), default="california")
    ap.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    ap.add_argument("--bases", default=",".join(BASES))
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--only", default="", help="stages budget and path: comma-separated cases, e.g. random03_net")
    ap.add_argument("--ebm-budget", action="store_true", help="budget stage: also the EBM with the whole budget (slow)")
    a = ap.parse_args()
    if a.summary:
        summary()
        summary_budget(Tee("cheap_distillation_budget.txt"))
    elif a.stage == "budget":
        J = [(k, w) for k in range(20) for w in ("xgb", "net")]
        for i, (k, w) in enumerate(J):
            if i % a.workers == a.worker and (not a.only or f"random{k:02d}_{w}" in a.only.split(",")):
                run_budget(k, w, a.ebm_budget)
    elif a.stage == "path":
        for case in a.only.split(","):                  # explicit cases only: each takes half an hour
            run_path(int(case[6:8]), case[9:])
    elif a.stage == "california":
        J = [(b, int(s)) for s in a.seeds.split(",") for b in a.bases.split(",")]
        for i, (b, s) in enumerate(J):
            if i % a.workers == a.worker:
                run_california(b, s)
