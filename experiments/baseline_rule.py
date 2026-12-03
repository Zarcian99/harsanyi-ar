"""
A rule to choose the baseline, and the mean over several baselines.

The surrogate model masks the absent variables at a baseline b. In the population b does not change its
prediction (Proposition "objetivo"); in a sample it does, through the size of the residual r^k = f - f^k
that the dividends alone leave and the correction has to undo. This script compares, on the same models,

  candidates   mean     the vector 0, the training mean of the standardised features (the default);
               median   the median of each feature over the training rows;
               medoid   the fitting row with the smallest sum of Euclidean distances to the other fitting rows;
               mode     the fitting row in the densest region: the one whose k-th nearest fitting row is the
                        closest, k = ceil(sqrt(n));
  rule         the candidate with the smallest ||r^k||^2 / Var f on the fitting sample. It needs no labels and
               1 + d + C(d, 2) evaluations of the model per fitting row and candidate;
  mean of B    B fitting rows drawn at random; the surrogate model is built at each of them, on the same
               fitting sample, and the B predictions are averaged. The mean of the B truncations f^k is the
               truncation of the game in which an absent variable takes the values of those B rows (the
               marginal, or interventional, game); with every row and a tree ensemble it is what glex
               computes with its default weighting (glex_compare.py). It costs B fits.

Fidelity is the R^2 to the model on the test rows (the mean over the outputs on Wine), five seeds.

Cases (--stage paper): the six networks of California of the table of activations and its XGBoost; cancer and
Wine with XGBoost and with the softplus network (the models of ale2_fidelity.py).
--stage more: the eight larger data sets of more_datasets.py, both models, first 2000 test rows; a categorical
coordinate of the mean and of the median stays at its mode, and the grid is the quantile grid of the code.

One file per case and seed in results/baseline_rule/ (resumable):
    python experiments/baseline_rule.py --stage paper [--worker 0 --workers 2] [--seeds 0] [--only california_gelu]
    python experiments/baseline_rule.py --stage more --only house_16H_net,pol_net [--seeds 0]
    python experiments/baseline_rule.py --summary          # results/baseline_rule.txt
    python experiments/baseline_rule.py --latex            # the rows of the table of the appendix (tab:baseline)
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
from common import load, fit_subsample, train_mlp, Tee, TAU2, NFIT, SEEDS, RESULTS
from harsanyi_ar import HarsanyiARSurrogate, TorchModel
from harsanyi_ar.dividends import truncated_prediction

OUT = os.path.join(RESULTS, "baseline_rule")
ACTIVATIONS = ("softplus", "sigmoid", "tanh", "silu", "mish", "gelu")
PAPER = tuple(f"california_{a}" for a in ACTIVATIONS) + ("california_xgb", "cancer_xgb", "cancer_net", "wine_xgb", "wine_net")
CANDIDATES = ("mean", "median", "medoid", "mode")
B_LIST = (1, 5, 10, 20)                      # numbers of baselines averaged


class Counted:
    """Counts the rows passed to the model."""
    def __init__(self, f):
        self.f, self.rows = f, 0

    def __call__(self, A):
        self.rows += len(A)
        return self.f(A)


# ------------------------------------------------------------------ cases
def load_case(case, seed):
    """Output functions of the model, fitting rows, test rows, training rows, default baseline and the
    indices of the categorical variables."""
    dataset, which = case.rsplit("_", 1)
    if case in PAPER:
        import torch
        torch.set_num_threads(1)
        from ale2_fidelity import outputs
        sp = load(dataset)
        if which in ACTIVATIONS:
            fs = [TorchModel(train_mlp(sp, dataset, which, seed), sp.d, 0).predict]
        else:
            fs = outputs(sp, dataset, which, seed)
        Xfit = sp.Ztr[fit_subsample(len(sp.Ztr), NFIT, seed)] if dataset == "california" else sp.Ztr
        return [lambda A, f=f: np.asarray(f(A), float) for f in fs], Xfit, sp.Zte, sp.Ztr, np.zeros(sp.d), []
    import more_datasets as md
    sp, cat_idx, b0 = md.load_more(dataset)
    f = md.base_model(sp, cat_idx, which, seed)
    return [f], sp.Ztr[fit_subsample(len(sp.Ztr), NFIT, seed)], sp.Zte[:md.N_TEST], sp.Ztr, b0, cat_idx


def candidate_baselines(Ztr, Xfit, b0, cat_idx):
    from sklearn.metrics import pairwise_distances
    num = [j for j in range(Xfit.shape[1]) if j not in cat_idx]
    median = b0.copy()
    median[num] = np.median(Ztr[:, num], axis=0)
    D = pairwise_distances(Xfit)
    k = int(np.ceil(np.sqrt(len(Xfit))))
    kth = np.partition(D, k, axis=1)[:, k]             # distance to the k-th nearest other row (column 0 is the row itself)
    return {"mean": b0.copy(), "median": median, "medoid": Xfit[np.argmin(D.sum(axis=1))].copy(),
            "mode": Xfit[np.argmin(kth)].copy()}


def r2(y, p):
    return float(1 - np.mean((y - p) ** 2) / np.var(y))


def residual_norm(fs, yfit, Xfit, b):
    """||r^k||^2 / Var f on the fitting sample, r^k = f - f^k with baseline b (mean over the outputs)."""
    return float(np.mean([np.mean((y - truncated_prediction(f, Xfit, b)) ** 2) / np.var(y) for f, y in zip(fs, yfit)]))


def predictions(fs, b, Xfit, Zt):
    """Predictions on Zt of the surrogate model with baseline b and of its dividends alone, per output."""
    P, Pd = [], []
    for f in fs:
        sur = HarsanyiARSurrogate(f, b, None, TAU2).fit(Xfit)
        P.append(sur.predict(Zt))
        Pd.append(sur.predict_dividends_only(Zt))
    return P, Pd


def run(case, seed, b_list=B_LIST):
    path = os.path.join(OUT, f"{case}_seed{seed}.npz")
    if os.path.exists(path):
        return
    t00 = time.time()
    fs0, Xfit, Zt, Ztr, b0, cat_idx = load_case(case, seed)
    counters = [Counted(f) for f in fs0]
    fs = counters
    rows = lambda: sum(c.rows for c in counters)
    fz = [f(Zt) for f in fs0]
    yfit = [f(Xfit) for f in fs0]
    fid = lambda P: float(np.mean([r2(y, p) for y, p in zip(fz, P)]))
    cands = candidate_baselines(Ztr, Xfit, b0, cat_idx)
    rec = {"d": Xfit.shape[1], "n_fit": len(Xfit), "n_test": len(Zt), "outputs": len(fs)}
    for name, b in cands.items():
        r0 = rows()
        rec[f"{name}:crit"] = residual_norm(fs, yfit, Xfit, b)
        rec["rows_rule"] = rows() - r0                       # evaluations of the criterion, per candidate
        r0, t = rows(), time.time()
        P, Pd = predictions(fs, b, Xfit, Zt)
        rec[f"{name}:seconds"], rec["rows_surrogate"] = time.time() - t, rows() - r0      # fit and predictions, per baseline
        rec[f"{name}:fid"], rec[f"{name}:fid_div"] = fid(P), fid(Pd)
        rec[f"b:{name}"] = b
    crit = [rec[f"{c}:crit"] for c in CANDIDATES]
    rec["rule:choice"] = int(np.argmin(crit))
    rec["rule:fid"] = rec[f"{CANDIDATES[rec['rule:choice']]}:fid"]
    # the mean over baselines drawn from the fitting rows
    order = np.random.RandomState(1000 + seed).permutation(len(Xfit))[:max(b_list)]
    S, Sd, t = [np.zeros(len(Zt)) for _ in fs], [np.zeros(len(Zt)) for _ in fs], time.time()
    single = []
    for m, i in enumerate(order, start=1):
        P, Pd = predictions(fs, Xfit[i], Xfit, Zt)
        single.append(fid(P))
        for o in range(len(fs)):
            S[o] += P[o]
            Sd[o] += Pd[o]
        if m in b_list:
            rec[f"avg{m}:fid"], rec[f"avg{m}:fid_div"] = fid([s / m for s in S]), fid([s / m for s in Sd])
            rec[f"avg{m}:seconds"] = time.time() - t
    rec["single:fid"] = np.array(single)                     # each drawn row as the only baseline
    rec["seconds"] = time.time() - t00
    os.makedirs(OUT, exist_ok=True)
    np.savez(path, **rec)
    print(f"{case} seed {seed}: " + "  ".join(f"{c} {rec[f'{c}:fid']:.3f} (r {rec[f'{c}:crit']:.2f})" for c in CANDIDATES)
          + f"  -> rule: {CANDIDATES[rec['rule:choice']]} {rec['rule:fid']:.3f}  |  mean of "
          + ", ".join(f"{m}: {rec[f'avg{m}:fid']:.3f}" for m in b_list) + f"  ({rec['seconds']:.0f} s)", flush=True)


# ------------------------------------------------------------------ summary
def read(case):
    """{key: array over the seeds present} for a case."""
    recs = []
    for s in SEEDS:
        path = os.path.join(OUT, f"{case}_seed{s}.npz")
        if os.path.exists(path):
            recs.append(dict(np.load(path)))
    if not recs:
        return None
    return {k: np.array([r[k] for r in recs]) for k in recs[0] if not k.startswith("b:") and k != "single:fid"} | {
        "single": np.concatenate([r["single:fid"] for r in recs])}


def word(a, b, tol=0.001):
    """a against b, fidelities paired by seed: the rule of the paper (more_datasets._word)."""
    from more_datasets import _word
    return _word(a, b, tol)


def summary():
    out = Tee("baseline_rule.txt")
    cases = sorted({f[:f.rindex("_seed")] for f in (os.listdir(OUT) if os.path.isdir(OUT) else []) if f.endswith(".npz")},
                   key=lambda c: (PAPER.index(c) if c in PAPER else len(PAPER), c))
    B = max(B_LIST)
    out("Fidelity of the surrogate model by baseline (R^2 to the model on the test rows; mean over the seeds).")
    out("rule: the candidate with the smallest ||r^k||^2 / Var f on the fitting sample; chosen: how many seeds chose each")
    out(f"candidate, in the order {', '.join(CANDIDATES)}. mean of {B}: the mean of the surrogate models built at {B} fitting rows.")
    out("vs: the rule, and the mean of baselines, against the default (the mean), paired by seed.")
    out(f"\n{'case':22s} {'seeds':>5s} " + " ".join(f"{c:>7s}" for c in CANDIDATES) + f" {'rule':>7s} {'chosen':>10s} {'vs mean':>8s} "
        f"{'best':>7s} {'mean of ' + str(B):>10s} {'vs mean':>8s} {'vs rule':>8s}")
    for case in cases:
        R = read(case)
        best = np.max([R[f"{c}:fid"] for c in CANDIDATES], axis=0)
        chosen = "/".join(str(int(np.sum(R["rule:choice"] == i))) for i in range(len(CANDIDATES)))
        out(f"{case:22s} {len(R['rule:fid']):5d} " + " ".join(f"{R[f'{c}:fid'].mean():7.3f}" for c in CANDIDATES)
            + f" {R['rule:fid'].mean():7.3f} {chosen:>10s} {word(R['rule:fid'], R['mean:fid']):>8s} {best.mean():7.3f} "
            f"{R[f'avg{B}:fid'].mean():10.3f} {word(R[f'avg{B}:fid'], R['mean:fid']):>8s} {word(R[f'avg{B}:fid'], R['rule:fid']):>8s}")
    out("\n||r^k||^2 / Var f on the fitting sample (the criterion of the rule), mean over the seeds")
    out(f"{'case':22s} " + " ".join(f"{c:>8s}" for c in CANDIDATES))
    for case in cases:
        R = read(case)
        out(f"{case:22s} " + " ".join(f"{R[f'{c}:crit'].mean():8.3f}" for c in CANDIDATES))
    out("\nThe dividends alone (no correction): fidelity with each candidate and with the mean over baselines")
    out(f"{'case':22s} " + " ".join(f"{c:>7s}" for c in CANDIDATES) + " " + " ".join(f"{'mean of ' + str(m):>10s}" for m in B_LIST))
    for case in cases:
        R = read(case)
        out(f"{case:22s} " + " ".join(f"{R[f'{c}:fid_div'].mean():7.3f}" for c in CANDIDATES) + " "
            + " ".join(f"{R[f'avg{m}:fid_div'].mean():10.3f}" for m in B_LIST))
    out("\nThe surrogate model with the mean over B baselines, by B; and with one random fitting row as baseline")
    out(f"(median, minimum and maximum over the {B} rows of every seed)")
    out(f"{'case':22s} " + " ".join(f"{'B = ' + str(m):>8s}" for m in B_LIST) + f" {'one row: median':>16s} {'min':>8s} {'max':>7s}")
    for case in cases:
        R = read(case)
        out(f"{case:22s} " + " ".join(f"{R[f'avg{m}:fid'].mean():8.3f}" for m in B_LIST)
            + f" {np.median(R['single']):16.3f} {R['single'].min():8.3f} {R['single'].max():7.3f}")
    out("\nCost. Evaluations of the model: the criterion of the rule, per candidate; one surrogate model (fit and")
    out("predictions on the test rows); seconds of one surrogate model and of the mean of baselines (one thread).")
    out(f"{'case':22s} {'criterion':>10s} {'surrogate':>11s} {'seconds':>8s} {'mean of ' + str(B) + ', s':>14s}")
    for case in cases:
        R = read(case)
        out(f"{case:22s} {R['rows_rule'].mean():10.0f} {R['rows_surrogate'].mean():11.0f} {R['mean:seconds'].mean():8.1f} "
            f"{R[f'avg{B}:seconds'].mean():14.1f}")


LABELS = {"california_softplus": "softplus", "california_sigmoid": "sigmoid", "california_tanh": "tanh", "california_silu": "SiLU",
          "california_mish": "Mish", "california_gelu": "GELU", "california_xgb": "California, XGBoost", "cancer_xgb": "cancer, XGBoost",
          "cancer_net": "cancer, network", "wine_xgb": "Wine, XGBoost", "wine_net": "Wine, network",
          "bike_net": "Bike Sharing", "bank_net": "Bank Marketing", "house_16H_net": r"house\_16H", "credit_net": "Credit Default",
          "pol_net": "pol"}
MORE = ("bike_net", "bank_net", "house_16H_net", "credit_net", "pol_net")   # the networks of the larger data sets in the table


def table_values(case):
    """Mean fidelity over the seeds, in the order of the columns of tab:baseline."""
    R = read(case)
    return [float(R[f"{c}:fid"].mean()) for c in CANDIDATES] + [float(R["rule:fid"].mean())]


def cells(values):
    """The cells of one row of tab:baseline: the highest printed value and those within 0.001 of it in bold."""
    shown = [float("%.3f" % x) for x in values]
    top = max(shown)
    return [(r"$\mathbf{%.3f}$" if top - x <= 0.001 + 1e-9 else "$%.3f$") % x for x in shown]


def latex():
    """Rows of tab:baseline."""
    lines = [r"\multicolumn{6}{@{}l}{\emph{California, network}}\\"]
    for case in PAPER:
        if case == "california_xgb":
            lines += [r"\addlinespace[2pt]", r"\multicolumn{6}{@{}l}{\emph{Other models}}\\"]
        lines.append(f"{LABELS[case]} & " + " & ".join(cells(table_values(case))) + r" \\")
    more = [c for c in MORE if (R := read(c)) is not None and len(R["rule:fid"]) == len(SEEDS)]
    if more:
        lines += [r"\addlinespace[2pt]", r"\multicolumn{6}{@{}l}{\emph{Larger data sets, network}}\\"]
        for case in more:
            lines.append(f"{LABELS[case]} & " + " & ".join(cells(table_values(case))) + r" \\")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--latex", action="store_true")
    ap.add_argument("--stage", choices=("paper", "more"), default="paper")
    ap.add_argument("--only", default="", help="comma-separated cases, e.g. california_gelu or house_16H_net")
    ap.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        summary()
    elif a.latex:
        latex()
    else:
        if a.stage == "paper":
            cases = list(PAPER)
        else:
            import more_datasets as md
            cases = [f"{ds}_{w}" for ds in md.DATASETS if ds != "superconductivity" for w in md.MODELS]
        if a.only:
            cases = [c for c in a.only.split(",")]
        J = [(c, int(s)) for s in a.seeds.split(",") for c in cases]
        for i, (c, s) in enumerate(J):
            if i % a.workers == a.worker:
                run(c, s)
