"""
The synthetic functions on every kind of input: the complete grid behind the tables
"Reconstruction in distribution" (tab:ar) and of the intercept (tab:ablacion_kappa).

Eight functions of four variables: those of the two tables. Four kinds of input: standard Gaussian or
standardised log-normal (exp of a standard Gaussian, minus its mean, over its standard deviation), independent
or with pairwise correlation 0.7 (of the underlying Gaussian variables). Protocol of tab:ar: the surrogate model
of order two is fitted on 4000 points of a background sample of 20 000, with baseline 0, twenty quantile bins
and no shrinkage, and compared with the function on 5000 test points; five seeds. The Gaussian cells reproduce
table2_synthetic.py, and the cells of ablation_kappa.py are reproduced too (same draws).

Per cell (stage core, about a minute in all):
  dividends   R^2 of the dividends alone against the function;
  surrogate   R^2 of the surrogate model;
  top10       share of the variance of the function, on the 5000 test points, carried by its ten most
              extreme values: with heavy tails a few points decide R^2, which then changes with the seed;
  empty       share of the cells of the grids of the six pairs without fitting points.
Stage ale (a minute in all): ALE of order <= 2 alone, fitted on the same points (ale2_fidelity.ALE2), and the
size of the residual of the dividends alone, ||r^k||^2 / Var f on the test points.
Stage ebm (a few seconds a fit): an EBM with one fit (outer_bags = 1, the rest by default) fitted to the function
at the same 4000 points, as a reference of what a model of order two fitted to those points reaches. On these
noise-free smooth functions the default EBM, which averages 14 fits, takes up to two minutes a fit; stage ebm14
fits it on the cells listed in EBM14_CELLS, to measure what the one fit loses.
Stage size (the cells listed in SIZE_CELLS): the surrogate model fitted on 4000, 16 000 and 64 000 points
(20, 32 and 51 bins by the rule), to tell an error of estimation from one of the target.
Stage baselines (the same cells): the mean of the surrogate models built at 20 fitting rows drawn at random, as
in baseline_rule.py.

One file per cell and stage in results/synthetic_grid/ (resumable):
    python experiments/synthetic_grid.py --stage core
    python experiments/synthetic_grid.py --stage ale
    python experiments/synthetic_grid.py --stage ebm [--worker 0 --workers 2]
    python experiments/synthetic_grid.py --stage ebm14
    python experiments/synthetic_grid.py --stage size
    python experiments/synthetic_grid.py --stage baselines
    python experiments/synthetic_grid.py --summary       # results/synthetic_grid.txt
    python experiments/synthetic_grid.py --latex         # the rows of the table of the appendix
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
from common import Tee, N_BINS, TAU2, RESULTS
from harsanyi_ar import HarsanyiARSurrogate
from harsanyi_ar.ale import cell_index
from table2_synthetic import f_net, f_step, D, N_BG, N_FIT, N_TEST
from ablation_kappa import sample

OUT = os.path.join(RESULTS, "synthetic_grid")
SEEDS = (0, 1, 2, 3, 4)
FUNCTIONS = [
    ("pure order 2",       r"$x_1x_2+x_3x_4$",                lambda X: X[:, 0] * X[:, 1] + X[:, 2] * X[:, 3]),
    ("additive + order 2", r"$x_1+x_2+x_1x_2$",               lambda X: X[:, 0] + X[:, 1] + X[:, 0] * X[:, 1]),
    ("order-3 cosine",     r"$\cos x_1\cos x_2\cos x_3$",     lambda X: np.cos(X[:, 0]) * np.cos(X[:, 1]) * np.cos(X[:, 2])),
    ("order-3 monomial",   r"$x_1x_2x_3$",                    lambda X: X[:, 0] * X[:, 1] * X[:, 2]),
    ("additive + order 3", r"$2(x_1{+}x_2{+}x_3)+x_1x_2x_3$", lambda X: 2 * (X[:, 0] + X[:, 1] + X[:, 2]) + X[:, 0] * X[:, 1] * X[:, 2]),
    ("even order 3",       r"$x_1^{2}x_2^{2}x_3^{2}$",        lambda X: X[:, 0] ** 2 * X[:, 1] ** 2 * X[:, 2] ** 2),
    ("softplus network",   r"$f_{\mathrm{net}}$",             f_net),
    ("step function",      r"$f_{\mathrm{step}}$",            f_step),
]
INPUTS = [("Gaussian, independent", 0.0, False), ("Gaussian, rho = 0.7", 0.7, False),
          ("log-normal, independent", 0.0, True), ("log-normal, rho = 0.7", 0.7, True)]
SIZES = (4000, 16000, 64000)
N_BASELINES = 20
ORDER4 = ("dividends", "ALE", "EBM", "surrogate")
SIZE_CELLS = [(2, 1), (2, 3), (2, 0), (7, 1)]          # (function, input): the cosine with correlation and without; the step function
# cells with the default EBM (14 fits) too: three polynomials, the cosine with correlation, and the cells where the
# EBM with one fit is within 0.02 of the surrogate model (a default EBM could change the verdict there)
EBM14_CELLS = [(0, 0), (1, 0), (3, 0), (2, 1), (7, 0), (6, 0), (4, 0), (6, 1), (7, 1), (7, 3)]


def r2(y, p):
    return float(1 - np.mean((y - p) ** 2) / np.var(y))


def draw(fi, ii, seed, n_fit=N_FIT):
    """The function, its fitting and test points: the draws of table2_synthetic.py and ablation_kappa.py."""
    _, rho, lognormal = INPUTS[ii]
    f = lambda Z, g=FUNCTIONS[fi][2]: g(np.asarray(Z, float))
    rng = np.random.RandomState(seed)
    n_bg = max(N_BG, n_fit)
    X_bg, X_test = sample(rng, n_bg, rho, lognormal), sample(rng, N_TEST, rho, lognormal)
    return f, X_bg[rng.choice(n_bg, size=n_fit, replace=False)], X_test


def empty_cells(sur, Xfit):
    """Share of the cells of the grids of the pairs without fitting points."""
    shares = []
    for (i, j) in sur.pairs:
        ei, ej = sur._edges(i, Xfit[:, i]), sur._edges(j, Xfit[:, j])
        H = np.zeros((len(ei) - 1, len(ej) - 1))
        np.add.at(H, (cell_index(Xfit[:, i], ei), cell_index(Xfit[:, j], ej)), 1)
        shares.append(np.mean(H == 0))
    return float(np.mean(shares))


def run(fi, ii, stage):
    path = os.path.join(OUT, f"{stage}_f{fi}_i{ii}.npz")
    if os.path.exists(path):
        return
    t0, rec = time.time(), {}
    for seed in SEEDS:
        if stage == "core":
            f, Xfit, Xt = draw(fi, ii, seed)
            y = f(Xt)
            sur = HarsanyiARSurrogate(f, np.zeros(D), N_BINS, TAU2).fit(Xfit)
            dev = np.sort((y - y.mean()) ** 2)
            vals = {"dividends": sur.fidelity_dividends_only(Xt), "surrogate": sur.fidelity(Xt),
                    "top10": float(dev[-10:].sum() / dev.sum()), "empty": empty_cells(sur, Xfit),
                    "kappa": float(sur.kappa / np.std(y))}
        elif stage == "ale":
            from ale2_fidelity import ALE2
            from harsanyi_ar.dividends import truncated_prediction
            f, Xfit, Xt = draw(fi, ii, seed)
            y = f(Xt)
            vals = {"ALE": r2(y, ALE2(f).fit(Xfit).predict_surrogate(Xt)),
                    "residual": float(np.mean((y - truncated_prediction(f, Xt, np.zeros(D))) ** 2) / np.var(y))}
        elif stage == "baselines":
            f, Xfit, Xt = draw(fi, ii, seed)
            rows = np.random.RandomState(1000 + seed).permutation(len(Xfit))[:N_BASELINES]
            P = np.mean([HarsanyiARSurrogate(f, Xfit[i], N_BINS, TAU2).fit(Xfit).predict(Xt) for i in rows], axis=0)
            vals = {"mean of baselines": r2(f(Xt), P)}
        elif stage in ("ebm", "ebm14"):
            from interpret.glassbox import ExplainableBoostingRegressor
            f, Xfit, Xt = draw(fi, ii, seed)
            bags = {"outer_bags": 1} if stage == "ebm" else {}
            m = ExplainableBoostingRegressor(random_state=seed, n_jobs=1, **bags).fit(Xfit, f(Xfit))
            name = "EBM" if stage == "ebm" else "EBM14"
            vals = {name: r2(f(Xt), m.predict(Xt)), f"{name}:pairs": float(sum(len(t) == 2 for t in m.term_features_))}
        else:
            vals = {}
            for n in SIZES:
                f, Xfit, Xt = draw(fi, ii, seed, n)
                sur = HarsanyiARSurrogate(f, np.zeros(D), N_BINS, TAU2).fit(Xfit)
                vals[f"surrogate{n}"], vals[f"bins{n}"] = sur.fidelity(Xt), float(sur.n_bins)
        for k, v in vals.items():
            rec.setdefault(k, []).append(v)
    os.makedirs(OUT, exist_ok=True)
    np.savez(path, **{k: np.array(v) for k, v in rec.items()})
    print(f"{stage} {FUNCTIONS[fi][0]:20s} {INPUTS[ii][0]:24s} " + "  ".join(f"{k} {np.mean(v):.3f} +- {np.std(v):.3f}" for k, v in rec.items())
          + f"  ({time.time() - t0:.0f} s)", flush=True)


# ------------------------------------------------------------------ summary
UNSTABLE = 0.9       # a cell is flagged when the ten most extreme test points carry more than this share of the variance


def cell(fi, ii):
    out = {}
    for stage in ("core", "ale", "ebm", "ebm14", "size", "baselines"):
        path = os.path.join(OUT, f"{stage}_f{fi}_i{ii}.npz")
        if os.path.exists(path):
            out.update(dict(np.load(path)))
    return out


def complete(c):
    return all(m in c for m in ORDER4)


def verdict(c):
    """The surrogate model against the most faithful of the other three (by mean), paired by seed: the rule of
    the table of the larger data sets (more_datasets._word)."""
    from more_datasets import _word
    best = max((m for m in ORDER4 if m != "surrogate"), key=lambda m: c[m].mean())
    return _word(c["surrogate"], c[best]), best


def unstable(c):
    return bool(c["top10"].mean() > UNSTABLE)


def summary():
    out = Tee("synthetic_grid.txt")
    out("Fidelity (R^2 against the function, 5000 test points) of four models of order two of each function: the dividends")
    out("alone, ALE alone, an EBM with one fit fitted to the function at the 4000 fitting points, and the surrogate model;")
    out("mean +- sd over five seeds. vs best: the surrogate model against the most faithful of the other three (named),")
    out("paired by seed (tie: the 95% interval of the difference contains zero, or it is below 0.001).")
    out("top10: share of the variance of the function carried by its ten most extreme test values (mean over the seeds);")
    out(f"above {UNSTABLE} the cell is flagged (*): R^2 is decided by a few points. empty: share of the cells of the grids of the")
    out("pairs without fitting points. residual: ||r^k||^2 / Var f of the dividends alone, on the test points.")
    counts = {}
    for ii, (iname, _, _) in enumerate(INPUTS):
        out(f"\n== {iname} ==")
        out(f"{'function':20s} " + " ".join(f"{m:>18s}" for m in ORDER4) + f" {'vs best':>16s} {'top10':>6s} {'empty':>6s} {'residual':>9s}")
        for fi, (fname, _, _) in enumerate(FUNCTIONS):
            c = cell(fi, ii)
            if "surrogate" not in c:
                continue
            ms = lambda k: f"{c[k].mean():9.3f} +- {c[k].std():.3f}" if k in c else f"{'-':>18s}"
            w, best = verdict(c) if complete(c) else ("-", "-")
            flag = "*" if unstable(c) else ""
            counts.setdefault(iname, []).append("flagged" if flag else w)
            out(f"{fname:20s} " + " ".join(f"{ms(m):>18s}" for m in ORDER4) + f" {w + flag + ' (' + best + ')':>16s} {c['top10'].mean():6.2f} "
                f"{c['empty'].mean():6.2f} " + (f"{c['residual'].mean():9.2f}" if "residual" in c else ""))
    out("\nthe surrogate model against the best of the other three, cells by kind of input (flagged cells apart)")
    total = []
    for iname, ws in counts.items():
        total += ws
        out(f"  {iname:24s} " + ", ".join(f"{w} {ws.count(w)}" for w in ("better", "tie", "worse", "flagged", "-") if ws.count(w)))
    out(f"  {'all':24s} " + ", ".join(f"{w} {total.count(w)}" for w in ("better", "tie", "worse", "flagged", "-") if total.count(w)))
    rows = [(fi, ii) for fi, ii in EBM14_CELLS if "EBM14" in cell(fi, ii) and "EBM" in cell(fi, ii)]
    if rows:
        out("\nthe EBM with one fit against the default EBM (14 fits)")
        for fi, ii in rows:
            c = cell(fi, ii)
            out(f"  {FUNCTIONS[fi][0]:20s} {INPUTS[ii][0]:24s} one fit {c['EBM'].mean():.3f}   default {c['EBM14'].mean():.3f}")
    rows = [(fi, ii) for fi, ii in SIZE_CELLS if "surrogate4000" in cell(fi, ii)]
    if rows:
        out("\nthe surrogate model by number of fitting points (bins by the rule); with the mean of 20 baselines (4000 points)")
        out(f"{'function':20s} {'inputs':24s} " + " ".join(f"{n:>16d}" for n in SIZES) + f" {'mean of 20':>18s}")
        for fi, ii in rows:
            c = cell(fi, ii)
            out(f"{FUNCTIONS[fi][0]:20s} {INPUTS[ii][0]:24s} " + " ".join(f"{c[f'surrogate{n}'].mean():8.3f} +- {c[f'surrogate{n}'].std():.3f}" for n in SIZES)
                + (f" {c['mean of baselines'].mean():9.3f} +- {c['mean of baselines'].std():.3f}" if "mean of baselines" in c else ""))


def latex():
    """Rows of the table of the appendix (tab:rejilla), in the format of tab:datos: per kind of input, a row per
    function; in bold the highest of each row, within 0.001; a dagger on the flagged cells, which get no verdict."""
    titles = {0: "Gaussian, independent", 1: r"Gaussian, $\rho=0.7$", 2: "log-normal, independent", 3: r"log-normal, $\rho=0.7$"}

    def num(v, bold):
        v = 0.0 if abs(v) < 5e-4 else v                 # print -0.000 as 0.000
        t = f"{v:.3f}" if v > -10 else f"{v:.0f}"
        return rf"$\mathbf{{{t}}}$" if bold else f"${t}$"

    lines = []
    for ii in range(len(INPUTS)):
        lines.append(r"\multicolumn{7}{@{}l}{\emph{" + titles[ii] + r"}}\\")
        for fi, (fname, formula, _) in enumerate(FUNCTIONS):
            c = cell(fi, ii)
            mean = {m: float(c[m].mean()) for m in ORDER4}
            flagged = unstable(c)
            top = max(mean.values())
            cells = [num(mean[m], (not flagged) and mean[m] >= top - 0.001) for m in ORDER4]
            word = r"$\dagger$" if flagged else verdict(c)[0]
            lines.append(f"{fname} & {formula} & " + " & ".join(cells) + f" & {word} \\\\")
        if ii < len(INPUTS) - 1:
            lines.append(r"\addlinespace[2pt]")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("core", "ale", "ebm", "ebm14", "size", "baselines"), default="core")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--latex", action="store_true")
    a = ap.parse_args()
    if a.summary:
        summary()
    elif a.latex:
        latex()
    else:
        J = {"size": SIZE_CELLS, "baselines": SIZE_CELLS, "ebm14": EBM14_CELLS}.get(
            a.stage, [(fi, ii) for ii in range(len(INPUTS)) for fi in range(len(FUNCTIONS))])
        for n, (fi, ii) in enumerate(J):
            if n % a.workers == a.worker:
                run(fi, ii, a.stage)
