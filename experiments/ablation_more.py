"""
The ablation of section "Practical effect of the optional design choices" on every data set of the
paper: shrinkage of the cell increments on or off, and the number of bins per variable, given by the
Terrell-Scott rule or fixed in advance.

Data sets: California, cancer and Wine (common.load), and the eight larger ones of more_datasets.py
(load_more: categorical variables coded in the order of their mean response, baseline at the mode).
Base models: XGBoost and the softplus network of each script, five seeds. On Wine one surrogate model
is fitted to each class logit and the fidelity is their mean.
Fitting samples: n_fit rows of the training set drawn with the seed, n_fit in N_FITS; on California,
cancer and Wine also the whole training set (16 512, 455 and 142 rows). Sizes above the training set
are left out.
Settings, at every n_fit (order two, intercept on):
  rule        bins by the rule ceil((2 n_fit)^(1/3)), no shrinkage (the default of the paper);
  shrinkage   bins by the rule, Fay-Herriot shrinkage of the increments;
  K = 5, 10, 20, 40   fixed bins per variable, no shrinkage.
Fidelity: R^2 to the base model on the test set (the first N_TEST rows on the larger data sets).
Empty: share of the cells of the grids of the pairs without fitting points.

Summary (--summary, results/ablation_more.txt): the table of every data set and model, and for each of
them over the fitting sizes: the change in fidelity with shrinkage (on minus off), and the loss of the
rule and of each fixed K against the best fixed K of that size. A loss is comparable across data sets
with different numbers of rows, which a fixed K is not.

Cost, one thread: California, cancer and Wine take about half an hour in all, the seven larger data sets
with up to 26 variables about seven hours, and superconductivity (81 variables) about fifteen more, an
hour and a half a case. The cases are independent: run them in parallel with --worker i --workers N in N
terminals. Each case writes one file to results/ablation_more/
and is skipped if the file exists, so a run can be stopped and resumed.
    python experiments/ablation_more.py --worker 0 --workers 4      # and 1, 2, 3 in other terminals
    python experiments/ablation_more.py --datasets superconductivity --seeds 0
    python experiments/ablation_more.py --summary
    python experiments/ablation_more.py --latex          # rows of tab:ablacion_shrink and tab:ablacion_bins
                                                         # (California) and of the table of the appendix
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import itertools
import time
import warnings

import numpy as np

warnings.simplefilter("ignore")

from common import load, fit_subsample, mean_std, Tee, TAU2, SEEDS, RESULTS
from harsanyi_ar import HarsanyiARSurrogate
from harsanyi_ar.ale import quantile_edges, cell_index, terrell_scott_bins
from ale2_fidelity import outputs
from more_datasets import load_more, base_model, DATASETS as MORE, N_TEST

OUT = os.path.join(RESULTS, "ablation_more")
SMALL = ("california", "cancer", "wine")
DATASETS = SMALL + MORE
MODELS = ("xgb", "net")
N_FITS = (200, 500, 1000, 4000)
K_FIXED = (5, 10, 20, 40)
SETTINGS = ("rule", "shrinkage") + tuple(f"K={K}" for K in K_FIXED)


def empty_fraction(Xfit, n_bins):
    """Share of empty cells over the grids of the pairs."""
    d = Xfit.shape[1]
    edges = [quantile_edges(Xfit[:, j], n_bins) for j in range(d)]
    idx = [cell_index(Xfit[:, j], edges[j]) for j in range(d)]
    fr = []
    for i, j in itertools.combinations(range(d), 2):
        bi, bj = edges[i].size - 1, edges[j].size - 1
        cnt = np.bincount(idx[i] * bj + idx[j], minlength=bi * bj)
        fr.append((cnt == 0).mean())
    return float(np.mean(fr))


def case(dataset, which, seed):
    """Training rows, test rows, baseline and explained outputs of one base model."""
    if dataset in SMALL:
        sp = load(dataset)
        return sp, sp.Zte, np.zeros(sp.d), outputs(sp, dataset, which, seed)
    sp, cat_idx, b = load_more(dataset)
    return sp, sp.Zte[:N_TEST], b, [base_model(sp, cat_idx, which, seed)]


def sizes(dataset, n_train):
    n = [m for m in N_FITS if m < n_train]
    if dataset in SMALL:
        n.append(n_train)
    return n


def name_of(job):
    return f"{job[0]}_{job[1]}_seed{job[2]}"


def run(job):
    path = os.path.join(OUT, f"{name_of(job)}.npz")
    if os.path.exists(path):
        return
    dataset, which, seed = job
    t0 = time.time()
    sp, Zt, b, fs = case(dataset, which, seed)
    rec = {"d": sp.d, "n_train": len(sp.Ztr), "n_test": len(Zt)}
    for n_fit in sizes(dataset, len(sp.Ztr)):
        Xfit = sp.Ztr[fit_subsample(len(sp.Ztr), n_fit, seed)] if n_fit < len(sp.Ztr) else sp.Ztr
        rule = terrell_scott_bins(len(Xfit))
        for setting in SETTINGS:
            n_bins = int(setting[2:]) if setting.startswith("K=") else None
            fid = []
            for f in fs:
                sur = HarsanyiARSurrogate(f, b, n_bins, TAU2, setting == "shrinkage").fit(Xfit)
                fid.append(sur.fidelity(Zt))
            rec[f"{n_fit}:{setting}:fid"] = float(np.mean(fid))
            rec[f"{n_fit}:{setting}:K"] = rule if n_bins is None else n_bins
            rec[f"{n_fit}:{setting}:empty"] = empty_fraction(Xfit, rule if n_bins is None else n_bins)
    rec["seconds"] = time.time() - t0
    os.makedirs(OUT, exist_ok=True)
    np.savez(path, **rec)
    print(f"{name_of(job)}: {rec['seconds']:.0f} s", flush=True)


def jobs(datasets, seeds, models):
    return [(ds, w, s) for ds in datasets for s in seeds for w in models]


def collect():
    """{(dataset, model): {n_fit: {setting: [fidelity per seed]}}} and the bins and empty shares."""
    res, extra = {}, {}
    for ds, w, s in jobs(DATASETS, SEEDS, MODELS):
        path = os.path.join(OUT, f"{name_of((ds, w, s))}.npz")
        if not os.path.exists(path):
            continue
        z = np.load(path)
        for key in z.files:
            if key.count(":") != 2:
                continue
            n, setting, what = key.split(":")
            if what == "fid":
                res.setdefault((ds, w), {}).setdefault(int(n), {}).setdefault(setting, []).append(float(z[key]))
            else:
                extra.setdefault((ds, w, int(n), setting, what), []).append(float(z[key]))
    return res, extra


def losses(table):
    """Per fitting size: shrinkage minus rule, and the loss of the rule and of each fixed K against the
    best fixed K (means over the seeds)."""
    out = []
    for n, row in sorted(table.items()):
        m = {k: float(np.mean(v)) for k, v in row.items()}
        best = max(m[f"K={K}"] for K in K_FIXED)
        out.append((n, m["shrinkage"] - m["rule"], best - m["rule"], {K: best - m[f"K={K}"] for K in K_FIXED}))
    return out


def summary():
    res, extra = collect()
    out = Tee("ablation_more.txt")
    out("Shrinkage and number of bins on every data set; five seeds; fidelity on the test set (mean +- sd);")
    out("empty = share of the cells of the grids of the pairs without fitting points.")
    for (ds, w), table in res.items():
        out(f"\n== {ds}, {'XGBoost' if w == 'xgb' else 'network (softplus)'} ==")
        for n, row in sorted(table.items()):
            for setting in SETTINGS:
                if setting not in row:
                    continue
                K = int(np.mean(extra[(ds, w, n, setting, "K")]))
                e = float(np.mean(extra[(ds, w, n, setting, "empty")]))
                out(f"  n_fit={n:6d}  {setting:10s} K={K:3d}  fidelity = {mean_std(row[setting])}   empty = {e:.2f}"
                    f"   (seeds: {len(row[setting])})")
    out("\nOver the fitting sizes of each data set and model (means over the seeds):")
    out("  shrinkage: fidelity with shrinkage minus without, min to max;")
    out("  loss: fidelity of the best fixed K of each size minus that of the rule or of each fixed K, max.")
    head = "  ".join(f"K={K:<3d}" for K in K_FIXED)
    out(f"{'data set':18s} {'model':8s} {'shrinkage':>17s}   {'rule':>6s}  {head}")
    for (ds, w), table in res.items():
        L = losses({n: r for n, r in table.items() if all(s in r for s in SETTINGS)})
        if not L:
            continue
        sh = [x[1] for x in L]
        lk = "  ".join(f"{max(x[3][K] for x in L):5.3f}" for K in K_FIXED)
        out(f"{ds:18s} {w:8s} {min(sh):+.3f} to {max(sh):+.3f}   {max(x[2] for x in L):6.3f}  {lk}")


NAMES = {"california": "California", "cancer": "cancer", "wine": "Wine", "bike": "Bike Sharing", "adult": "Adult",
         "bank": "Bank Marketing", "house_16H": r"house\_16H", "cpu_act": r"cpu\_act", "credit": "Credit Default",
         "pol": "pol", "superconductivity": "Superconductivity"}


def printed(values):
    """Mean and standard deviation as the tables print them, to three decimals."""
    v = np.asarray(values, float)
    return float(f"{v.mean():.3f}"), float(f"{v.std():.3f}")


def cell(values, bold):
    m, sd = printed(values)
    body = rf"{m:.3f} \pm {sd:.3f}"
    return rf"$\mathbf{{{body}}}$" if bold else f"${body}$"


def rows_tex(n):
    r"""4000 -> $4000$, 16512 -> $16\,512$."""
    return f"${n}$" if n < 10_000 else f"${n:,}$".replace(",", r"\,")


def shrink_rows(res, extra, dataset="california"):
    """Rows of tab:ablacion_shrink: in bold, the higher of the two printed means of each model, when they differ."""
    lines = []
    for n in sorted(res[(dataset, MODELS[0])]):
        K = int(np.mean(extra[(dataset, MODELS[0], n, "rule", "K")]))
        cells = []
        for w in MODELS:
            on, off = res[(dataset, w)][n]["shrinkage"], res[(dataset, w)][n]["rule"]
            m_on, m_off = printed(on)[0], printed(off)[0]
            cells += [cell(on, m_on > m_off), cell(off, m_off > m_on)]
        lines.append(f"{rows_tex(n):9s} & ${K}$ & " + " & ".join(cells) + r" \\")
    return lines


def bins_rows(res, extra, dataset="california"):
    """Rows of tab:ablacion_bins: in bold, the highest printed mean of each row and the means that fall below
    it by at most their own printed standard deviation."""
    lines = []
    for w in MODELS:
        if lines:
            lines.append(r"\addlinespace[2pt]")
        lines.append(r"\multicolumn{6}{l}{\emph{%s}}\\" % ("XGBoost" if w == "xgb" else "network"))
        for n in sorted(res[(dataset, w)]):
            row = res[(dataset, w)][n]
            cols = [row[f"K={K}"] for K in K_FIXED] + [row["rule"]]
            shown = [printed(c) for c in cols]
            top = max(m for m, _ in shown)
            cells = [cell(c, top - m <= sd + 1e-9) for c, (m, sd) in zip(cols, shown)]
            K = int(np.mean(extra[(dataset, w, n, "rule", "K")]))
            lines.append(f"{rows_tex(n):9s} & " + " & ".join(cells) + rf" ($K={K}$) \\")
    return lines


def signed(x):
    t = f"{x:+.3f}"
    return "0.000" if t[1:] == "0.000" else t


def unsigned(x):
    t = f"{x:.3f}"
    return "0.000" if t == "-0.000" else t


def overall_row(ds, w, shrink_low, shrink_high, loss_rule, loss_fixed, first=True):
    """One row of the table of the appendix: the range of the change with shrinkage, and the largest loss of
    the rule and of each fixed K, the smallest of the row in bold."""
    low, high = signed(shrink_low), signed(shrink_high)
    change = f"${low}$" if low == high else f"${low}$ to ${high}$"
    loss = [unsigned(loss_rule)] + [unsigned(loss_fixed[K]) for K in K_FIXED]
    best = min(float(x) for x in loss)
    cells = [rf"$\mathbf{{{x}}}$" if float(x) == best else f"${x}$" for x in loss]
    name = NAMES[ds] if first else ""
    return f"{name} & {'XGBoost' if w == 'xgb' else 'network'} & {change} & " + " & ".join(cells) + r" \\"


def overall_rows(res):
    lines, seen = [], set()
    for (ds, w), table in res.items():
        L = losses({n: r for n, r in table.items() if all(s in r for s in SETTINGS)})
        if not L:
            continue
        if seen and ds not in seen:
            lines.append(r"\addlinespace[2pt]")
        sh = [x[1] for x in L]
        lines.append(overall_row(ds, w, min(sh), max(sh), max(x[2] for x in L),
                                 {K: max(x[3][K] for x in L) for K in K_FIXED}, first=ds not in seen))
        seen.add(ds)
    return lines


def latex():
    res, extra = collect()
    tables = [("tab:ablacion_todos", overall_rows(res))]
    if all(("california", w) in res for w in MODELS):
        tables[:0] = [("tab:ablacion_shrink", shrink_rows(res, extra)), ("tab:ablacion_bins", bins_rows(res, extra))]
    for title, lines in tables:
        print(f"% {title}")
        print("\n".join(lines) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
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
        seeds = tuple(int(s) for s in a.seeds.split(","))
        J = jobs(a.datasets.split(","), seeds, a.models.split(","))
        for i, jb in enumerate(J):
            if i % a.workers == a.worker:
                run(jb)
