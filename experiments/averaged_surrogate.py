"""
A weighted mean of several surrogate models, with different baselines and grids, read at one baseline.

In the population the surrogate model does not depend on its baseline or on its grid (Proposition
"objetivo"). In a sample it does. M surrogate models are fitted on the same fitting sample, the m-th with a
fitting row drawn at random as its baseline and with the quantile grids of its numerical variables shifted by
m / M of a bin, and their predictions are averaged with the weights that leave the smallest squared error on
the fitting sample (harsanyi_ar/averaged.py, convex_weights). The weighted mean is a sum of functions of at most
two variables, so its Harsanyi dividends at the default baseline decompose it exactly into components that
vanish when one of their variables is at that baseline. Compared, on the cases of baseline_rule.py and with M = 10:

  one model   the surrogate model with the default baseline and the plain grid
  grids       M models with the default baseline, each with its grid
  baselines   M models with the M rows as baselines and the plain grid
  both        M models, each with its row and its grid: the averaged surrogate model.

Fidelity is the R^2 to the model on the test rows (the mean over the outputs on Wine), five seeds. Each of the
three is also given with equal weights, the plain mean of its M models ("plain"). For "both", on up to 200
test rows: the largest difference between the prediction and the sum of the components, the largest component
of a variable placed at the baseline, and the evaluations of the model.

--stage more: "one model" and "both" on the models of the larger data sets of more_datasets.py (first 2000
test rows, with the grids of the categorical variables not shifted). The ten models of "both" are those of
more_datasets.py (averaged_parts), fitted once per case and kept in the cache. At d = 81 the ten fits take
about an hour per model and seed on one thread, so superconductivity is left out of the stage and run apart,
with seed 0. With --variants the stage adds "grids" and "baselines", which tab:promedio gives for the five
networks of baseline_rule.py.

"both" is the averaged surrogate model of the tables of the paper: more_datasets.py and synthetic_grid.py read it for
tab:datos and tab:rejilla, and the summary gives it for the six models of tab:ale2.

One file per case and seed in results/averaged_surrogate/ (resumable):
    python experiments/averaged_surrogate.py [--worker 0 --workers 2] [--only california_gelu] [--seeds 0]
    python experiments/averaged_surrogate.py --stage more [--worker 0 --workers 2] [--only pol_net,pol_xgb]
    python experiments/averaged_surrogate.py --stage more --variants --only bike_net,bank_net,house_16H_net,credit_net,pol_net
    python experiments/averaged_surrogate.py --stage more --only superconductivity_xgb,superconductivity_net --seeds 0
    python experiments/averaged_surrogate.py --summary       # results/averaged_surrogate.txt
    python experiments/averaged_surrogate.py --latex         # the rows of tab:promedio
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
from common import Tee, TAU2, SEEDS, RESULTS
from harsanyi_ar import HarsanyiARSurrogate
from harsanyi_ar.averaged import AveragedSurrogate
import baseline_rule as br

OUT = os.path.join(RESULTS, "averaged_surrogate")
M = 10                   # models averaged
N_CHECK = 200            # test rows on which the components are computed


def r2(y, p):
    return float(1 - np.mean((y - p) ** 2) / np.var(y))


def larger_cases():
    """The sixteen models of the eight larger data sets of more_datasets.py."""
    import more_datasets as md
    return tuple(f"{ds}_{w}" for ds in md.DATASETS for w in md.MODELS)


VARIANTS = ("both", "grids", "baselines")


def run(case, seed, variants=True):
    """Computes what the file of the case and seed lacks: "one model" and "both", and "grids" and "baselines"
    if asked. Per variant: the fidelity of the weighted mean, of the plain mean and of each model, and the weights."""
    path = os.path.join(OUT, f"{case}_seed{seed}.npz")
    rec = dict(np.load(path)) if os.path.exists(path) else {}
    todo = [name for name in (VARIANTS if variants else ("both",)) if f"{name}:weights" not in rec]
    if not todo:
        return
    t0 = time.time()
    larger = case not in br.PAPER
    fitted = {}                                              # variant -> (weights, predictions), per output
    if larger and "both" in todo:                            # the ten models of more_datasets.py, fitted once per case
        import more_datasets as md
        A = md.averaged_parts((*case.rsplit("_", 1), seed))
        fitted["both"], fz = ([A["weights"]], [A["predictions"]]), [A["model"]]
        rec["both:seconds"] = float(A["seconds"])
        for key in ("gap", "zero", "rows_components"):
            rec.pop(key, None)
        if "gap" in A:
            rec["gap"] = float(A["gap"])
    if "one:fid" not in rec or not larger or todo != ["both"]:
        fs0, Xfit, Zt, _, b0, cat_idx = br.load_case(case, seed)
        fs = [br.Counted(f) for f in fs0]
        fz = [f(Zt) for f in fs0]
        rows = np.random.RandomState(1000 + seed).permutation(len(Xfit))[:M]   # the rows of baseline_rule.py
        if "one:fid" not in rec:
            rec.update({"d": Xfit.shape[1], "n_fit": len(Xfit), "n_test": len(Zt), "outputs": len(fs), "rows": rows})
            rec["one:fid"] = float(np.mean([r2(y, HarsanyiARSurrogate(f, b0, None, TAU2).fit(Xfit).predict(Zt)) for f, y in zip(fs, fz)]))
        shifts = np.arange(M) / M
        settings = {"both": (Xfit[rows], shifts), "grids": (np.tile(b0, (M, 1)), shifts), "baselines": (Xfit[rows], np.zeros(M))}
        for name in todo:
            if name in fitted:
                continue
            t = time.time()
            avgs = [AveragedSurrogate(f, b0, *settings[name], cat_idx, n_bins=None, tau2_method=TAU2).fit(Xfit) for f in fs]
            fitted[name] = ([a.weights for a in avgs], [np.array([m.predict(Zt) for m in a.models]) for a in avgs])
            rec[f"{name}:seconds"] = time.time() - t
            if name == "both":
                X = Zt[:N_CHECK]
                Xb = X.copy(); Xb[:, 0] = b0[0]                                       # the first variable at the baseline
                gap = zero = 0.0
                for a, f, y in zip(avgs, fs, fz):
                    before = f.rows
                    v, c1, c2, pairs = a.components(X)
                    rec["rows_components"] = (f.rows - before) / (len(X) * int(np.sum(a.weights > 0)))   # per row and model
                    gap = max(gap, float(np.max(np.abs(v + c1.sum(axis=1) + c2.sum(axis=1) - a.predict(X))) / np.std(y)))
                    _, z1, z2, pairs = a.components(Xb)
                    with0 = [p for p, pair in enumerate(pairs) if 0 in pair]
                    zero = max(zero, float(max(np.max(np.abs(z1[:, 0])), np.max(np.abs(z2[:, with0])))) / np.std(y))
                rec["gap"], rec["zero"] = gap, zero
    fid = lambda P: float(np.mean([r2(y, p) for y, p in zip(fz, P)]))
    for name, (W, P) in fitted.items():                      # W: (outputs, M); P: (outputs, M, test rows)
        rec[f"{name}:fid"] = fid([w @ p for w, p in zip(W, P)])
        rec[f"{name}:plain"] = fid([p.mean(axis=0) for p in P])
        rec[f"{name}:each"] = np.array([fid([p[m] for p in P]) for m in range(M)])     # each model alone
        rec[f"{name}:weights"] = np.array(W)
    rec["seconds"] = float(rec.get("seconds", 0.0)) + time.time() - t0
    os.makedirs(OUT, exist_ok=True)
    np.savez(path, **rec)
    print(f"{case} seed {seed}: one {float(rec['one:fid']):.4f}  " + "  ".join(
        f"{name} {float(rec[f'{name}:fid']):.4f} (plain {float(rec[f'{name}:plain']):.4f})" for name in VARIANTS if f"{name}:weights" in rec)
        + f"  ({time.time() - t0:.0f} s)", flush=True)


# ------------------------------------------------------------------ summary
def read(case):
    """{key: array over the seeds present} for a case, only from the files that hold the weights. From the
    files of baseline_rule.py, where the case is there: the fidelity of one model and of the plain mean over
    the same ten baselines with one grid, to compare. Elsewhere the fidelity of one model is that of
    more_datasets.py (stage core)."""
    recs = []
    for s in SEEDS:
        path, other = os.path.join(OUT, f"{case}_seed{s}.npz"), os.path.join(br.OUT, f"{case}_seed{s}.npz")
        core = os.path.join(RESULTS, "more_datasets", f"core_{case}_seed{s}.npz")
        if os.path.exists(path):
            r = dict(np.load(path))
            if "both:weights" not in r:
                continue
            if os.path.exists(other):
                o = np.load(other)
                r["stored:plain"], r["stored:fid"] = float(o[f"avg{M}:fid"]), float(o["mean:fid"])
            elif os.path.exists(core):
                r["stored:fid"] = float(np.load(core)["surrogate:fid"])
            recs.append(r)
    if not recs:
        return None
    single = ("gap", "zero", "rows_components", "n_test", "both:seconds")
    keys = {k for r in recs for k in r if k.endswith((":fid", ":plain")) or k in single}
    R = {k: np.array([r[k] for r in recs if k in r]) for k in keys} | {
        "each": np.concatenate([r["both:each"] for r in recs]), "seeds": len(recs),
        "weights": np.concatenate([r["both:weights"] for r in recs])}        # (seeds x outputs, M)
    for name in ("grids", "baselines"):
        if all(f"{name}:weights" in r for r in recs):
            R[f"{name}:each"] = np.array([r[f"{name}:each"] for r in recs])  # (seeds, M)
            R[f"{name}:weights"] = np.concatenate([r[f"{name}:weights"] for r in recs])
    return R


def cases_done():
    names = sorted({f[:f.rindex("_seed")] for f in (os.listdir(OUT) if os.path.isdir(OUT) else []) if f.endswith(".npz")})
    order = list(br.PAPER) + list(larger_cases())
    return sorted(names, key=lambda c: (order.index(c) if c in order else len(order), c))


TABLE_ALE2 = (("california", "xgb", "california_xgb"), ("california", "net", "california_softplus"), ("cancer", "xgb", "cancer_xgb"),
              ("cancer", "net", "cancer_net"), ("wine", "xgb", "wine_xgb"), ("wine", "net", "wine_net"))


def table_ale2(out):
    """The averaged surrogate model on the six models of tab:ale2, against the most faithful of the dividends alone,
    ALE and the two projected indices, whose fidelities by seed are read from results/projected_indices.txt."""
    import re
    from more_datasets import _word
    path = os.path.join(RESULTS, "projected_indices.txt")
    if not os.path.exists(path):
        return
    text = open(path).read()
    out("\nThe six models of tab:ale2: the averaged surrogate model ('both') against the most faithful of the dividends alone,")
    out("ALE, Shapley-Taylor projected and Faith-Shap projected (projected_indices.txt, four decimals per seed), paired by seed.")
    out(f"{'case':22s} {'best of the four':>18s} {'surrogate':>10s} {'vs best':>8s} {'averaged':>16s} {'vs best':>8s} {'vs surrogate':>13s}")
    for ds, w, case in TABLE_ALE2:
        rows = re.findall(rf"{ds} {w} seed (\d): div ([-\d.]+)  ale ([-\d.]+)  st ([-\d.]+)  fs ([-\d.]+)  sur ([-\d.]+)", text)
        R = read(case)
        if R is None or len(rows) != len(SEEDS) or R["seeds"] != len(SEEDS):
            continue
        V = {k: np.array([float(r[i]) for r in rows]) for i, k in enumerate(("div", "ale", "st", "fs"), start=1)}
        best = max(V, key=lambda k: V[k].mean())
        out(f"{case:22s} {best + f' {V[best].mean():.3f}':>18s} {R['one:fid'].mean():10.3f} {_word(R['one:fid'], V[best]):>8s} "
            f"{R['both:fid'].mean():8.3f} +- {R['both:fid'].std():.3f} {_word(R['both:fid'], V[best]):>8s} {_word(R['both:fid'], R['one:fid']):>13s}")


def summary():
    from more_datasets import _word
    out = Tee("averaged_surrogate.txt")
    cases = [(case, read(case)) for case in cases_done()]
    cases = [(case, R) for case, R in cases if R is not None]
    has = lambda R, k: k in R and len(R[k]) == R["seeds"]
    out(f"Fidelity of the averaged surrogate model: a weighted mean of M = {M} surrogate models, with the weights that leave")
    out("the smallest squared error on the fitting sample (R^2 to the model on the test rows, mean over the seeds).")
    out("one: one model, default baseline and plain grid. grids: the default baseline and M shifted grids.")
    out("baselines: M fitting rows as baselines and the plain grid. both: each model its row and its grid.")
    out("vs: against one model, paired by seed, as in the tables of the paper.")
    out(f"\n{'case':22s} {'seeds':>5s} {'one':>7s} {'grids':>7s} {'vs':>7s} {'baselines':>10s} {'vs':>7s} {'both':>7s} {'vs':>7s} {'both vs baselines':>18s}")
    for case, R in cases:
        g = (f"{R['grids:fid'].mean():7.3f} {_word(R['grids:fid'], R['one:fid']):>7s}" if has(R, "grids:fid") else f"{'':7s} {'':7s}")
        b = (f"{R['baselines:fid'].mean():10.3f} {_word(R['baselines:fid'], R['one:fid']):>7s}" if has(R, "baselines:fid")
             else f"{'':10s} {'':7s}")
        out(f"{case:22s} {R['seeds']:5d} {R['one:fid'].mean():7.3f} {g} {b} "
            f"{R['both:fid'].mean():7.3f} {_word(R['both:fid'], R['one:fid']):>7s} "
            + (f"{_word(R['both:fid'], R['baselines:fid']):>18s}" if has(R, "baselines:fid") else ""))
    out("\nWith equal weights, the plain mean of the same M models, and the weighted mean of 'both' against it (paired by seed,")
    out("or the difference of the means with one seed).")
    out(f"{'case':22s} {'grids':>7s} {'baselines':>10s} {'both':>7s} {'weights vs plain':>17s} {'difference':>11s}")
    for case, R in cases:
        g = f"{R['grids:plain'].mean():7.3f}" if has(R, "grids:plain") else f"{'':7s}"
        b = f"{R['baselines:plain'].mean():10.3f}" if has(R, "baselines:plain") else f"{'':10s}"
        diff = float(np.mean(R["both:fid"] - R["both:plain"]))
        word = (_word(R["both:fid"], R["both:plain"]) if R["seeds"] > 1
                else "tie" if abs(diff) < 0.001 else "better" if diff > 0 else "worse")
        out(f"{case:22s} {g} {b} {R['both:plain'].mean():7.3f} {word:>17s} {diff:+11.4f}")
    table_ale2(out)
    out("\nChecks. stored: largest difference between the fidelity of one model here and in baseline_rule.py (in")
    out("more_datasets.py for the cases that are not there). plain: largest difference between the plain mean of")
    out("'baselines' and the mean of the same ten baselines in baseline_rule.py. gap: largest")
    out(f"|prediction - sum of the components| on up to {N_CHECK} test rows, in standard deviations of the model (on the larger")
    out("data sets: for each of the M models, at the test points of the exact Shapley values). zero: largest component of a")
    out("variable placed at the baseline, same units. evaluations: of the model per row and per model with a weight above")
    out("zero to obtain the components, d + 3 C(d, 2) plus those at the baseline. The prediction alone takes 1 + d + C(d, 2).")
    out("used: models of 'both' with a weight above zero (median over the seeds and outputs, smallest and largest).")
    out("each: fidelity of each of the M models of 'both' alone. seconds: M fits and the predictions, one thread.")
    out(f"\n{'case':22s} {'stored':>8s} {'plain':>8s} {'gap':>8s} {'zero':>8s} {'evaluations':>12s} {'used':>5s} {'min':>4s} {'max':>4s} "
        f"{'each: median':>13s} {'min':>7s} {'max':>7s} {'seconds':>8s}")
    num = lambda R, k, f: f(R[k]) if k in R and len(R[k]) else None
    cell = lambda x, fmt, width: f"{x:{fmt}}" if x is not None else f"{'':{width}s}"
    for case, R in cases:
        stored = float(np.max(np.abs(R["one:fid"] - R["stored:fid"]))) if "stored:fid" in R else None
        plain = (float(np.max(np.abs(R["baselines:plain"] - R["stored:plain"])))
                 if "stored:plain" in R and has(R, "baselines:plain") else None)
        used = (R["weights"] > 0).sum(axis=1)
        out(f"{case:22s} {cell(stored, '8.1e', 8)} {cell(plain, '8.1e', 8)} {cell(num(R, 'gap', np.max), '8.1e', 8)} "
            f"{cell(num(R, 'zero', np.max), '8.1e', 8)} {cell(num(R, 'rows_components', np.mean), '12.0f', 12)} "
            f"{np.median(used):5.0f} {used.min():4d} {used.max():4d} "
            f"{np.median(R['each']):13.3f} {R['each'].min():7.3f} {R['each'].max():7.3f} {R['both:seconds'].mean():8.0f}")
    for name, what in (("grids", "the default baseline and the grid moved by m / M of a bin"),
                       ("baselines", "the plain grid and the m-th of the ten rows as baseline")):
        out(f"\nEach model of '{name}' alone, {what}: fidelity (mean over the seeds) and, below it, its mean weight.")
        out(f"{'case':22s} " + " ".join(f"{m / M:6.1f}" if name == "grids" else f"{m + 1:6d}" for m in range(M)))
        for case, R in cases:
            if f"{name}:each" in R:
                out(f"{case:22s} " + " ".join(f"{v:6.3f}" for v in R[f"{name}:each"].mean(axis=0)))
                out(f"{'':22s} " + " ".join(f"{v:6.2f}" for v in R[f"{name}:weights"].mean(axis=0)))


def latex():
    """Rows of tab:promedio: one model and the averaged surrogate model over grids, over baselines and over both."""
    def cells(values):
        shown = [None if x is None else float("%.3f" % x) for x in values]
        top = max(x for x in shown if x is not None)
        return ["---" if x is None else (r"$\mathbf{%.3f}$" if top - x <= 0.001 + 1e-9 else "$%.3f$") % x for x in shown]

    lines, block = [], None
    for case in cases_done():
        R = read(case)
        if R is None or R["seeds"] < len(SEEDS) or case not in br.PAPER + br.MORE:
            continue
        title = ("California, network" if case.startswith("california_") and case != "california_xgb"
                 else "Larger data sets, network" if case in br.MORE else "Other models")
        if title != block:
            lines += ([r"\addlinespace[2pt]"] if block else []) + [r"\multicolumn{5}{@{}l}{\emph{%s}}\\" % title]
            block = title
        values = [R[k].mean() if k in R and len(R[k]) == len(SEEDS) else None
                  for k in ("one:fid", "grids:fid", "baselines:fid", "both:fid")]
        lines.append(f"{br.LABELS[case]} & " + " & ".join(cells(values)) + r" \\")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("paper", "more"), default="paper")
    ap.add_argument("--only", default="", help="comma-separated cases, e.g. california_gelu or pol_net")
    ap.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--variants", action="store_true", help="with --stage more: 'grids' and 'baselines' too")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--latex", action="store_true")
    a = ap.parse_args()
    if a.summary:
        summary()
    elif a.latex:
        latex()
    else:
        cases = list(br.PAPER) if a.stage == "paper" else [c for c in larger_cases() if not c.startswith("superconductivity")]
        if a.only:
            cases = a.only.split(",")
        J = [(c, int(s)) for s in a.seeds.split(",") for c in cases]
        for i, (c, s) in enumerate(J):
            if i % a.workers == a.worker:
                run(c, s, variants=c in br.PAPER or a.variants)
