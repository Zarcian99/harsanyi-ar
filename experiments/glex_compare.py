"""
The decomposition that glex computes, truncated at order two, against the surrogate model.

glex (Hiabu, Meyer and Wright, 2023; R package, https://github.com/PlantedML/glex) decomposes a tree
ensemble exactly into components m_S(x_S), one per set S of variables,

    m_S = sum_{V subset of S} (-1)^{|S| - |V|} PD_V,        PD_V(x_V) = mean over the background rows z of f(x_V, z_-V),

so that f = sum_S m_S. Its truncation at order two, m_0 + sum_i m_i + sum_{i<j} m_ij, is a model of order two
of the base model, like the dividends alone, ALE, the EBM and the surrogate model. This script compares
their fidelity on the XGBoost models of the paper. glex runs in R, so there are three steps:

  1. python experiments/glex_compare.py --stage export
        writes to data/glex/ each XGBoost model (JSON, with the variables named x1, x2, ...), the rows the
        paper measures its fidelity on and its predictions on them: California and cancer (the models of
        ale2_fidelity.py, every test row) and the eight larger data sets (those of more_datasets.py, the
        first 2000 test rows), five seeds each, and cases.csv with the list. The rows are written in single
        precision, the precision in which XGBoost reads them, so that R and Python follow the same branches.
        Wine is left out: its XGBoost has trees of depth two and is its own decomposition of order two.
  2. Rscript experiments/glex_run.R
        runs glex on every exported model and writes results/glex/glex_fidelity.csv (see that script).
  3. python experiments/glex_compare.py --summary
        results/glex.txt: fidelity of the truncation of glex against the four explanations of the paper
        (their fidelities are read from results/shapley_agreement/ and results/more_datasets/).

Stage definition, a check that needs no R. Summing the formula above over the sets of at most two variables,

    sum_{|S| <= 2} m_S(x) = mean over z of [ sum_{i<j} f(x_ij, z) - (d - 2) sum_i f(x_i, z) + C(d - 1, 2) f(z) ],

where f(x_S, z) keeps the coordinates S of x and takes the rest from z: the truncation of glex is the mean,
over the background rows z, of the dividends alone with baseline z. This stage computes it from the
definition, with the exported rows as background (what glex does with weighting_method = "fastpd"):
  exact     at the first 200 rows (10 with more than 30 variables), with every exported row as background:
            --summary compares them, row by row, with what glex returned;
  preview   at every row, with a random sample of the rows as background (200 rows up to 16 variables, 100
            up to 30, 20 beyond): the fidelity to expect from glex, up to the error of the sample.

    python experiments/glex_compare.py --stage definition [--datasets california,bike] [--seeds 0] [--worker 0 --workers 2]

One file per case in results/glex/ (resumable).
"""
from __future__ import annotations
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import argparse
import csv
import time
import warnings
import numpy as np

warnings.simplefilter("ignore")
from common import load, Tee, SEEDS, RESULTS, ROOT, XGB, XGB_CALIFORNIA
import more_datasets as md
from ale2_fidelity import xgb_base
from harsanyi_ar.dividends import truncated_prediction

SMALL = ("california", "cancer")                 # the models of ale2_fidelity.py; every test row
DATASETS = SMALL + md.DATASETS                   # the eight larger data sets: models and rows of more_datasets.py
CASES = os.path.join(ROOT, "data", "glex")       # what the R script reads
OUT = os.path.join(RESULTS, "glex")              # what it writes, and the check by definition
FIELDS = ("case", "dataset", "seed", "task", "d", "rows", "max_depth", "trees", "model", "x", "pred")
MAX_ROWS = 400_000                               # rows per call to the model in the check by definition


def name_of(dataset, seed):
    return f"{dataset}_xgb_seed{seed}"


def load_case(dataset, seed):
    """The fitted XGBoost model of a case, the rows the paper measures its fidelity on, the baseline of the
    dividends, the task and the settings of the model."""
    if dataset in SMALL:
        sp = load(dataset)
        return xgb_base(sp, dataset, seed), sp.Zte, np.zeros(sp.d), sp.task, XGB[dataset]
    sp, _, b = md.load_more(dataset)
    return md.xgb_model(sp, seed), sp.Zte[:md.N_TEST], b, sp.task, XGB_CALIFORNIA


def output(m):
    """The explained output of the model: the prediction in regression, the logit in classification."""
    return lambda A: m.predict(np.asarray(A, np.float32), output_margin=True).astype(float)


def stored(dataset, seed):
    """Fidelity of the four explanations of the paper on this case, from the results of the paper
    (NaN where a result is missing: the EBM of superconductivity has one seed)."""
    if dataset in SMALL:
        folder, key = os.path.join(RESULTS, "shapley_agreement"), lambda z, k: float(z[k][0])
    else:
        folder, key = os.path.join(RESULTS, "more_datasets"), lambda z, k: float(z[k])
    vals = {}
    for stage, methods in (("core", ("dividends", "ALE", "surrogate")), ("ebm", ("EBM",))):
        path = os.path.join(folder, f"{stage}_{name_of(dataset, seed)}.npz")
        z = np.load(path) if os.path.exists(path) else None
        for meth in methods:
            vals[meth] = key(z, f"{meth}:fid") if z is not None else float("nan")
    return vals


# ------------------------------------------------------------------ export, for R
def export(dataset, seed):
    import xgboost as xgb
    name = name_of(dataset, seed)
    paths = {k: os.path.join(CASES, f"{name}{ext}") for k, ext in (("model", ".json"), ("pred", "_pred.csv"))}
    paths["x"] = os.path.join(CASES, f"{dataset}_rows.csv")          # the rows do not depend on the seed
    m, Zt, b, task, conf = load_case(dataset, seed)
    X = np.asarray(Zt, np.float32)
    names = [f"x{j + 1}" for j in range(X.shape[1])]
    f = output(m)
    pred = f(X)
    os.makedirs(CASES, exist_ok=True)
    booster = m.get_booster().copy()
    booster.feature_names = names
    booster.save_model(paths["model"])
    np.savetxt(paths["pred"], pred, fmt="%.9g", header="pred", comments="")
    rows = "\n".join([",".join(names)] + [",".join(f"{v:.9g}" for v in r) for r in X]) + "\n"
    if os.path.exists(paths["x"]):
        with open(paths["x"]) as fh:
            assert fh.read() == rows, f"{paths['x']}: the rows of {dataset} differ between seeds"
    else:
        with open(paths["x"], "w") as fh:
            fh.write(rows)
    # the files, read back: same rows in single precision, same model
    Xr = np.loadtxt(paths["x"], delimiter=",", skiprows=1, dtype=np.float64, ndmin=2)
    assert np.array_equal(Xr.astype(np.float32), X)
    again = xgb.Booster(model_file=paths["model"])
    err = float(np.max(np.abs(again.predict(xgb.DMatrix(Xr, feature_names=names), output_margin=True) - pred)))
    assert err < 1e-5, (name, err)
    # the model is the one behind the results of the paper: the fidelity of the dividends alone is the stored one
    fid = float(1 - np.mean((truncated_prediction(f, Zt, b) - pred) ** 2) / np.var(pred))
    ref = stored(dataset, seed)["dividends"]
    same = abs(fid - ref) < 1e-6
    print(f"export {name}: {len(X)} rows, d = {X.shape[1]}, {booster.num_boosted_rounds()} trees of depth {conf['max_depth']}; "
          f"dividends alone {fid:.6f}, stored {ref:.6f}" + ("" if same else "   <-- NOT the model of the stored results"), flush=True)
    return {"case": name, "dataset": dataset, "seed": seed, "task": task, "d": X.shape[1], "rows": len(X),
            "max_depth": conf["max_depth"], "trees": booster.num_boosted_rounds(),
            "model": os.path.basename(paths["model"]), "x": os.path.basename(paths["x"]), "pred": os.path.basename(paths["pred"])}, same


def export_all(datasets, seeds):
    rows, all_same = [], True
    for ds in datasets:
        for s in seeds:
            row, same = export(ds, s)
            rows.append(row)
            all_same &= same
    path = os.path.join(CASES, "cases.csv")
    old = []
    if os.path.exists(path):                                   # keep the cases exported before
        with open(path) as fh:
            old = [r for r in csv.DictReader(fh) if r["case"] not in {x["case"] for x in rows}]
    order = {name_of(ds, s): i for i, (ds, s) in enumerate((ds, s) for ds in DATASETS for s in SEEDS)}
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        w.writerows(sorted(old + rows, key=lambda r: order.get(r["case"], len(order))))
    print(f"{len(old) + len(rows)} cases in {path}" + ("" if all_same else "; some models are not those of the stored results (see above)"))


# ------------------------------------------------------------------ the truncation of glex, from its definition
def partial_dependence(f, X, Z, S):
    """PD_S at the rows X with background Z: the mean over z in Z of f(x_S, z_-S)."""
    out = np.empty(len(X))
    step = max(1, MAX_ROWS // len(Z))
    for a in range(0, len(X), step):
        A = np.repeat(Z[None, :, :], len(X[a:a + step]), axis=0)
        A[:, :, S] = X[a:a + step][:, None, S]
        out[a:a + step] = f(A.reshape(-1, Z.shape[1])).reshape(len(A), len(Z)).mean(axis=1)
    return out


def truncation_by_definition(f, X, Z):
    """Truncations at orders one and two of the decomposition of glex at the rows X, background Z."""
    d = X.shape[1]
    pd0 = float(np.mean(f(Z)))
    pd1 = np.array([partial_dependence(f, X, Z, [j]) for j in range(d)])
    t1 = pd0 + (pd1 - pd0).sum(axis=0)
    t2 = t1.copy()
    for i in range(d):
        for j in range(i + 1, d):
            t2 += partial_dependence(f, X, Z, [i, j]) - pd1[i] - pd1[j] + pd0
    return t1, t2


def sizes(d):
    """Rows of the exact check and background rows of the preview, by number of variables."""
    return (200, 200) if d <= 16 else (200, 100) if d <= 30 else (10, 20)


def definition(dataset, seed):
    path = os.path.join(OUT, f"definition_{name_of(dataset, seed)}.npz")
    if os.path.exists(path):
        return
    t0 = time.time()
    m, Zt, b, task, conf = load_case(dataset, seed)
    X = np.asarray(Zt, np.float32)
    f = output(m)
    pred = f(X)
    fid = lambda p, q: float(1 - np.mean((p - q) ** 2) / np.var(p))
    n_check, n_bg = sizes(X.shape[1])
    n_check = min(n_check, len(X))
    e1, e2 = truncation_by_definition(f, X[:n_check], X)
    bg = np.sort(np.random.RandomState(7000 + seed).choice(len(X), min(n_bg, len(X)), replace=False))
    p1, p2 = truncation_by_definition(f, X, X[bg])
    os.makedirs(OUT, exist_ok=True)
    np.savez(path, d=X.shape[1], rows=len(X), n_check=n_check, exact_order1=e1, exact_order2=e2, pred_check=pred[:n_check],
             background=bg, preview_order1=p1, preview_order2=p2, preview_fid1=fid(pred, p1), preview_fid2=fid(pred, p2),
             dividends_fid=fid(pred, truncated_prediction(f, Zt, b)), seconds=time.time() - t0)
    print(f"definition {name_of(dataset, seed)}: preview with {len(bg)} background rows: fidelity at order one {fid(pred, p1):.4f}, "
          f"at order two {fid(pred, p2):.4f} (dividends alone, one baseline: {fid(pred, truncated_prediction(f, Zt, b)):.4f}); "
          f"{time.time() - t0:.0f} s", flush=True)


# ------------------------------------------------------------------ summary
def read_glex():
    """results/glex/glex_fidelity.csv, written by glex_run.R: {(case, method): row}."""
    path = os.path.join(OUT, "glex_fidelity.csv")
    if not os.path.exists(path):
        return {}
    with open(path) as fh:
        return {(r["case"], r["method"]): r for r in csv.DictReader(fh)}


def summary():
    out = Tee("glex.txt")
    G = read_glex()
    methods = sorted({meth for _, meth in G}) or ["fastpd"]
    fmt = lambda v: "   -  " if not np.isfinite(v) else f"{v:6.3f}"
    out("Fidelity (R^2 to the XGBoost model, on the rows of the paper) of five models of order two of it: the")
    out("dividends alone, ALE, an EBM fitted to the predictions, the surrogate model and the decomposition of glex")
    out("truncated at order two. Mean over the seeds; 'vs' = the surrogate model against glex, paired by seed (rule")
    out("of the paper: tie if the 95% interval of the difference contains zero or the difference is below 0.001).")
    if not G:
        out("\nNo results of glex yet: run `Rscript experiments/glex_run.R` (see the README). Below, the stored")
        out("fidelities and, where the stage definition has run, the preview of glex from its definition.")
    for meth in methods:
        out(f"\nglex, weighting_method = {meth}" if G else "")
        out(f"{'data set':18s} {'d':>3s} {'seeds':>5s} {'dividends':>9s} {'ALE':>6s} {'EBM':>6s} {'surrogate':>9s} {'glex':>6s} {'vs':>7s}"
            f" {'glex, order 1':>13s} {'seconds':>8s}")
        for ds in DATASETS:
            ours = [stored(ds, s) for s in SEEDS]
            rows = [G.get((name_of(ds, s), meth)) for s in SEEDS]
            have = [i for i, r in enumerate(rows) if r is not None]
            g2 = np.array([float(rows[i]["fid2"]) for i in have])
            g1 = np.array([float(rows[i]["fid1"]) for i in have])
            sec = np.array([float(rows[i]["seconds"]) for i in have])
            mean = lambda k: float(np.nanmean([o[k] for o in ours])) if np.any(np.isfinite([o[k] for o in ours])) else float("nan")
            word = md._word([ours[i]["surrogate"] for i in have], g2) if len(have) >= 2 else "-"
            d = rows[have[0]]["d"] if have else "-"
            out(f"{ds:18s} {d:>3s} {len(have):5d} {fmt(mean('dividends')):>9s} {fmt(mean('ALE')):>6s} {fmt(mean('EBM')):>6s} "
                f"{fmt(mean('surrogate')):>9s} {fmt(g2.mean() if have else np.nan):>6s} {word:>7s} "
                f"{fmt(g1.mean() if have else np.nan):>13s} {(f'{sec.mean():8.1f}' if have else '       -')}")
    # the check by definition
    files = sorted(f for f in (os.listdir(OUT) if os.path.isdir(OUT) else []) if f.startswith("definition_"))
    if files:
        out("\nThe truncation of glex from its definition (stage definition). preview: fidelity with a random sample of")
        out("the rows as background. glex: what glex_run.R returned for the same case. largest difference: between")
        out("the truncation at order two of glex and the exact one by definition, at the first rows (rows files of R).")
        out(f"{'case':30s} {'background':>10s} {'preview, order 1':>16s} {'order 2':>8s}   " + "   ".join(f"{'glex ' + m:>22s} {'largest difference':>18s}" for m in methods))
        for fn in files:
            z = np.load(os.path.join(OUT, fn))
            case = fn[len("definition_"):-4]
            cells = []
            for meth in methods:
                r = G.get((case, meth))
                rows_path = os.path.join(OUT, f"rows_{case}_{meth}.csv")
                diff = "-"
                if os.path.exists(rows_path):
                    R = np.loadtxt(rows_path, delimiter=",", skiprows=1, ndmin=2)        # pred, order1, order2
                    n = int(z["n_check"])
                    if len(R) >= n and np.allclose(R[:n, 0], z["pred_check"], atol=1e-4):
                        diff = f"{np.max(np.abs(R[:n, 2] - z['exact_order2'])):.2e}"
                    else:
                        diff = "other rows"
                cells.append(f"{(format(float(r['fid2']), '.4f') if r else '-'):>22s} {diff:>18s}")
            out(f"{case:30s} {len(z['background']):10d} {float(z['preview_fid1']):16.4f} {float(z['preview_fid2']):8.4f}   " + "   ".join(cells))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("export", "definition"), default="export")
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--seeds", default=None, help="default: every seed for export, seed 0 for definition")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    datasets = a.datasets.split(",")
    if a.summary:
        summary()
    elif a.stage == "export":
        export_all(datasets, [int(s) for s in a.seeds.split(",")] if a.seeds else list(SEEDS))
    else:
        J = [(ds, int(s)) for ds in datasets for s in (a.seeds.split(",") if a.seeds else ["0"])]
        for i, (ds, s) in enumerate(J):
            if i % a.workers == a.worker:
                definition(ds, s)
