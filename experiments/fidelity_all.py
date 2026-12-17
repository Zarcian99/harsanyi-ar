"""
Fidelity of every model of order two on the six cases of tab:ale2, from the stored results:
  dividends, ALE, Shapley-Taylor and Faith-Shap projected, surrogate   projected_indices.py
  averaged surrogate model (M = 10)                                      averaged_surrogate.py
  EBM and XGBoost of depth two fitted to the predictions                 shapley_agreement.py, stages ebm and xgb2
  glex truncated at order two, XGBoost only                              glex_run.R (results/glex/glex_fidelity.csv)
Same models, seeds and test set in all of them (checked on the surrogate model). On Wine the trees of
XGBoost have depth two, so the decomposition of glex has no part above order two and its truncation is
the model itself (fidelity 1, not run).
For the surrogate model and for the averaged surrogate model, the comparison with the best of the others
(the averaged model is left out of the comparison of the surrogate model and the other way round), paired
by seed with the rule of the paper: tie if the 95% t interval of the difference contains zero or the
difference is below 0.001.

    python experiments/fidelity_all.py            # results/fidelity_all.txt
    python experiments/fidelity_all.py --latex    # the rows of tab:ale2
"""
from __future__ import annotations
import csv
import os
import re
import sys
import numpy as np

from common import Tee, RESULTS, SEEDS
from averaged_surrogate import TABLE_ALE2, read as read_averaged
from more_datasets import _word

SA = os.path.join(RESULTS, "shapley_agreement")
ROWS = (("dividends", "dividends alone"), ("ALE", "ALE"), ("surrogate", "surrogate model"),
        ("averaged", "averaged surrogate model"), ("ST", "Shapley--Taylor"), ("FS", "Faith--Shap"),
        ("EBM", "EBM"), ("XGB2", "XGBoost, depth two"), ("glex_fastpd", "glex, default weighting"),
        ("glex_path", "glex, weighting by paths"))
GROUPS = {"dividends": r"\emph{built from evaluations of $\fhat$}", "ST": r"\emph{interaction indices, projected}",
          "EBM": r"\emph{distillations}", "glex_fastpd": r"\emph{decomposition of the trees}"}


def values():
    """{case: {method: array over the seeds}}."""
    text = open(os.path.join(RESULTS, "projected_indices.txt")).read()
    glex = {}
    with open(os.path.join(RESULTS, "glex", "glex_fidelity.csv")) as fh:
        for r in csv.DictReader(fh):
            glex.setdefault((r["dataset"], r["method"]), {})[int(r["seed"])] = float(r["fid2"])
    out = {}
    for ds, w, case in TABLE_ALE2:
        rows = re.findall(rf"{ds} {w} seed (\d): div ([-\d.]+)  ale ([-\d.]+)  st ([-\d.]+)  fs ([-\d.]+)  sur ([-\d.]+)", text)
        assert [int(r[0]) for r in rows] == list(SEEDS), case
        V = {k: np.array([float(r[i]) for r in rows]) for i, k in
             enumerate(("dividends", "ALE", "ST", "FS", "surrogate"), start=1)}
        V["averaged"] = np.asarray(read_averaged(case)["both:fid"], float)
        load = lambda stage, s: np.load(os.path.join(SA, f"{stage}_{ds}_{w}_seed{s}.npz"))
        V["EBM"] = np.array([float(np.mean(load("ebm", s)["EBM:fid"])) for s in SEEDS])
        V["XGB2"] = np.array([float(np.mean(load("xgb2", s)["XGB2:fid"])) for s in SEEDS])
        check = np.array([float(np.mean(load("core", s)["surrogate:fid"])) for s in SEEDS])
        assert np.max(np.abs(check - V["surrogate"])) < 1e-4, case
        if w == "xgb":
            for method, key in (("fastpd", "glex_fastpd"), ("path-dependent", "glex_path")):
                V[key] = np.ones(len(SEEDS)) if ds == "wine" else np.array([glex[(ds, method)][s] for s in SEEDS])
        out[case] = V
    return out


def compare(V):
    """For the surrogate model and the averaged one: (best of the others, verdict)."""
    res = {}
    for target, left_out in (("surrogate", "averaged"), ("averaged", "surrogate")):
        others = [k for k in V if k not in (target, left_out)]
        best = max(others, key=lambda k: V[k].mean())
        res[target] = (best, _word(V[target], V[best]))
    return res


def summary():
    out = Tee("fidelity_all.txt")
    out("fidelity (R^2 to the model on the test set), mean over five seeds (and the logits on Wine); sd over the seeds in brackets")
    for case, V in values().items():
        out(f"\n{case}")
        for key, label in ROWS:
            if key in V:
                out(f"  {label:28s} {V[key].mean():.4f}  [{V[key].std():.4f}]")
        for target, (best, word) in compare(V).items():
            out(f"  {target} against the best of the others ({best}): {word}")


def latex():
    V = values()
    cases = [c for _, _, c in TABLE_ALE2]
    mean = {c: {k: float("%.3f" % V[c][k].mean()) for k in V[c]} for c in cases}
    top = {c: max(mean[c].values()) for c in cases}
    for key, label in ROWS:
        if key in GROUPS:
            if key != "dividends":
                print(r"\addlinespace[2pt]")
            print(rf"\multicolumn{{7}}{{@{{}}l}}{{{GROUPS[key]}}}\\")
        cells = []
        for c in cases:
            if key not in mean[c]:
                cells.append("---")
                continue
            v = f"{mean[c][key]:.3f}"
            cells.append(rf"$\mathbf{{{v}}}$" if top[c] - mean[c][key] <= 0.001 + 1e-9 else f"${v}$")
        print(f"{label} & " + " & ".join(cells) + r" \\")
    sd = {k: max(float(V[c][k].std()) for c in cases if k in V[c]) for k, _ in ROWS}
    print("% largest standard deviation over the seeds: " + ", ".join(f"{k} {v:.3f}" for k, v in sd.items()))


if __name__ == "__main__":
    latex() if "--latex" in sys.argv else summary()
