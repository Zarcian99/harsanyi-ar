"""
Prepare the additional data sets of more_datasets.py from their downloaded files.

    python -I experiments/prepare_more_datasets.py RAW_DIR        # writes data/more/<name>.npz

RAW_DIR holds one folder per data set with the file as downloaded (the files are read as data only;
run with -I). Sources, all reached through GitHub:
  adult              PMLB, datasets/adult/adult.tsv.gz                       48 842 x 14, binary
  house_16H          PMLB, datasets/574_house_16H/574_house_16H.tsv.gz        22 784 x 16, regression
  cpu_act            PMLB, datasets/573_cpu_act/573_cpu_act.tsv.gz             8 192 x 21, regression
  pol                PMLB, datasets/201_pol/201_pol.tsv.gz                    15 000 x 48, regression
  bank               pycaret/datasets, data/common/bank.csv  (Bank Marketing)  45 211 x 16, binary
  credit             csinva/imodels-data, data_cleaned/credit_card_clean.csv (Default of Credit Card
                     Clients: its 30 000 rows, 6636 defaults; sex, education and marriage are read back
                     from their indicator columns)                             30 000 x 23, binary
  bike               pycaret/datasets, data/common/bike.csv  (Bike Sharing, hourly)  17 379 x 12, regression
  superconductivity  Elsa-Yang98/ConformalSmallest, data-raw/train.csv (UCI Superconductivty Data)
                                                                               21 263 x 81, regression
(PMLB: https://github.com/EpistasisLab/pmlb, files under media.githubusercontent.com/media/EpistasisLab/pmlb/master/;
the others under raw.githubusercontent.com/<repository>/<branch>/.)

Each .npz holds X (numbers; a categorical variable is coded by integers, in no meaningful order: the
loader orders the levels), y, names, categorical (one flag per variable) and task. What is dropped:
identifiers and dates (bike: instant, dteday) and the constant columns (pol: 22 of its 48).
"""
from __future__ import annotations
import os
import sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "data", "more")


def codes(col: pd.Series) -> np.ndarray:
    """Integer codes of a column of labels, in sorted order of the labels."""
    return pd.Categorical(col.astype(str)).codes.astype(float)


def save(name, df, target, categorical, task, drop=()):
    df = df.drop(columns=list(drop))
    y = df[target]
    y = (y.astype(str).isin(("yes", "1", "1.0")).astype(float) if task == "binary" else y.astype(float)).values
    X = df.drop(columns=[target])
    constant = [c for c in X.columns if X[c].nunique() <= 1]
    X = X.drop(columns=constant)
    cols = list(X.columns)
    M = np.column_stack([codes(X[c]) if c in categorical else X[c].astype(float).values for c in cols])
    assert np.isfinite(M).all() and np.isfinite(y).all()
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, f"{name}.npz"), X=M, y=y, names=np.array(cols),
                        categorical=np.array([c in categorical for c in cols]), task=np.array(task))
    print(f"{name:18s} n = {len(M):6d}  d = {M.shape[1]:3d}  categorical = {sum(c in categorical for c in cols):2d}  "
          f"{task:10s} dropped: {list(drop) + constant if (drop or constant) else '-'}"
          + (f"  positives {y.mean():.3f}" if task == "binary" else ""))


def credit_table(full: pd.DataFrame) -> pd.DataFrame:
    """The 23 variables of 'Default of Credit Card Clients' from the copy of imodels-data, which stores sex,
    education and marriage as one indicator column per level ('sex:1', 'sex:2', ...)."""
    def decode(prefix):
        cols = [c for c in full.columns if c.startswith(prefix + ":")]
        M = full[cols].values
        assert (M.sum(1) == 1).all()
        return np.array([int(c.split(":")[1]) for c in cols])[M.argmax(1)]
    return pd.DataFrame({
        "LIMIT_BAL": full["limit_bal"], "SEX": decode("sex"), "EDUCATION": decode("education"),
        "MARRIAGE": decode("marriage"), "AGE": full["age"], "PAY_1": full["pay_0"],
        **{f"PAY_{k}": full[f"pay_{k}"] for k in range(2, 7)},
        **{f"BILL_AMT{k}": full[f"bill_amt{k}"] for k in range(1, 7)},
        **{f"PAY_AMT{k}": full[f"pay_amt{k}"] for k in range(1, 7)},
        "default": full["default.payment.next.month"]})


def main(raw):
    r = lambda *p, **k: pd.read_csv(os.path.join(raw, *p), **k)
    save("adult", r("adult", "adult.tsv.gz", sep="\t"), "target",
         {"workclass", "education", "marital-status", "occupation", "relationship", "race", "sex", "native-country"},
         "binary")
    save("house_16H", r("house_16H", "574_house_16H.tsv.gz", sep="\t"), "target", set(), "regression")
    save("cpu_act", r("cpu_act", "573_cpu_act.tsv.gz", sep="\t"), "target", set(), "regression")
    save("pol", r("pol", "201_pol.tsv.gz", sep="\t"), "target", set(), "regression")
    save("bank", r("bank", "bank.csv"), "deposit",
         {"job", "marital", "education", "default", "housing", "loan", "contact", "month", "poutcome"}, "binary")
    save("credit", credit_table(r("credit_full", "credit_card_clean.csv")), "default",
         {"SEX", "EDUCATION", "MARRIAGE"}, "binary")
    save("bike", r("bike", "bike.csv"), "cnt",
         {"season", "yr", "holiday", "weekday", "workingday", "weathersit"}, "regression", drop=("instant", "dteday"))
    sc = r("superconductivity", "train.csv", header=None)
    sc.columns = [f"f{j + 1}" for j in range(sc.shape[1] - 1)] + ["critical_temp"]
    save("superconductivity", sc, "critical_temp", set(), "regression")


if __name__ == "__main__":
    main(sys.argv[1])
