"""
Does shrinkage flatten the estimated corrections in the tails? Shrinkage multiplies each
increment by gamma_C before it is accumulated, and the outer cells hold few observations,
so the estimated curve could lose range where the data are scarce.

Function f = cos x1 cos x2 cos x3 on independent standard Gaussian inputs in R^4, whose
corrections are known in closed form. With mu = E[cos X] - 1 and c_j = cos x_j, the residual
of the order-2 truncation is r = (c1 - 1)(c2 - 1)(c3 - 1) and its ANOVA components are
w_1 = mu^2 (c1 - 1 - mu) and w_12 = mu (c1 - 1 - mu)(c2 - 1 - mu). The corrections, eq. (ar), are
the dividends at the baseline 0 of mu^3 + sum_j w_j + sum_{j<l} w_jl:
AR_1 = -mu^2 (c1 - 1) and AR_12 = mu (c1 - 1)(c2 - 1). They are zero when one of their
variables is at the baseline, and they are what the surrogate model adds to each dividend
(HarsanyiARSurrogate.corrections).

For fitting samples of 200 and 4000 points, with and without shrinkage, five seeds, the
error of the estimated AR_1 and AR_12 against the true ones is averaged over 5000 test
points, in the outer deciles of x1 against deciles 3 to 8 (order one), and in the corners where
both x1 and x2 lie in their outer deciles against the region where both lie in deciles 3 to 8
(order two).

    python experiments/tails_check.py
"""
from __future__ import annotations
import warnings
import numpy as np
from scipy.stats import norm

warnings.simplefilter("ignore")
from common import Tee, TAU2, SEEDS
from harsanyi_ar import HarsanyiARSurrogate

D, N_TEST = 4, 5000
MU = np.exp(-0.5) - 1.0
f = lambda X: np.cos(X[:, 0]) * np.cos(X[:, 1]) * np.cos(X[:, 2])
ar1_true = lambda x: -MU ** 2 * (np.cos(x) - 1.0)
ar12_true = lambda x, y: MU * (np.cos(x) - 1.0) * (np.cos(y) - 1.0)
DECILE_EDGES = norm.ppf(np.linspace(0, 1, 11))


def decile(x):
    return np.clip(np.searchsorted(DECILE_EDGES, x) - 1, 0, 9)


if __name__ == "__main__":
    out = Tee("tails_check.txt")
    out(f"seeds = {list(SEEDS)}; f = cos x1 cos x2 cos x3, independent N(0,1) inputs; error = estimated - true, "
        f"averaged over {N_TEST} test points; true AR_1 ranges from {ar1_true(0):.3f} at 0 to {ar1_true(np.pi):.3f} at pi")
    out(f"\n{'n':>5s} {'shrink':>7s} | {'order 1: decile 1':>18s} {'deciles 3-8':>12s} {'decile 10':>10s} {'rmse':>7s} | "
        f"{'order 2: corners':>17s} {'centre':>8s} {'rmse':>7s}")
    levels = []
    for n_fit in (200, 4000):
        for shrink in (True, False):
            e1 = {k: [] for k in ("d1", "mid", "d10", "rmse")}; e2 = {k: [] for k in ("corner", "centre", "rmse")}
            lv = {k: [] for k in ("t1_tails", "e1_tails", "t1_centre", "e1_centre", "t2_tails", "e2_tails", "t2_centre", "e2_centre")}
            for seed in SEEDS:
                Xfit = np.random.RandomState(seed).normal(size=(n_fit, D))
                Xte = np.random.RandomState(10_000 + seed).normal(size=(N_TEST, D))   # same test points for every n
                sur = HarsanyiARSurrogate(f, np.zeros(D), None, TAU2, shrink).fit(Xfit)
                c1, c2 = sur.corrections(Xte)
                est1, est2 = c1[:, 0], c2[:, sur.pairs.index((0, 1))]
                err1 = est1 - ar1_true(Xte[:, 0])
                dec = decile(Xte[:, 0])
                e1["d1"].append(err1[dec == 0].mean()); e1["mid"].append(err1[(dec >= 2) & (dec <= 7)].mean())
                e1["d10"].append(err1[dec == 9].mean()); e1["rmse"].append(np.sqrt((err1 ** 2).mean()))
                tails1, mid1 = (dec == 0) | (dec == 9), (dec >= 2) & (dec <= 7)
                tru1 = ar1_true(Xte[:, 0])
                lv["t1_tails"].append(tru1[tails1].mean()); lv["e1_tails"].append(est1[tails1].mean())
                lv["t1_centre"].append(tru1[mid1].mean()); lv["e1_centre"].append(est1[mid1].mean())
                err2 = est2 - ar12_true(Xte[:, 0], Xte[:, 1])
                d0, d1 = decile(Xte[:, 0]), decile(Xte[:, 1])
                corner = ((d0 == 0) | (d0 == 9)) & ((d1 == 0) | (d1 == 9))
                centre = (d0 >= 2) & (d0 <= 7) & (d1 >= 2) & (d1 <= 7)
                e2["corner"].append(err2[corner].mean()); e2["centre"].append(err2[centre].mean())
                e2["rmse"].append(np.sqrt((err2 ** 2).mean()))
                tru2 = ar12_true(Xte[:, 0], Xte[:, 1])
                lv["t2_tails"].append(tru2[corner].mean()); lv["e2_tails"].append(est2[corner].mean())
                lv["t2_centre"].append(tru2[centre].mean()); lv["e2_centre"].append(est2[centre].mean())
            m = lambda v: np.mean(v)
            out(f"{n_fit:>5d} {'on' if shrink else 'off':>7s} | {m(e1['d1']):>+18.4f} {m(e1['mid']):>+12.4f} "
                f"{m(e1['d10']):>+10.4f} {m(e1['rmse']):>7.4f} | {m(e2['corner']):>+17.4f} {m(e2['centre']):>+8.4f} "
                f"{m(e2['rmse']):>7.4f}")
            levels.append((n_fit, shrink, {k: m(v) for k, v in lv.items()}))
    out("\nMean of the true and of the estimated corrections over the test points of each region (the table of "
        "the article; tails: outer deciles; centre: deciles 3 to 8; for AR_12, of both x1 and x2)")
    out(f"{'n':>5s} {'shrink':>7s} | {'AR_1 tails':>10s} {'true':>7s} | {'AR_1 centre':>11s} {'true':>7s} | "
        f"{'AR_12 tails':>11s} {'true':>7s} | {'AR_12 centre':>12s} {'true':>7s}")
    for n_fit, shrink, L in levels:
        out(f"{n_fit:>5d} {'on' if shrink else 'off':>7s} | {L['e1_tails']:>+10.3f} {L['t1_tails']:>+7.3f} | "
            f"{L['e1_centre']:>+11.3f} {L['t1_centre']:>+7.3f} | {L['e2_tails']:>+11.3f} {L['t2_tails']:>+7.3f} | "
            f"{L['e2_centre']:>+12.3f} {L['t2_centre']:>+7.3f}")
    out(f"\nreference: true AR_1 mean in decile 1 and 10 = {ar1_true(norm.ppf(0.05)):.4f}, "
        f"true AR_12 at the corners (|x| = 1.64) = {ar12_true(1.64, 1.64):.4f}, at the centre (0.5, 0.5) = {ar12_true(0.5, 0.5):.4f}")
