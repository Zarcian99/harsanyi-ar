# harsanyi-ar

Code for the paper *Local and Global Explainability of a Machine Learning Model through
an Order-Two Surrogate Model* (C. García-Fernández, J. Tejada).

The package builds an interpretable order-2 surrogate of an already trained model,

```
f~(x) = f(0) + kappa + sum_j [d_j + AR_j](x_j) + sum_{i<j} [d_ij + AR_ij](x_i, x_j)
```

- `d_S`: Harsanyi dividends of the masking game at the baseline, computed exactly from
  `1 + d + d(d-1)/2` evaluations of the model per instance.
- `AR_S`: accumulated-residual correction, the ALE component of the residual
  `r = f - sum_{|S|<=2} d_S` on `S`, estimated inside the support of the data from finite
  differences of the residual across the cells of a quantile grid, with the lower orders
  discounted by the ALE operators themselves, and re-anchored at the baseline.
- `kappa`: intercept, the mean over the fitting sample of `r - sum_S AR_S`.

The components of the surrogate are its own Harsanyi dividends at the baseline,
`c_S = d_S + AR_[S]`, with `AR_[S](x_S) = sum_{T subset of S} (-1)^{|S|-|T|} sum_U AR_U(x_[T])`, the same
alternating sum over masked points applied to the corrections; they add up to the same prediction. With the other variables at the baseline,
`c_j(x_j)` is the change in the surrogate prediction when `x_j` moves from its baseline value,
and `c_ij` is the change when both move, minus the changes when each moves alone. A component
vanishes as soon as one of its variables is at the baseline. The same components are the global
effects (as functions of `x_S`), the local attribution (evaluated at `x`) and, shared equally
among the members of each set, the exact Shapley values of the surrogate, in which a variable
at its baseline value receives zero.

`HarsanyiARSurrogate` is the order-2 implementation used throughout the paper.
`HarsanyiARSurrogateK(predict, baseline, order=k)` implements any truncation order `k` with
the same steps (dividends up to order `k`, residual differences through the identity of the
paper, `k`-dimensional quantile grids, accumulation, re-anchoring and the recursive ALE
discount of the lower orders); at `k = 2` it reproduces the former, and the cost grows as
`O(n d^k)` evaluations of the model.

`AveragedSurrogate(predict, baseline, baselines)` is a weighted mean of several order-2 surrogate models
fitted on the same sample, each with its own baseline (a row of `baselines`) and its own grid (the
quantile grid shifted by a fraction of a bin), read at one baseline: its components are the Harsanyi
dividends of the weighted mean at `baseline`, so they add up to its prediction and vanish when one of
their variables is at `baseline`, whatever the baselines of the models (section "Averaging over
Baselines and Grids" of the paper). The weights are those with the smallest squared error on the fitting
sample (`weights="equal"` gives the plain mean), and they cost no evaluation of the model. It has
`predict`, `fidelity`, `components`, `explain_local` and `effect_1d`, and keeps `weights` and `models`.
`HarsanyiARSurrogate(predict, baseline, n_models=M)` builds it with `M` rows of the fitting sample.

## Layout

```
harsanyi_ar/
  dividends.py     Harsanyi dividends up to order 2
  ale.py           quantile grid, accumulation, ALE discount of the lower orders, re-anchoring
  shrinkage.py     Fay-Herriot shrinkage of the cell increments (optional, off by default)
  surrogate.py     the surrogate model (finite differences; any model, numpy only)
  averaged.py      a weighted mean of several surrogate models, read at one baseline
  model.py         TorchModel wrapper and the MLP of the experiments (torch)
  numerics.py      compensated (Neumaier) summation, exact R^2
experiments/       one script per table or figure (see below); common.py holds the protocol
  dale_variant.py  derivative (DALE-type) variant of the correction, outside the package;
                   used only by route_comparison.py (torch)
results/           text output of every script (the two environments that produced it are given below)
figures/           figures of the paper produced by the scripts
tests/             checks of the properties stated in the paper
data/california.csv   California Housing (identical to sklearn.datasets.fetch_california_housing)
data/more/*.npz       the eight larger data sets, as prepared by experiments/prepare_more_datasets.py
data/glex/            the XGBoost models and rows that experiments/glex_run.R reads (glex_compare.py --stage export)
```

`import harsanyi_ar` needs numpy only; torch is imported lazily, when `TorchModel` or `MLP`
are used.

## Usage

```python
import numpy as np
from harsanyi_ar import HarsanyiARSurrogate

predict = lambda X: model.predict(X)                 # any model: (N, d) -> (N,)
sur = HarsanyiARSurrogate(predict, baseline=np.zeros(d)).fit(X_fit)

sur.predict(X)                 # surrogate prediction
sur.fidelity(X)                # R^2 against the model
e = sur.explain_local(X)       # intercept, order1 (N,d), order2 {(i,j): (N,)}, shapley (N,d)
sur.effect_1d(j, grid)         # global effect of x_j: (dividend, component)
sur.effect_2d(i, j, gi, gj)    # global effect of the pair

# ten fits instead of one, to gain fidelity: the averaged surrogate model, with the same methods
sur = HarsanyiARSurrogate(predict, baseline=np.zeros(d), n_models=10).fit(X_fit)
```

Options of `HarsanyiARSurrogate`:

- `n_bins`: bins per variable of the quantile grid, common to every order. `None` (default)
  applies the rule of Terrell and Scott (1985), `ceil((2 n)^(1/3))` with `n` the size of the
  fitting sample: 20, 10 and 7 for the fitting samples of the paper.
- `shrink`: Fay-Herriot shrinkage of the cell increments. Off by default; the paper measures
  its effect (little change on tree ensembles, mostly upward, a larger cost on some networks,
  flatter corrections in the tails).
- `local`: how the dividend of a component is evaluated at a new point. `"exact"` (default)
  recomputes it at `x`; `"interpolate"` reads it from the nodes of the grid, with no evaluation
  of the model, at a price in fidelity. `experiments/local_options.py` and
  `experiments/table3_interpolated.py` measure the first option of the paper, interpolation from
  the fitting points.

- `categorical`: indices of the categorical variables, coded as numbers. `None` (default): none, every
  variable takes the quantile grid; with indices, those variables take one grid node per level
  instead. The paper codes the levels in the order of their mean response, puts the baseline at
  the mode and keeps the quantile grid; `experiments/more_datasets.py --stage levels` measures
  the other grid.

- `n_models`: `1` (default) fits the surrogate model above. `M > 1` fits the averaged surrogate model (section
  "Averaging over Baselines and Grids" of the paper): a weighted mean of `M` surrogate models on the same
  fitting sample, each with a row of that sample drawn at random (`seed`) as its baseline and with its
  quantile grids shifted, with the weights that leave the smallest squared error on that sample. It takes
  `M` fits and, per point, the evaluations of the models with a weight above zero. In the seed-by-seed
  comparisons of the paper it is at least as faithful as one model, and clearly more on most of the
  networks that one model reproduces poorly. The methods above then read the weighted mean, with its
  components anchored at `baseline`. `AveragedSurrogate`, above, takes the baselines and the shifts explicitly.
- `reanchor`: `True` (default) gives the components above. `False` gives `d_S + AR_S`, which add
  up to the same prediction but vanish only when all their variables are at the baseline.
- `grid_shift`: fraction of a bin, in `[0, 1)`, by which the inner edges of the quantile grids move
  up, one number or one per variable. `0` (default): the plain quantile grids. `AveragedSurrogate`
  gives each of its models a different shift, and leaves the grids of the variables listed in its
  option `fixed` (the categorical ones) as they are.

For a torch network, `TorchModel(net, d, output_index=0).predict` is such a function. Inputs
are standardised on the training split, so the baseline (vector of feature means) is `0`. In
classification the surrogate decomposes the logit, one surrogate per class.

## Reproducing the paper

```bash
pip install -r requirements.txt
python tests/test_pipeline.py && python tests/test_order_k.py
python experiments/table_fidelity.py          # fidelity with and without the correction (Table 1)
python experiments/table1_activations.py      # fidelity by activation function (~25 min, 1 CPU core)
python experiments/table2_synthetic.py        # synthetic functions (~4 min)
python experiments/table2_norms.py            # squared norms of the residual and its projection (Table 1)
python experiments/ablation_more.py --worker 0 --workers 4   # shrinkage and number of bins on every data set;
                                                             # 1, 2, 3 in other terminals (hours, see its docstring)
python experiments/ablation_more.py --summary # results/ablation_more.txt
python experiments/ablation_more.py --latex   # the rows of the three tables
python experiments/ablation.py                # the same two comparisons on California alone (blocks A, C)
python experiments/pair_bins.py               # a coarser grid for the pairs only: results/pair_bins.txt and .npz (~6 min)
python experiments/tails_check.py             # corrections in the tails, with and without shrinkage
python experiments/ablation_kappa.py          # the intercept, synthetic functions and California
python experiments/table3_predictors.py --rows xgb,net        # the surrogate as a predictor
python experiments/table3_interpolated.py     # its rows: components interpolated, or dividends recomputed at each point
python experiments/table3_predictors.py --rows baselines      # transparent baselines
python experiments/table3_predictors.py --rows ebm --tag ebm  # EBM rows (~40 min)
python experiments/ale2_fidelity.py           # fidelity of pure order-2 ALE
python experiments/known_truth_n.py           # error of the surrogate and of ALE against the known target, n = 500..16000 (~13 min;
                                              # --summary: ratios and errors in sd of f, from the .npz;
                                              # --tails: share of the error on the cosine from the outer bins)
python experiments/known_truth_n.py --friedman 20 --worker 0 --workers 2   # the same on twenty random functions of eight
python experiments/known_truth_n.py --friedman 20 --worker 1 --workers 2   # independent variables, target in closed form
                                              # (friedman_projection.py; ~20 min with both); --friedman-summary: the .txt
python experiments/friedman_projection.py     # checks of that closed form against Monte Carlo
python experiments/figure_error_n.py          # fig_error_n.pdf, from results/known_truth_n.npz and results/known_truth_n_friedman/
python experiments/ale_exact.py               # checks of the exact ALE of polynomials of Gaussian inputs
python experiments/shapley_agreement.py --stage core                  # local attributions against the exact Shapley values of
                                                                      # the model: six data-set cases and forty random problems (~10 min)
python experiments/shapley_agreement.py --stage ebm --worker 0 --workers 2   # the EBM of each case (3 to 10 min per fit; resumable)
python experiments/shapley_agreement.py --stage ebm --worker 1 --workers 2
python experiments/shapley_agreement.py --stage averaged --worker 0 --workers 2   # the averaged surrogate model on the same cases
python experiments/shapley_agreement.py --stage averaged --worker 1 --workers 2   # (about a minute each)
python experiments/shapley_agreement.py --stage xgb2 --worker 0 --workers 2   # XGBoost of depth two fitted to the predictions
python experiments/shapley_agreement.py --stage xgb2 --worker 1 --workers 2   # (seconds a case)
python experiments/shapley_agreement.py --stage marginal              # the same attributions under the marginal game of SHAP (~25 min)
python experiments/shapley_agreement.py --stage marginal_ebm --worker 0 --workers 2   # the EBM under that game: fits the 70 EBMs again
python experiments/shapley_agreement.py --stage marginal_ebm --worker 1 --workers 2   # and keeps them in cache/ (~3 h; --budget minutes)
python experiments/shapley_agreement.py --stage marginal_xgb2 --worker 0 --workers 2  # XGBoost of depth two under that game
python experiments/shapley_agreement.py --stage marginal_xgb2 --worker 1 --workers 2  # (~15 min with both)
python experiments/shapley_agreement.py --summary                     # the table and every case, from results/shapley_agreement/
python experiments/known_truth_dependence.py --worker 0 --workers 2   # not in the paper: one known function of order two behind
python experiments/known_truth_dependence.py --worker 1 --workers 2   # trained models, correlation 0, 0.5 and 0.8 (45 jobs, the EBM)
python experiments/known_truth_dependence.py --summary                # components against those of the known function, and more
python experiments/prepare_more_datasets.py RAW_DIR      # data/more/*.npz from the downloaded files (sources in its docstring)
python experiments/more_datasets.py --stage core      # eight larger data sets (d = 12 to 81, four with categorical variables):
                                                      # dividends, ALE and surrogate, five seeds (~1 h; d = 81 takes 10 min a case)
python experiments/more_datasets.py --stage ebm --seeds 0,1,2,3,4   # the EBM of each case (2 to 10 min a fit; about 1 h at d = 81,
                                                      # where the paper has seed 0 only: --datasets superconductivity --seeds 0;
                                                      # --datasets, --models, --seeds, --budget minutes: in parts)
python experiments/more_datasets.py --stage shapley --seeds 0,1,2,3,4   # local attributions against the exact Shapley values, d <= 26
python experiments/more_datasets.py --stage shapley_averaged --seeds 0,1,2,3,4   # the same for the averaged surrogate model (ten fits
                                                      # a case, kept in cache/. --datasets, --models, --seeds: in parts)
python experiments/more_datasets.py --stage xgb2 --seeds 0,1,2,3,4      # XGBoost of depth two fitted to the predictions, with the
                                                      # distance of its attributions where stage shapley has run (~15 min)
python experiments/more_datasets.py --stage levels --datasets bike,adult,bank,credit --seeds 0,1,2,3,4   # one grid node per level
python experiments/more_datasets.py --stage time --datasets superconductivity   # the fit at d = 81, timed alone
python experiments/more_datasets.py --stage median    # seed 0: baseline at the median of the numeric variables
python experiments/more_datasets.py --stage qt        # seed 0: numeric inputs mapped to normal quantiles first
python experiments/more_datasets.py --stage allrows   # seed 0: every training row as fitting sample
python experiments/more_datasets.py --summary         # every table, from results/more_datasets/ (--latex: the rows of tab:datos)
python experiments/projected_indices.py       # order-2 models from Shapley-Taylor and Faith-Shap, against dividends, ALE, surrogate
python experiments/fidelity_all.py            # every model of order two on the six cases, from the results above and glex
                                              # (--latex: the rows of tab:ale2)
python experiments/marginal_indices.py --worker 0 --workers 2   # the same with the marginal game, 100 background rows,
python experiments/marginal_indices.py --worker 1 --workers 2   # California and cancer (~35 min with both; resumable)
python experiments/marginal_indices.py --summary                # results/marginal_indices.txt
python experiments/local_residual.py          # the residual left at each instance, in sd of the model
python experiments/figure_projection.py       # fig_proyeccion.pdf: the projection of a Faith-Shap share
python experiments/figure_categorical.py      # fig_categoricas.pdf: code, grid and baseline of job in bank
python experiments/figure_agreement.py        # fig_parecido.pdf: which explanation is the closest to the model (after the stages above)
python experiments/ebm_distilled.py           # order-2 EBM fitted to the network of each activation, against the surrogate
python experiments/cheap_distillation.py --stage california   # cheap distillations on the same networks: XGBoost of depth two and
                                                              # an EBM with one bag, on the 4000 fitting rows and on every training row (~1.5 h)
python experiments/cheap_distillation.py --stage budget --only random00_xgb,random00_net,...,random04_net
                                              # XGBoost of depth two with the budget of the surrogate model (1 620 002 evaluations), at
                                              # fresh inputs: the first five random functions, both base models (12 to 16 min a case)
python experiments/cheap_distillation.py --stage budget --ebm-budget --only random00_xgb,random00_net,...,random02_net
                                              # the EBM with one bag too: the first three functions (9 to 15 min a case with the
                                              # network as base model, 39 to 68 with XGBoost)
python experiments/cheap_distillation.py --stage path --only random02_xgb
                                              # XGBoost of depth two with the budget, up to 40 000 trees instead of 20 000 (26 min)
python experiments/cheap_distillation.py --summary
                                              # (fidelity and time; needs interpret-core and torch)
python experiments/baseline_sensitivity.py    # the same networks explained with the baseline at the median (~8 min)
python experiments/baseline_diagnostics.py    # why the median helps: data density, masked-point distances, residual norms
python experiments/baseline_rule.py --stage paper --worker 0 --workers 2   # four candidate baselines, the rule that chooses
python experiments/baseline_rule.py --stage paper --worker 1 --workers 2   # among them and the mean over 20 baselines (not in the paper): the six
                                              # networks of California, its XGBoost, cancer and Wine (~25 min with two workers)
python experiments/baseline_rule.py --stage more --only bike_net,bank_net,house_16H_net,credit_net,pol_net
                                              # the same on five networks of the larger data sets (2 to 10 min a case and seed)
python experiments/baseline_rule.py --summary # results/baseline_rule.txt (--latex: the rows of tab:baseline)
python experiments/averaged_surrogate.py --worker 0 --workers 2   # a weighted mean of ten surrogate models with different baselines
python experiments/averaged_surrogate.py --worker 1 --workers 2   # and grids, read at the default baseline, on the same eleven models
                                              # (~40 min with two workers, after baseline_rule.py, whose files it reads)
python experiments/averaged_surrogate.py --stage more --worker 0 --workers 2   # the averaged surrogate model on the larger data sets, both
python experiments/averaged_surrogate.py --stage more --worker 1 --workers 2   # models (2 to 20 min a case and seed, about 3 h). Its ten
                                              # models are those of more_datasets.py --stage shapley_averaged: whichever runs first fits them
python experiments/averaged_surrogate.py --stage more --only superconductivity_xgb,superconductivity_net --seeds 0   # d = 81, ~1 h each
python experiments/averaged_surrogate.py --stage more --variants --only bike_net,bank_net,house_16H_net,credit_net,pol_net   # ten grids
                                              # alone and ten baselines alone on the five networks of tab:promedio (~2 h)
python experiments/averaged_surrogate.py --summary   # results/averaged_surrogate.txt (--latex: the rows of tab:promedio)
python experiments/figure_grids.py            # fig_rejillas.pdf: the shifted grids of the averaged surrogate model
python experiments/synthetic_grid.py --stage core   # the synthetic functions under four kinds of input (a minute)
python experiments/synthetic_grid.py --stage ale    # ALE alone on the same cells (a minute)
python experiments/synthetic_grid.py --stage ebm    # an EBM with one fit as reference (~10 min; --stage ebm14: the default
                                                    # EBM on ten cells, ~40 min; --stage size, --stage baselines: the weak cells)
python experiments/synthetic_grid.py --stage averaged   # the averaged surrogate model on the same cells (five minutes)
python experiments/synthetic_grid.py --summary      # results/synthetic_grid.txt (--latex: the rows of tab:rejilla)
python experiments/training_time.py           # time to obtain each model of the predictors table, one thread
python experiments/timing_total.py            # total time to explain N instances, every method as its authors
                                              # compute it, reference libraries (needs shapiq and shap; ~4 h on
                                              # an idle machine, in one go: times are only comparable within a run)
python experiments/figure_cost.py             # fig_coste.pdf, from results/timing_total.txt
python experiments/cost_error.py --setting A  # distance of each method of fig:coste to the exact Shapley values of the model,
python experiments/cost_error.py --setting 20 # at the budget of the figure: d = 8 (minutes), 20 (~10 min), 50 (~15 min)
python experiments/cost_error.py --setting 50
python experiments/cost_error.py --summary    # results/cost_error.txt (--latex: the distance columns of tab:metodos_coste)
python experiments/figures_effects.py         # fig_efectos_orden1/2.pdf, fig_local_xgb.pdf
python experiments/figure_extrapolation.py    # fig_extrapolacion.pdf
python experiments/local_options.py           # the two ways of explaining a new point (Section "Cost")
python experiments/xgb_depth_sweep.py         # tree depth vs fidelity ("Limitations")
python experiments/route_comparison.py        # finite differences vs the derivative variant
python experiments/shrinkage_diagnostics.py   # how much shrinkage intervenes, by fitting size
python experiments/fit_sample_check.py        # surrogate fitted on rows seen / not seen by the model
python experiments/glex_compare.py --stage export       # the XGBoost models of the paper, for glex (R): data/glex/ (~3 min)
Rscript experiments/glex_run.R --test                   # glex on one model and 300 rows, to see that R is set up
Rscript experiments/glex_run.R                          # glex on the 50 models: results/glex/glex_fidelity.csv (resumable)
python experiments/glex_compare.py --stage definition   # optional check without R: the truncation of glex from its
                                                        # definition, seed 0 (~15 min with --worker 0/1 --workers 2)
python experiments/glex_compare.py --summary            # results/glex.txt: glex against the four explanations of the paper
```

`glex_run.R` is the only script in R. It needs R >= 4.3 with `data.table`, `xgboost` (>= 3.0) and
[`glex`](https://github.com/PlantedML/glex) (>= 0.6); the results were produced with R 4.5.1 and
glex 0.7.0.9000:

```r
install.packages(c("data.table", "xgboost"))
install.packages("glex", repos = c("https://plantedml.r-universe.dev", "https://cloud.r-project.org"))
```

It reads the models that Python wrote (JSON) and stops a case if R does not reproduce the predictions of
Python on the exported rows.

Every script writes its output to `results/` and is deterministic given the library
versions (those behind `results/` are given below the table).

### Where each table and figure of the paper comes from

| in the paper | script | output |
|---|---|---|
| Reconstruction in distribution (`tab:ar`): $R^2$ columns | `table2_synthetic.py` | `results/table2_synthetic.txt` |
| Reconstruction in distribution (`tab:ar`): squared norms | `table2_norms.py` | `results/table2_norms.txt` |
| Shrinkage (`tab:ablacion_shrink`) and number of bins (`tab:ablacion_bins`) on California, both on every data set (`tab:ablacion_todos`) | `ablation_more.py` (workers, then `--summary` and `--latex`) | `results/ablation_more/` (one file per data set, model and seed), `results/ablation_more.txt` |
| The same two comparisons on California alone, a separate run whose XGBoost figures differ from the tables in the third decimal | `ablation.py` | `results/ablation_bins.txt` |
| A coarser grid for the pairs (the last sentence of the paragraph "Number of bins") | `pair_bins.py` | `results/pair_bins.txt`, `results/pair_bins.npz` |
| Corrections in the tails (`tab:ablacion_colas`) | `tails_check.py` | `results/tails_check.txt` (last block) |
| Intercept (`tab:ablacion_kappa`) | `ablation_kappa.py` | `results/ablation_kappa.txt` |
| The surrogate model as a predictor (`tab:predictores`) | `table3_predictors.py`, `table3_interpolated.py` | `results/table3_predictors_*.txt`, `results/table3_interpolated.txt` |
| Activations, California (`tab:activacion`): network $R^2$ and the EBM column | `ebm_distilled.py` | `results/ebm_distilled.txt` |
| Activations, cancer and Wine (`tab:activacion_clas`) | `table1_activations.py` | `results/table1_activations.txt`; each class logit on Wine: `results/table1_activations_wine_per_class.txt` (`--datasets wine --tag wine_per_class`) |
| The two columns of the surrogate model of `tab:activacion` (baseline at the mean and at the median), the table of baselines (`tab:baseline`), the paragraph "Choice of the baseline" and the appendix "Choice of the Baseline" | `baseline_rule.py` (`--stage paper`, `--stage more`, then `--summary`) | `results/baseline_rule/` (one file per case and seed), `results/baseline_rule.txt` |
| The averaged surrogate model (`tab:promedio`, the paragraphs "Averaging over baselines and grids", its column in `tab:ale2`, `tab:datos` and `tab:rejilla`) | `averaged_surrogate.py` and `averaged_surrogate.py --stage more` (then `--summary`), after `baseline_rule.py`; the column of `tab:datos` is printed by `more_datasets.py --latex` and that of `tab:rejilla` by `synthetic_grid.py --latex` | `results/averaged_surrogate/` (one file per case and seed), `results/averaged_surrogate.txt`, `results/more_datasets_averaged.txt` |
| Baseline at the median and at the instance nearest to it, an earlier run (`ebm_distilled.txt` and this file give 0.688 for GELU with the mean, `baseline_rule.txt` 0.690: the network of seed 0 differs between runs) | `baseline_sensitivity.py` | `results/baseline_sensitivity.txt` |
| Synthetic functions under four kinds of input (`tab:rejilla`, the paragraph "A case where the correction falls short") | `synthetic_grid.py` (`--stage core`, `ale`, `ebm`, `ebm14`, `size`, `baselines`, `averaged`, then `--summary`) | `results/synthetic_grid/` (one file per cell and stage), `results/synthetic_grid.txt` |
| Why the median baseline helps (numbers in the text of the activations section) | `baseline_diagnostics.py` | `results/baseline_diagnostics.txt` |
| Every model of order two on the six cases (`tab:ale2`): the dividends, ALE, the projected indices and the surrogate model with the paired differences by seed and each class logit on Wine, the averaged surrogate model, the EBM, XGBoost of depth two and glex, and the comparison with the best of the others | `projected_indices.py`, `averaged_surrogate.py`, `shapley_agreement.py` (`--stage ebm`, `--stage xgb2`), `glex_run.R`, then `fidelity_all.py` (`--latex`: the rows) | `results/projected_indices.txt`, `results/fidelity_all.txt` |
| The same models of order two with the marginal game, California and cancer (the end of the paragraph "Fidelity" of the comparison section) | `marginal_indices.py` (two workers, then `--summary`) | `results/marginal_indices/` (one file per model and seed), `results/marginal_indices.txt` |
| Residual per instance (`tab:residuo_local`) | `local_residual.py` | `results/local_residual.txt` |
| Error against the known target as n grows (`fig:error_n`) | `known_truth_n.py` (exact targets from `table2_norms.py` and `ale_exact.py`) and `known_truth_n.py --friedman 20` (closed form in `friedman_projection.py`), then `figure_error_n.py` | `results/known_truth_n.txt`, `results/known_truth_n.npz`, `results/known_truth_n_summary.txt`, `results/known_truth_n_tails.txt`, `results/known_truth_n_friedman/`, `results/known_truth_n_friedman.txt`, `figures/fig_error_n.pdf` |
| Which explanation resembles the model (`fig:parecido`, drawn by `figure_agreement.py` into `figures/fig_parecido.pdf`): fidelity and local attributions against the exact Shapley values, 46 cases | `shapley_agreement.py` (`--stage core`, `--stage ebm`, `--stage averaged`, `--stage xgb2`, then `--summary`; under the marginal game `--stage marginal`, `marginal_ebm`, `marginal_xgb2`) | `results/shapley_agreement/` (one file per case and stage), `results/shapley_agreement.txt` |
| Larger data sets (`tab:datos`, the two last groups of `fig:parecido`, the sentence on the grid of a categorical variable) | `prepare_more_datasets.py`, then `more_datasets.py` (`--stage core`, `ebm`, `xgb2`, `shapley`, `shapley_averaged`, `levels`, then `--summary`) | `results/more_datasets/` (one file per case and stage), `results/more_datasets.txt`, `results/more_datasets_who.txt`, `results/more_datasets_attributions.txt`, `results/more_datasets_averaged.txt`, `results/more_datasets_times.txt` (fit times over that of the surrogate model, in the paragraph on the cost of the other models of order two) |
| Cheap distillations (the column 'XGBoost, depth 2' of `tab:activacion`, the last paragraph of that section, the configuration in the appendix of hyperparameters) | `cheap_distillation.py --stage california`, then `--summary` | `results/cheap_distillation/` (one file per case), `results/cheap_distillation.txt` |
| Equal budget (the paragraph 'Equal budget' of the comparison section, the sentence on the limit of trees in the appendix of hyperparameters) | `cheap_distillation.py --stage budget --only ...`, `--stage budget --ebm-budget --only ...`, `--stage path --only random02_xgb` (the cases above), then `--summary` | `results/cheap_distillation/budget_*.npz`, `results/cheap_distillation/path_*.npz`, `results/cheap_distillation_budget.txt` |
| glex truncated at order two against the surrogate model (its rows in `tab:ale2` and the larger data sets in the paragraph after `fig:parecido`) | `glex_compare.py --stage export`, `glex_run.R` (R), `glex_compare.py --summary` | `results/glex/glex_fidelity.csv`, `results/glex.txt` |
| Cost (`fig:coste`) | `timing_total.py`, then `figure_cost.py` | `results/timing_total.txt`, `figures/fig_coste.pdf` |
| Distance of each method of the cost figure to the exact Shapley values (the distance columns of `tab:metodos_coste`, the last item after `fig:coste`) | `cost_error.py` (`--setting A`, `20`, `50`, then `--summary`) | `results/cost_error/` (one file per setting), `results/cost_error.txt` |
| Stability of the order-one components across seeds (`tab:estabilidad`) | `stability_components.py` (`--models net --tag net`, `--models xgb --tag xgb`; ~50 min each, the EBM), `stability_sources.py` | `results/stability_components_net.txt`, `results/stability_components_xgb.txt`, `results/stability_sources.txt` |
| Order-one and order-two effects, local attribution (`fig:orden1`, `fig:orden2`, `fig:local`) | `figures_effects.py` | `figures/fig_efectos_orden1.pdf`, `fig_efectos_orden2.pdf`, `fig_local_xgb.pdf`, `results/figures_effects.txt` |
| Masked points outside the data (`fig:extrapolacion`) | `figure_extrapolation.py` | `figures/fig_extrapolacion.pdf` |
| Projection of a Faith--Shap share (`fig:proyeccion`) | `figure_projection.py` | `figures/fig_proyeccion.pdf` |
| Treatment of a categorical variable (`fig:categoricas`) | `figure_categorical.py` (needs `data/more/bank.npz`, from `prepare_more_datasets.py`) | `figures/fig_categoricas.pdf` |
| Accumulation and layers on the grid (`fig:acumulacion`, `fig:capas`) | schematic diagrams, no data | `figures/fig_acumulacion.pdf`, `fig_capas.pdf` |
| Shifted grids of the averaged surrogate model (`fig:rejillas`) | `figure_grids.py`, no data | `figures/fig_rejillas.pdf` |

Numbers quoted in the text: the two ways of explaining a new point (`local_options.txt`,
`table3_interpolated.txt`), fidelity
on the fitting sample against the test set (`table_fidelity.txt`), the derivative variant
(`route_comparison.txt`), empty cells by fitting size (`shrinkage_diagnostics.txt`), tree depth
(`xgb_depth_sweep.txt`).

The outputs in `results/` were computed in two environments, both with xgboost 3.4.1, torch 2.14.0
and interpret-core 0.7.8: an AMD Ryzen 9 5900X under Windows 11 with Python 3.12 and the versions of
`requirements.txt`, and a Linux machine with Python 3.13, numpy 2.5.3, scipy 1.18.1, pandas 3.0.5,
scikit-learn 1.9.1 and matplotlib 3.11.2. The timings (`results/timing_total.txt`,
`results/ebm_distilled.txt`) are from the first, with every thread pool limited to one thread. The
other outputs do not depend on the machine, except those of XGBoost in the third decimal:
`results/ablation_more.txt` and `results/more_datasets.txt` were computed one on each and, in the
configuration they share (4000 fitting rows, bins by the rule, no shrinkage), their fidelities
coincide with the networks and differ by less than 0.01 with XGBoost.

### Protocol

| | California | Cancer | Wine |
|---|---|---|---|
| task / metric | regression, R^2 | binary, AUC | 3 classes, accuracy |
| features | 8 | 10 ("mean" measurements) | 13 |
| split (`random_state=0`) | 80 / 20 | 80 / 20 stratified | 80 / 20 stratified |
| surrogate fitting sample | 4000 training rows, drawn with `RandomState(seed)` | full training set (455) | full training set (142) |
| bins per variable (Terrell-Scott rule) | 20 | 10 | 7 |
| repetitions | seeds 0-4 (model seed and fitting subsample) | seeds 0-4 (model seed) | seeds 0-4 (model seed) |
| network | MLP 2x64, Adam 1e-3, 120 epochs, batch 256, MSE | 250 epochs, batch 64, BCE | 300 epochs, batch 64, CE |
| XGBoost | 200 trees, depth 4, lr 0.1, subsample 0.8, colsample 0.8 | 200 trees, depth 3, lr 0.1, 0.9 / 0.9 | 150 trees, depth 2, lr 0.1, 0.9 / 0.9 |

The eight larger data sets of `more_datasets.py` follow the California column (same split, 4000 fitting
rows, 20 bins, both models with the California settings, seeds 0-4), with regression targets standardised;
sources and sizes are in the docstring of `prepare_more_datasets.py`.

Common to all: surrogate of order 2, bins per variable by the Terrell-Scott rule, no
shrinkage, dividends recomputed at each explained point, baseline 0. The constants and
hyperparameters are collected at the top of `experiments/common.py`. Transparent baselines:
ridge / logistic regression on standardised features, on their degree-2 polynomial expansion,
and on a cubic B-spline basis per feature (12 knots in regression, 8 in classification); EBM
with default hyperparameters.

### Tests

`tests/test_glex_run.R` (R with `data.table`; neither glex nor xgboost) runs `experiments/glex_run.R` on a
function of four variables with glex replaced by its definition, and checks that the fidelity it writes is
that of the mean, over the baselines, of the order-two truncation anchored at each baseline:
`Rscript tests/test_glex_run.R` from the root.

`tests/test_revision_experiments.py` (needs torch, as the experiments it imports; shapiq optional) checks,
on a function of four variables: that the marginal game of `experiments/marginal_indices.py` is the mean of
f(x_S, z_-S) over the background rows, that with the baseline as its only row it is the game of the paper,
that its dividends of order one and two match the full Moebius transform, and that its Shapley-Taylor and
Faith-Shap values match `shapiq.ExactComputer`; and that the coarser grid of `experiments/pair_bins.py` gives
the surrogate model of the package with `step = 1` and, with `step = 2`, keeps one node in two of each grid.

`tests/test_order_k.py` (numpy only) checks the order-k implementation: agreement with the
order-2 implementation at `k = 2`, exactness of `k = 3` on an order-3 function, components
vanishing at the baseline and efficiency at `k = 3`, pseudo-orthogonality of the estimated
operators at `k = 3` on dependent inputs, that the corrected fidelity does not decrease
with `k` on a function with content at every order, and that every component vanishes as soon
as one of its variables is at the baseline at `k = 3`.

`tests/test_pipeline.py` (numpy only) checks: compensated summation; exactness of the
dividends for an order-2 function; zero correction when there is no residual; components
vanishing at the baseline; efficiency (`intercept + sum_j phi_j = f~(x)`); `kappa` as the
mean corrected residual; improvement under independence; the closed form of the residual
differences against the residual evaluated directly at the cell corners; the
pseudo-orthogonality of the estimated operators on dependent inputs; the Terrell-Scott rule;
the interpolated local mode; that the components are the Harsanyi dividends of the surrogate
(the alternating sum of its predictions at the masked points), add up to the same prediction as
dividends plus corrections, and give a zero Shapley value to a variable at its baseline value;
the shifted quantile grid; and that the mean of several surrogate models with different baselines and
grids is decomposed exactly by its Harsanyi dividends at one baseline.
`tests/test_dale_variant.py` (torch, skipped otherwise) checks
the derivative variant against automatic differentiation and against the finite-difference
surrogate on a smooth network.
