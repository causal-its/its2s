# Screening and the check

Choosing the model is split across two steps with different rules. Step 1,
`screen_models`, is where all the exploratory freedom lives: it scores every declared
candidate on the training window, as often as you like. Step 2,
`check_selected_model`, takes the one candidate you choose and checks it once against
the test window. This page covers both: what the candidates are, the search, the
criteria, and how to choose. [Reading the check](diagnostics.md) covers step 2's report
in detail.

## Candidates

Screening tries every declared family on every declared way of laying out the
training data. A **combination** is one split under one cross-validation design. A
**candidate** is one family scored on one combination. Its id is `family/split/cv`:

```text
prophet_xgb/sp1/cv1    the Prophet-XGBoost family on split sp1 under cv design cv1
```

With two splits, two cv designs and two families there are four combinations and eight
candidates.

```python
candidates = its2s.screen_models(declared, data=df)
```

`screen_models` takes the design record from step 0 and the same data, prints its
report, and writes `01_screening/`. A candidate that fails to fit is recorded, with
its error, not raised: screening continues, the report shows the failure, and that
candidate cannot be chosen at step 2. Calling `screen_models` again on a screened label
is refused; `rerun=True` recomputes everything and requires each candidate to
reproduce its sealed result exactly.

## Families

| family | what it is | status |
|--------|------------|--------|
| `prophet_xgb` | Prophet fits trend and the declared seasonal cycles; XGBoost is fit on Prophet's residuals, using calendar features for the declared cycles and any covariates | available |
| `arima` | seasonal ARIMA, orders chosen by `auto_arima` within searched maxima; covariates enter as exogenous regressors | available |
| `neuralprophet` | NeuralProphet with autoregressive lags | **withheld** |

`neuralprophet` is withheld in this release because its prediction routine reads the
observed outcomes of the window it is forecasting, so every score and every excess it
would produce is contaminated (GitHub issue #53). Declaring it is an error at step 0
that prints that reason; it returns when the defect is fixed.

On weekly data, seasonal ARIMA at m = 52 is slow to search. Each ARIMA fit can take
much longer than a `prophet_xgb` fit, and screening runs n_trials times the number of
folds of them.

## The search

Each family ships a range for each hyperparameter. `n_trials` complete settings are
drawn from inside those ranges by a Latin hypercube sampler, which covers every range
evenly at once; that is why ten hyperparameters can be searched in a hundred trials. A
setting is scored by the **tuning metric**, the mean cross-validated RMSE across folds,
and the best one is kept with its fold-level evidence. Each candidate's search uses its
own seed, derived from the master seed and its id, so adding or removing a candidate
leaves every other candidate unchanged.

Two arguments shape the search and nothing else:

```python
design.add_family(
    "prophet_xgb", n_trials=100,
    fixed={"xgb__max_depth": 4},               # held at 4; not searched
    bounds={"xgb__n_estimators": (50, 200)},   # searched within a narrower range
)
```

Only a family's own hyperparameters may be named:

| family | searched hyperparameters (shipped range) |
|--------|-------------------------------------------|
| `prophet_xgb` | `prophet__changepoint_prior_scale` (0.01 to 0.5), `prophet__seasonality_prior_scale` (0.1 to 10), `prophet__changepoint_range` (0.4 to 0.9), `xgb__n_estimators` (50 to 500), `xgb__max_depth` (4 to 20), `xgb__learning_rate` (0.001 to 0.3), `xgb__min_child_weight` (1 to 12), `xgb__subsample` (0.6 to 1.0), `xgb__colsample_bytree` (0.5 to 1.0), `xgb__gamma` (0.001 to 5) |
| `arima` | `max_p` (1 to 5), `max_d` (0 to 2), `max_q` (1 to 5), `max_P` (0 to 3), `max_D` (0 to 1), `max_Q` (0 to 3) |

Dimensions that act only on a seasonal component are dropped when no cycle is declared.
A grid or a list of settings is not accepted. `n_trials=0`
screens the default configuration with no search, so its score carries no selection
optimism. Budgets may differ between families, but a bigger budget is a reason one
family scored better that has nothing to do with the family, so the report prints
every budget beside every score.

The cost of screening is n_trials times the number of folds per candidate, plus one
fit for the in-sample error and, when searching, one per fold for the default
configuration as a reference. The step 0 report prints the total as the sweep size.

## The screening criteria

| id | asks | statistic | default | basis |
|----|------|-----------|---------|-------|
| S1 | does it beat "same period last year"? | mean cross-validated MASE | < 1.0 | principled |
| S2 | is any fold catastrophically worse? | worst fold RMSE / median fold RMSE | <= 1.5 | convention |
| S3 | is out-of-fold error far above in-sample? | mean CV RMSE / training-fit RMSE | <= 2.0 | convention |
| S4 | seen the seasonal cycle enough times? | seasonal cycles in the smallest fold | >= 2.0 | principled |
| S5 | tuned at the distance it will be used? | fold horizon / H | 0.5 to 2.0 | convention |

S1, S3 and S4 apply by default. **Principled** means the threshold follows from what
the statistic is: a MASE of 1.0 is by definition no better than the seasonal naive
forecast, and a cycle seen fewer than twice is extrapolated rather than estimated.
**Convention** means a heuristic somebody chose. Say which is which in a methods
section, so a 2.0 does not acquire authority it does not have.

- MASE divides the model's error by the error of a seasonal naive forecast, which
  repeats the value one cycle earlier (52 rows on weekly data with an annual cycle).
  With no cycle declared, the benchmark is the previous value.
- S2 is not computable below three folds.
- S3's training-fit RMSE leaves out a differenced ARIMA's first d + D*m rows. Those
  fitted values are start-up artefacts (the first is about 0), not fits; kept, they
  would make the training fit look worse and S3 look better than it is. The record
  states how many rows were left out.
- S4 is judged on the smallest fold, because that fold contributed evidence while
  seeing the least data.
- S4 and S5 are properties of the combination, not the candidate, and are reported
  once in its header.

A criterion you deselect still prints its number; only its verdict is withheld. Select
and set them at step 0 with `set_criteria`; see
[Declaring the design](data_prep.md#criteria).

## No winner is declared

The report gives a candidate index:

```text
CANDIDATE INDEX -- read an id from here and hand it to step 2. NOT A RANKING.
  candidate_id           S1    S2    S3    S4    S5   passed
  prophet_xgb/sp1/cv1  PASS    --  FAIL  PASS    --   2/3
```

The package never picks a candidate. Candidates are comparable within a combination,
across families, because they share the same training data, folds and forecast
distance. Across cv designs the forecast distance differs, and across splits the
training data differs, so a lower error may only mean an easier task. The report
therefore shows one table per combination and states facts (which candidate has the
lowest error, which pass every applicable criterion) but never a recommendation.

A candidate that fails a criterion can still be chosen. In the quick start,
`prophet_xgb` fails S3: its error out of fold is more than twice its in-sample error,
which is typical of a flexible model that fits its training data closely. Whether that
disqualifies it is your judgment; step 2 is the test that can stop the analysis.

The record carries the **multiplicity**: how many candidates were on the table and how
many fits produced them. A choice made by eye is still a choice among that many.
Report both counts in the methods section.

## Choosing and checking

```python
check = its2s.check_selected_model(
    candidates, candidate_id="prophet_xgb/sp1/cv1", data=df,
    rationale="lowest CV error on the primary split")
```

`rationale` is an optional sentence stamped into the record. Choosing a candidate on a
split other than the primary one is allowed, and stamps
`split_chosen_after_evidence=true` into this record and every later one.

Step 2 is single use. Once it has run under a `series_label`, pass or fail, the test
window is spent and a second check under that label is refused. A failed check ends
the analysis: `fit_final_model` accepts only a passing check record, and there is no
override. The only way forward is a new declaration under a new `series_label`, and
the package then counts the earlier check, whatever the new declaration changes, as
long as your data still holds the outcomes that check was shown, and prints that
count in every report from step 2 on. See [Reading the check](diagnostics.md).
