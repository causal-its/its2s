# FAQ

## Installation and setup

**Prophet is hanging on first import. What is happening?**

Prophet compiles a Stan model the first time it is imported. This compilation step
takes approximately 5–10 minutes and only happens once per environment. Subsequent
imports are fast. If the hang persists beyond 15 minutes, check that CmdStan installed
correctly: `import cmdstanpy; cmdstanpy.cmdstan_path()`.

---

**I get an XGBoost error about `libomp.dylib` not loaded on macOS with conda.**

This affects Intel Mac users who install the package via the conda path in the
[Setup guide](installation.md). The conda environment uses `pip install -e .` to
install dependencies, and the pip-distributed XGBoost binary on Intel Macs links
against OpenMP at a Homebrew path (`/usr/local/opt/libomp/`) that conda environments
cannot see. Running `brew install libomp` does not fix it — Homebrew and conda manage
libraries independently, and the library ends up in a location the conda environment
never searches.

After hitting the error, replace the pip-installed XGBoost with the conda-forge build,
which bundles OpenMP internally:

```bash
conda install -c conda-forge xgboost
```

If that does not resolve it, install OpenMP directly into the conda environment:

```bash
conda install -c conda-forge "libcxx<17"
```

Note: this issue does not affect Apple Silicon (M-series) Macs or users following the
`venv`-based installation path.

---

**Can I use NeuralProphet?**

Not in this release. NeuralProphet's prediction routine reads the observed outcomes of
the window it forecasts, so every score and every excess it would produce is
contaminated (GitHub issue #53). Declaring it is an error at step 0 that prints this
reason, and steps 1 to 4 refuse any record that names it. The `[neural]` extra still
installs it, so the family's code can be developed, but nothing a release user runs can
use it. It returns when the defect is fixed.

---

**I get an error about `pkg_resources` not found.**

The package pins `setuptools>=68,<71` because NeuralProphet uses `pkg_resources`,
which was removed in setuptools 71+. Check your setuptools version:

```bash
pip show setuptools
```

If it is 71 or higher, downgrade: `pip install "setuptools>=68,<71"`.

---

## Moving from earlier versions

**Where did `run_single_its` go? What replaces each old name?**

Earlier versions ran the whole analysis in one call. That shape computed the effect
estimate before you had decided whether the model was any good, and gave the held-back
data no protected role. It is retired, along with every other name of the old public
surface. None survives as a wrapper.

| old name | what replaces it |
|----------|------------------|
| `run_single_its` | the five calls: `declare_design`, `screen_models`, `check_selected_model`, `fit_final_model`, `estimate_excess` |
| `run_batch` | a loop you write over the five calls; see "How do I analyse several series?" below |
| `compare_models` | `screen_models`, which scores every declared family on the same folds and declares no winner |
| `tune_model`, `TuningResult` | the search inside `screen_models`, set by `add_family(..., n_trials=, fixed=, bounds=)` |
| `time_series_cv` | the folds of `add_cv`; every fold's numbers are in the candidates record |
| `prepare_splits` | `add_split`; the resolved windows are in the step 0 report |
| `load_config`, `config_path`, `params.yaml` | the `Design` methods, the step arguments, and the `style` argument of step 4 |
| `calc_ate_summary` | `EstimateRecord.excess_table()` and `04-excess_table.csv` |
| "holdout" | the **post-event** window; the window before the event that checks the model is the **test** window |

---

**What happened to `config_overrides`?**

The YAML configuration file and `config_overrides` are retired. Everything they carried
is now one of three things: a declaration on the `Design` object (windows, folds,
seasonality, families and their search, criteria, origins, sub-periods), an argument to
a step (`estimate_excess`'s `level`, `n_replications`, `block_length`,
`interval_type`), or the `style` argument of step 4 for the figure. A second channel for
declaring the same thing would be a second place for an undeclared choice to hide.

---

## Running the analysis

**How do I know if my counterfactual is credible?**

That is what step 2 is for. It checks the chosen candidate against the test window,
data no choice was made on, by forecasting H steps from several origins, and stops the
analysis if the forecasts are not good enough. Read its report, not just its verdict:
see [Reading the check](diagnostics.md). The step 4 figure deliberately draws no fitted
line before the event, because an in-sample fit's closeness to the data is not evidence
that the forecast is right.

---

**How do I analyse several series?**

Write the loop yourself. There is no batch call, because the package declares no winner
at step 1: a batch call would have to choose a candidate for each series automatically,
and a failed check, which must stop that series, cannot be honoured inside a parallel
map. The recipe:

1. Give each series its own `series_label`, and its own seed derived from one master
   seed with `derive_seed`, so the analyses are reproducible and independent.
2. Declare and screen every series.
3. Read each candidates report and choose a candidate per series.
4. Check, fit and estimate each series.
5. Report every verdict, including the failures.

```python
MASTER_SEED = 2026
records = {}
for name, frame in series.items():          # e.g. {"region_a": df_a, ...}
    design = its2s.Design(
        frame, date_col="week", outcome_col="deaths",
        event_date="2025-12-29", horizon=3,
        seed=its2s.derive_seed(MASTER_SEED, name),
        output_dir="results/", series_label=f"heat_2025_{name}",
    )
    design.add_split("sp1", test_obs=52, primary=True)
    design.add_cv("cv1", n_folds=3, fold_eval_obs=3)
    design.add_family("prophet_xgb", n_trials=100)
    declared = its2s.declare_design(design)
    records[name] = its2s.screen_models(declared, data=frame)

# Read each candidates report, then choose one id per series.
chosen = {"region_a": "prophet_xgb/sp1/cv1", "region_b": "prophet_xgb/sp1/cv1"}

verdicts = {}
for name, candidate_id in chosen.items():
    frame = series[name]
    check = its2s.check_selected_model(records[name], candidate_id=candidate_id,
                                       data=frame)
    verdicts[name] = check.verdict
    if check.verdict == "PASS":
        fit = its2s.fit_final_model(check, data=frame)
        its2s.estimate_excess(fit, data=frame)
```

A series whose check fails has no effect estimate. Report it as a failed check, not by
leaving it out: dropping the series whose models did not hold up selects the results.

---

**What block length does the bootstrap use?**

`block_length="auto"`, the default, resolves to a fixed 14 observations, whatever the
sampling interval: 14 days on daily data, 14 weeks on weekly. It is not adapted to the
series. An integer sets it explicitly:

```python
result = its2s.estimate_excess(fit, data=df, block_length=8, run_label="block8")
```

Automatic block-length selection is planned together with a rebuild of the interval
method. Until then, intervals are labelled not validated whatever the block length;
see [the intervals](output_guide.md#the-intervals).

---

**My bootstrap reports failed replications.**

A replication fails when the model cannot be refit on one of the resampled series. The
estimate record lists the failures and the report counts them; step 4 raises only if
every replication failed. Many failures usually mean the pre-event series is short
relative to the model, or contains extreme values that make refitting unstable.

---

**Can I use weekly, monthly or quarterly data?**

Yes. The sampling interval is read from the date column, which must be a regular grid
with no gaps or duplicate dates. Seasonality is declared in calendar terms (`annual`,
`weekly`), and the package derives the period in observations from the sampling
interval: annual is 52.18 on weekly data, 12 on monthly, 4 on quarterly. Everything you
declare in observations (`horizon`, `test_obs`, `fold_eval_obs`, `block_length`) counts
rows of the series, not days.

Seasonal ARIMA on weekly data (m = 52) is much slower to search than on monthly data.

---

**What is the minimum series length?**

There is no fixed minimum; step 0 tells you, before any fit, whether your declaration
fits the series. In practice the series must support:

- a smallest fold that covers at least two seasonal cycles (criterion S4); with an
  annual cycle that means more than two years of training data before the first fold's
  cut;
- a test window of at least the number of check origins times H (four origins at H = 3
  need twelve observations);
- a post-event window of at least H observations.

---

**Why is yearly seasonality not switched on or off by the length of my data?**

Because you declare it. Earlier versions let the model decide from the length of its
own training data whether to fit an annual cycle, so the shortest folds in
cross-validation could fit a different model from the final one. Now
`set_seasonality` fixes the seasonal structure of every fit in the analysis: each fold,
each check origin and the final fit carry exactly the declared cycles. Whether the
shortest fits have seen the cycle often enough is what criterion S4 reports at step 0.

---

## Data

**I have missing values in my outcome or a covariate.**

Missing values, and missing time points, are an error at step 0. The package does not
drop or interpolate them, because either choice changes the series the counterfactual
is built from without the intervals knowing it. Impute before declaring, if
appropriate, and state the method; the intervals do not include the imputation's
uncertainty.

---

**My covariate is missing in part of the post-event window.**

Covariates must be present on every row, including the whole post-event window, because
the counterfactual forecast needs their values there. Shorten the horizon to the period
for which the covariate is available, drop the covariate, or fill it from a source
outside the package.
