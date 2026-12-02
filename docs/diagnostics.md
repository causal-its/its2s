# Reading the check

Step 2, `check_selected_model`, is the one test in the workflow that can stop the
analysis. It takes the candidate you chose at step 1 and asks whether it forecasts
data it has never seen about as well as screening said it would. This page describes
what it tests and how to read its report.

## What step 2 tests

The test window is the only pre-event data on which no choice was made: screening
never saw it. Step 2 looks at it once.

It does not forecast the whole test window in one shot. Instead it forecasts H steps
ahead from each of several **origins** inside the test window, sealed at step 0. At
each origin it refits the candidate, with its hyperparameters exactly as sealed, on
every observation before that origin, and scores the next H observations. Each origin
is a rehearsal of what steps 3 and 4 will do once for real: fit on everything before a
date and forecast H steps past it.

- The first origin is the end of the training window, so its fit contains no test
  data.
- The last origin is H before the end of the test window, so its fit is the closest
  rehearsal of step 3.
- One origin is the **event-phase origin**: the latest test-window date at the same
  point in the seasonal cycle as the event, because the forecast that matters is made
  at that phase.

What the errors describe is the **procedure**: the candidate as fit at each origin on
the rows before it. Step 3 fits once more on every pre-event row and is not scored;
its forecast error cannot be known, by design.

## The check criteria

| id | asks | statistic | default | basis |
|----|------|-----------|---------|-------|
| C1 | does it beat "same period last year"? | mean MASE across origins | < 1.0 | principled |
| C2 | did error blow up out of sample? | mean RMSE across origins / step 1 tuning metric | <= 1.5 | convention |
| C3 | is any origin catastrophically worse? | worst origin RMSE / median origin RMSE | <= 1.5 | convention |

All three apply by default, and the verdict is PASS only if every selected criterion
passes.

- **C1** is the same question as S1, asked on unseen data: is the model better than
  repeating last year's value?
- **C2** divides the error on unseen data by the cross-validated error the candidate
  was selected on. It measures selection optimism directly: a search that found a
  setting which happened to suit the training folds shows up here as a ratio well
  above 1. Both numbers are forecasts at about H, which is what makes the ratio
  meaningful.
- **C3** asks whether one origin is far worse than the others, as S2 does across
  folds.

No percentage-error criterion ships, because percentage error is undefined or
explosive on count series with small or zero values.

Thresholds are set at step 0 with `set_criteria`, and may be overridden at step 2 for
the check criteria only:

```python
check = its2s.check_selected_model(
    candidates, candidate_id="prophet_xgb/sp1/cv1", data=df, C3=2.0)
```

Every override is stamped beside the threshold it replaced and printed in the report.
`C1=None` deselects a criterion; at least one must stay selected.

## Reading the report

The quick start's check report, abridged:

```text
  candidate          prophet_xgb/sp1/cv1
  VERDICT            PASS
  rationale          none given
  prior checks on this data   0
  The test window of this label is now SPENT.

CHECK CRITERIA                                   value   threshold    set by   verdict
  C1  mean MASE across origins                   0.695   < 1.0        default  PASS
  C2  mean origin RMSE / step 1 CV RMSE          1.207   <= 1.5       default  PASS
  C3  worst origin RMSE / median origin RMSE     1.416   <= 1.5       default  PASS

ORIGINS  (4 origins, each fit on every row before it and forecast H = 3 rows)
    origin       fit span                    n        RMSE        MAE     MASE
  1 2024-12-30   2021-01-04 .. 2024-12-23   208       10.86       8.69    0.550  event phase
  2 2025-04-21   2021-01-04 .. 2025-04-14   224        9.81       9.43    0.593
  3 2025-08-18   2021-01-04 .. 2025-08-11   241       14.27       9.74    0.627
  4 2025-12-08   2021-01-04 .. 2025-12-01   257       17.79      15.58    1.010
  maximum seasonal gap 0.33: the largest share of the cycle no origin tests
```

How to read it:

- **The verdict is taken on the mean across origins.** Read the origins too. Here the
  last origin, the closest rehearsal of the final fit, has a MASE of 1.01, no better
  than the seasonal naive forecast. The verdict still passes; whether that origin
  worries you is a judgment the report leaves to you, and is worth stating in a paper.
- **C2 near 1** means the candidate forecasts unseen data about as well as its
  cross-validation said. Well above 1 means screening was optimistic.
- **The event-phase origin** is the rehearsal at the same point in the cycle as the
  event. A poor score there matters more than its share of the mean suggests.
- **The maximum seasonal gap** is the largest share of the seasonal cycle that no
  origin tests. Above 0.5 is warned about at step 0: a large part of the year is
  unrehearsed.
- **Prior checks on this data** counts earlier check records, under the same
  `output_dir`, that were shown the same outcomes: an earlier check counts when
  your data still holds the dates of its test window with identical outcome
  values. Adding a covariate, renaming a column, dropping early rows or changing
  the horizon or the splits does not hide it. A revised download that changes an
  outcome value inside that earlier test window does not match, so that check is
  not counted; say so yourself if it applies. A second check after a failed one is
  weaker evidence than the first, and the count says how many there were.
- **The multiplicity** from step 1 is repeated: how many candidates the choice was
  made among, and how many fits produced them. Report both counts.

## When the check fails

A FAIL is returned as a record, not raised as an error, and the analysis stops there.
`fit_final_model` accepts only a passing check record, so no effect estimate can be
reached from a failed check, and there is no argument to proceed anyway: an
overridable honesty check would not be one.

Single use is enforced. Once step 2 has run under a `series_label`, pass or fail, its
test window is spent, and a second call under that label is refused.

The only way forward is to change the design and declare it again under a new
`series_label`. Before you do, read why it failed:

- **C1 fails**: the model is no better than repeating last year. Consider whether the
  series has the seasonal structure you declared, whether a simpler family would do,
  or whether the training window is too short to learn the cycle.
- **C2 fails**: screening was optimistic. The search may have tuned to the folds; a
  smaller budget, `n_trials=0`, or narrower `bounds` reduce how much the search can
  overfit.
- **C3 fails**: one stretch of the test window is far harder than the rest. Look at
  which origin, and at what happened in the series there.

The test window has now been seen, and a redeclaration cannot make it unseen. The
package counts the earlier check and prints that count in every report from step 2
on, so a reader can see that the analysis that went forward was not the first.

## After the check: the final fit and the figure

`fit_final_model` refits the candidate once on the training and test windows together,
so the forecast starts from the observation before the event. Nothing is forecast or
scored there. `estimate_excess` then forecasts the post-event window.

The step 4 figure, `04-counterfactual.png`, shows the observed series throughout and
the counterfactual forecast with its interval over the post-event window only. It
draws no fitted line over the pre-event data: an in-sample fit's closeness to the
observations is not evidence that the forecast is right, and step 2 is where that
evidence comes from. The test window is shaded and labelled "test (used in the final
fit)".

!!! warning "Intervals are not validated"
    The coverage of the intervals step 4 reports has not been validated, and they are
    known to undercover. The bootstrap draws noise from the in-sample residuals, which
    understate forecast error, especially for `prophet_xgb`, and for differenced ARIMA
    at long horizons. See the [output guide](output_guide.md#the-intervals).
