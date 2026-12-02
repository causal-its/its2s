# API Reference

The public surface of `its2s`, grouped by step. Each entry is generated from the live
docstrings in the source code. Everything here is importable from the top-level
package (`its2s.Design`, `its2s.screen_models`, and so on).

## Before declaring: explore

::: its2s.explore

## Step 0: declare the design

::: its2s.Design

::: its2s.declare_design

::: its2s.DesignRecord

::: its2s.DesignError

::: its2s.DesignWarning

::: its2s.FrozenDesignError

::: its2s.SealError

## Step 1: screen the candidates

::: its2s.screen_models

::: its2s.CandidatesRecord

::: its2s.ScreeningError

## Step 2: check the selected model

::: its2s.check_selected_model

::: its2s.CheckRecord

::: its2s.CheckError

::: its2s.CheckWarning

## Step 3: fit the final model

::: its2s.fit_final_model

::: its2s.FitRecord

::: its2s.FitError

## Step 4: estimate the excess

The intervals `estimate_excess` reports have not been validated, and they are known to
undercover. `EstimateRecord.excess_table()` returns the per-period table as a
DataFrame, the same as `04-excess_table.csv`; the `style` argument sets the figure's
colors, fonts, size and resolution.

::: its2s.estimate_excess

::: its2s.EstimateRecord

::: its2s.EstimateError

::: its2s.EstimateWarning

## Several series: derive_seed

::: its2s.derive_seed
