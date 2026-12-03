# its2s

`its2s` is an open-source Python package for two-stage interrupted time series (ITS)
analysis. It estimates an event's effect on a series by forecasting the counterfactual
from pre-event data and comparing the observed series against it, in five declared
steps: declare and seal the design, screen candidate models on training data, check
one chosen model once against held-back test data, refit it, and estimate the excess.
Documentation, tutorials and reference material are on the [its2s website](https://itslab.io).

> **Preview.** This branch is a preview of the five-call workflow. The website
> (itslab.io) still describes the previous version, whose calls no longer exist here.
> Until the site is updated, read the documentation in this branch:
>
> - [Setup](docs/installation.md): install this branch into a Python environment.
> - [Quick Start](docs/quickstart.md): the five calls on simulated data.
> - [Full workflow notebook](understanding_its2s/step6_full_workflow.ipynb): the same,
>   step by step. To run it, clone the repository; it reads
>   `understanding_its2s/data/dummy_data.csv`.
> - The guide pages in [docs/](docs/): declaring the design, screening and the
>   check, reading the check, and every output file.
> - API reference: every public call's docstring, e.g. `help(its2s.declare_design)`.
>
> The notebooks in `case_studies/` have not been updated to the five-call workflow
> yet and will fail; do not run them.
>
> Some formatting on these pages (notes, warnings, tabs) is meant for the website and
> shows as plain indented text on GitHub.

## Documentation

- **[Setup](https://itslab.io/installation/)**: install the package into a Python environment.
- **[Quick Start](https://itslab.io/quickstart/)**: the five calls on simulated data.
- **[Full workflow notebook](https://itslab.io/tutorials/step6_full_workflow/)**: the same, step by step.
- **[API Reference](https://itslab.io/api/)**: public API docstrings.

## Installation quick reference

From the repository root:

```bash
conda env create -f environment.yml
conda activate its2s
```

...or, without conda, `python3 -m venv venv && source venv/bin/activate && pip install -e .`

Optional extras: `[dev]` (pytest), `[docs]` (MkDocs site), `[tutorials]`
(re-executing the notebooks in `understanding_its2s/` via
`scripts/execute_tutorials.sh`).

## The five calls

```python
import its2s

design = its2s.Design(
    df, date_col="week", outcome_col="deaths",
    event_date="2025-12-29", horizon=3, seed=42,
    output_dir="results/", series_label="heat_2025",
)
design.add_split("sp1", test_obs=52, primary=True)
design.add_cv("cv1", n_folds=3, fold_eval_obs=3)
design.add_family("prophet_xgb", n_trials=100)

declared = its2s.declare_design(design)                    # step 0: seal the design
candidates = its2s.screen_models(declared, data=df)        # step 1: screen on training data
check = its2s.check_selected_model(                        # step 2: one look at the test window
    candidates, candidate_id="prophet_xgb/sp1/cv1", data=df)
fit = its2s.fit_final_model(check, data=df)                # step 3: refit on all pre-event data
result = its2s.estimate_excess(fit, data=df)               # step 4: excess with intervals
```

The intervals step 4 reports have not been validated and are known to undercover;
every record and report labels them so.

## Getting help

Open an [issue](https://github.com/causal-its/its2s/issues) for bugs, questions, or feature requests.
