# understanding_its2s

Explanatory notebooks for the `its2s` package. They run against the packaged dummy
series in `data/dummy_data.csv`: daily, 2018-01-01 to 2022-04-25, with a simulated
event on 2022-03-15 that adds exactly 8 per day for 42 days, so the true excess is
known. `data/generate_dummy_data.py` regenerates it deterministically.

## Notebooks

| Notebook | What it covers |
|----------|----------------|
| `step6_full_workflow.ipynb` | One complete analysis through the five calls: `explore`, then `declare_design`, `screen_models`, `check_selected_model`, `fit_final_model` and `estimate_excess`, reading each step's report, and comparing the estimate with the known truth. |

The notebook is published on the documentation site under Tutorials. Further notebooks
will be added once the interval method is rebuilt and validated.

## Running the notebooks

The notebooks assume `its2s` is installed in the active environment (`pip install -e .`
from the repository root). Run them from this directory: each writes its results under
`results/` here. `scripts/execute_tutorials.sh`, run from the repository root, executes
them in place with their outputs stored.
