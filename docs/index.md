<div class="its2s-hero">
  <img src="assets/its2s_logo.svg" alt="its2s logo" class="its2s-hero-logo">
  <h1 class="its2s-hero-title">its2s</h1>
</div>

<dl class="its2s-glossary">
  <dt>
    <span class="word">its2s</span>
    <span class="ipa">/ˈɪts.tuː.ɛs/</span>
    <span class="pos">noun</span>
  </dt>
  <dd>
    <ol>
      <li>An open-source Python package for <strong>i</strong>nterrupted <strong>t</strong>ime <strong>s</strong>eries, <strong>2</strong>-<strong>s</strong>tage counterfactual analysis with moving-block bootstrap intervals, whose coverage has not been validated.</li>
      <li>A five-step workflow that declares and seals an analysis before any model is fit, screens candidate models on training data, checks one of them once on held-back data, and only then estimates the effect.</li>
    </ol>
  </dd>
</dl>

## Why `its2s`?

- **The declaration comes first.** Step 0 checks the whole analysis, shows you what you
  asked for, and seals it to disk before a single model is fit. The record predates
  the numbers it constrains, so it can show that no window was redrawn and no
  threshold moved after a result was visible.
- **The test window is spent once.** Models are chosen and tuned on the training
  window only. The one candidate you choose is checked against the test window once,
  and a failed check ends the analysis: no effect estimate can be reached from it.
- **No winner is declared for you.** Screening reports every candidate against
  stated criteria, and you choose. The choice, and how many candidates it was made
  among, are in the record.
- **Reproducible by construction.** One master seed derives every random draw, every
  record is sealed with a hash of its contents, and every step after step 0 verifies
  that the data it is given is the data that was declared.

## The five calls

| step | call | consumes | produces |
|------|------|----------|----------|
| 0 | `declare_design` | a `Design` | `DesignRecord` (`00-design.json`) |
| 1 | `screen_models` | the design record, the data | `CandidatesRecord` (`01-candidates.json`) |
| 2 | `check_selected_model` | the candidates record, one candidate id, the data | `CheckRecord` (`02-check.json`) |
| 3 | `fit_final_model` | a passing check record, the data | `FitRecord` (`03-fit.json`) and the saved model |
| 4 | `estimate_excess` | the fit record, the data | `EstimateRecord`, tables and a figure (`04-*`) |

`explore` is an optional look at the series before step 0, and `derive_seed` derives
per-series seeds from one master seed when you analyse several series.

```python
import its2s
```

## What's next?

- **[Setup](installation.md)**: install the package into a Python environment.
- **[Quick Start](quickstart.md)**: the five calls on simulated data, and choosing the horizon.
- **[Declaring the design](data_prep.md)**: the three windows, splits, folds, seasonality and sub-periods.
- **[Screening and the check](model_selection.md)**: the criteria and choosing a candidate.
- **[Reading the check](diagnostics.md)**: what step 2 tests and how to read its report.
- **[Output guide](output_guide.md)**: every file each step writes.
- **[Full workflow notebook](tutorials/step6_full_workflow.ipynb)**: the five calls in a notebook.
- **[API Reference](api.md)**: signatures and docstrings for the public API.
- **[Citation](citation.md)**: how to cite `its2s`.

## Getting help and contributing

If you have a question, feature request, or bug, please [open an issue](https://github.com/causal-its/its2s/issues).

## Contact

Maintained by: 
- Arnab Dey: [arnabxdey@gmail.com](mailto:arnabxdey@gmail.com) · [@arnabkdey on GitHub](https://github.com/arnabkdey)
- Lauren Wilner: [wilnerl@uw.edu](mailto:wilnerl@uw.edu) · [@laurenwilner on GitHub](https://github.com/laurenwilner)
