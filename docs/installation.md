# Installation and setup
### Installation

!!! note "Preview: install from GitHub"
    `its2s` is not yet on PyPI. The five-call workflow these pages describe is on the
    `feat/workflow-api-07-retire` branch of the GitHub repository, and that is what
    you install for now. You need Python 3.10 or later and `git`.

**Install with pip:**

```bash
pip install "its2s @ git+https://github.com/causal-its/its2s.git@feat/workflow-api-07-retire"
```

Use a fresh virtual environment or conda environment, so the install does not
change packages other projects depend on.

> **macOS with pip: install libomp first.** XGBoost's pip wheels for macOS need the
> OpenMP runtime, which macOS does not ship. Without it `import its2s` fails with
> "XGBoost Library (libxgboost.dylib) could not be loaded". Install it once with
> [Homebrew](https://brew.sh): `brew install libomp`. The conda route below installs
> it for you.

> **First import**: the first `import its2s` in a new environment takes about 20
> seconds; later imports take under a second. Prophet may print "Importing plotly
> failed. Interactive plots will not work." This is harmless: `its2s` draws its
> figures with matplotlib and does not use plotly.

> **NeuralProphet is withheld in this release.** Its prediction routine reads the
> observed outcomes of the window it forecasts, so every score and every excess it
> would produce is contaminated (GitHub issue #53). Declaring it is an error at step 0,
> and steps 1 to 4 refuse a record that names it. The `[neural]` extra still exists so
> the family's code can be developed, but installing it adds nothing a release user can
> run. It returns when the issue is fixed.

> **setuptools pin**: The package pins `setuptools>=68,<71` because NeuralProphet uses
> `pkg_resources`, which was removed in setuptools 71+. If you see import errors related
> to `pkg_resources`, check your setuptools version.

You can also build `its2s` from source. Choose your environment manager:

=== "Conda"
    ```bash
    git clone https://github.com/causal-its/its2s.git
    cd its2s
    git checkout feat/workflow-api-07-retire
    conda env create -f environment.yml
    conda activate its2s
    ```

    This creates a conda environment named `its2s` and installs the package in editable mode automatically.

=== "venv"
    ```bash
    git clone https://github.com/causal-its/its2s.git
    cd its2s
    git checkout feat/workflow-api-07-retire
    python3 -m venv venv
    source venv/bin/activate
    pip install -e .
    ```

    On macOS, run `brew install libomp` first (see above). On Windows, replace `source venv/bin/activate` with `venv\Scripts\activate`.

*NOTE: We highly recommend you use the **same environment** whenever you run scripts. After setup, your working directory can be anywhere; imports work because `its2s` is installed into that environment.*
