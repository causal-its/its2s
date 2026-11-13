# Description: The package's public surface after the old one-call path was
#   removed: exactly the five workflow calls, their records, errors and
#   warnings, plus explore and derive_seed; every retired name and deleted
#   module is gone, so old code fails at import rather than running.
# Usage: pytest tests/test_public_surface.py
# Dependencies: pytest

import importlib

import pytest

import its2s

PUBLIC = {
    "__version__",
    "Design", "declare_design", "DesignError", "DesignWarning",
    "FrozenDesignError", "SealError", "DesignRecord",
    "explore",
    "screen_models", "CandidatesRecord", "ScreeningError",
    "check_selected_model", "CheckRecord", "CheckError", "CheckWarning",
    "fit_final_model", "FitRecord", "FitError",
    "estimate_excess", "EstimateRecord", "EstimateError", "EstimateWarning",
    "derive_seed",
}

# Names the package exported before the five calls replaced the one-call path.
RETIRED = ["run_single_its", "run_batch", "load_config", "time_series_cv",
           "compare_models", "tune_model", "TuningResult", "calc_ate_summary"]

# Names removed from modules that otherwise survive.
RETIRED_IN_MODULE = [
    ("its2s.metrics.excess", "calculate_excess"),
    ("its2s.metrics.excess", "calc_ate_summary"),
    ("its2s.metrics.excess", "ExcessResult"),
    ("its2s.metrics.excess", "validate_excess_periods"),
    ("its2s.bootstrap.mbb", "MovingBlockBootstrap"),
    ("its2s.seasonality", "legacy_seasonality"),
    ("its2s.seasonality", "resolve_arima_m"),
    ("its2s.seasonality", "report_auto_yearly_resolution"),
    ("its2s.metrics.error_metrics", "resolve_metrics_seasonality"),
    ("its2s.frequency", "dominant_seasonal_period"),
]

DELETED_MODULES = [
    "its2s.pipeline", "its2s.batch", "its2s.batch.runner", "its2s.compare",
    "its2s.tuning", "its2s.cross_validation", "its2s.data_prep",
    "its2s.settings", "its2s.validation", "its2s.diagnostics",
    "its2s.outputs.plots", "its2s.outputs.tables",
    "its2s.outputs.diagnostic_plots", "its2s.bootstrap.base",
    "its2s.bootstrap.block_length",
]


def test_all_is_exactly_the_public_surface():
    assert set(its2s.__all__) == PUBLIC
    assert len(its2s.__all__) == len(PUBLIC)


@pytest.mark.parametrize("name", sorted(PUBLIC))
def test_each_public_name_imports(name):
    assert getattr(its2s, name) is not None


@pytest.mark.parametrize("name", RETIRED)
def test_retired_name_is_gone(name):
    assert not hasattr(its2s, name)
    with pytest.raises(ImportError):
        exec(f"from its2s import {name}", {})


@pytest.mark.parametrize("module, name", RETIRED_IN_MODULE)
def test_retired_name_is_gone_from_its_module(module, name):
    assert not hasattr(importlib.import_module(module), name)


@pytest.mark.parametrize("module", DELETED_MODULES)
def test_deleted_module_does_not_import(module):
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(module)


def test_derive_seed_is_exported_with_its_pinned_value():
    from its2s.seeds import derive_seed
    assert its2s.derive_seed is derive_seed
    assert its2s.derive_seed(42, "series_a") == 2976165223
