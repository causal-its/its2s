# Description: Unit tests for its2s.search: the Latin hypercube sampler that
#   draws step 1's search settings (sample_settings) and the conversion of
#   double-underscore keys into nested parameter dicts (nest_params).
# Usage: pytest tests/test_search.py
# Dependencies: pytest, numpy, its2s

import numpy as np

from its2s.models.families import FAMILIES
from its2s.search import nest_params, sample_settings


class TestSampleSettings:
    def test_shape(self):
        space = FAMILIES["arima"].search_space
        trials = sample_settings(space, 10, seed=0)
        assert len(trials) == 10
        assert all(set(t.keys()) == set(space.keys()) for t in trials)

    def test_bounds_respected(self):
        for model_name, space in ((n, f.search_space) for n, f in FAMILIES.items()):
            trials = sample_settings(space, 20, seed=42)
            for trial in trials:
                for key, (low, high, dtype, scale) in space.items():
                    val = trial[key]
                    assert val >= low, f"{model_name}.{key}: {val} < {low}"
                    assert val <= high, f"{model_name}.{key}: {val} > {high}"

    def test_int_dtype_produces_integers(self):
        space = FAMILIES["arima"].search_space
        trials = sample_settings(space, 20, seed=1)
        for trial in trials:
            for key, (_, _, dtype, _) in space.items():
                if dtype == "int":
                    assert isinstance(trial[key], int), f"{key} should be int"

    def test_log_scale_not_linear(self):
        # learning_rate in prophet_xgb is log-scaled; values should not be
        # uniformly spread in linear space (i.e., more mass near the lower end)
        space = {"learning_rate": (0.001, 0.3, "float", "log")}
        trials = sample_settings(space, 200, seed=7)
        vals = [t["learning_rate"] for t in trials]
        # If log-uniform, median should be much closer to 0.001 than to 0.3
        # geometric midpoint = sqrt(0.001 * 0.3) ~ 0.017
        assert np.median(vals) < 0.1, "log-scale median should be well below linear midpoint"

    def test_reproducible_with_same_seed(self):
        space = FAMILIES["prophet_xgb"].search_space
        t1 = sample_settings(space, 10, seed=99)
        t2 = sample_settings(space, 10, seed=99)
        for a, b in zip(t1, t2):
            assert a == b

    def test_key_order_does_not_change_the_draw(self):
        # The seal ignores key order, so the draw must too: a record whose
        # space was re-serialised with sorted keys keeps its seal and must
        # screen to the same candidates.
        space = FAMILIES["prophet_xgb"].search_space
        reordered = dict(reversed(list(space.items())))
        assert list(reordered) != list(space)
        assert sample_settings(space, 10, seed=7) == sample_settings(reordered, 10, seed=7)

    def test_different_seeds_differ(self):
        space = FAMILIES["arima"].search_space
        t1 = sample_settings(space, 10, seed=1)
        t2 = sample_settings(space, 10, seed=2)
        # At least one param in at least one trial should differ
        any_diff = any(
            t1[i][k] != t2[i][k]
            for i in range(len(t1))
            for k in t1[i]
        )
        assert any_diff


class TestNestParams:
    def test_nested_keys_split_correctly(self):
        flat = {"xgb__max_depth": 8, "xgb__learning_rate": 0.05}
        result = nest_params(flat)
        assert result == {"xgb": {"max_depth": 8, "learning_rate": 0.05}}

    def test_multiple_sections(self):
        flat = {
            "prophet__changepoint_prior_scale": 0.1,
            "xgb__n_estimators": 200,
        }
        result = nest_params(flat)
        assert result["prophet"] == {"changepoint_prior_scale": 0.1}
        assert result["xgb"] == {"n_estimators": 200}

    def test_flat_keys_unchanged(self):
        flat = {"max_p": 3, "max_d": 1}
        result = nest_params(flat)
        assert result == {"max_p": 3, "max_d": 1}

    def test_mixed_flat_and_nested(self):
        flat = {"max_p": 2, "xgb__max_depth": 6}
        result = nest_params(flat)
        assert result["max_p"] == 2
        assert result["xgb"]["max_depth"] == 6

    def test_empty_input(self):
        assert nest_params({}) == {}
