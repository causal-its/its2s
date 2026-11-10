# Description: Unit tests for the nested-dict merge in its2s.records, which
#   lays a family's chosen settings over its defaults: a nested override
#   replaces only the keys it names, and neither input is changed.
# Usage: pytest tests/test_records.py
# Dependencies: pytest, its2s

import copy

from its2s.records import _deep_merge


class TestDeepMerge:

    def test_nested_override_keeps_sibling_keys(self):
        base = {"arima": {"max_p": 5, "max_d": 2}, "bootstrap": {"n_sim": 10}}
        merged = _deep_merge(base, {"arima": {"max_p": 3}})
        assert merged["arima"]["max_p"] == 3
        assert merged["arima"]["max_d"] == 2  # preserved
        assert merged["bootstrap"] == {"n_sim": 10}

    def test_new_key_is_added(self):
        assert _deep_merge({"a": 1}, {"b": {"c": 2}}) == {"a": 1, "b": {"c": 2}}

    def test_inputs_are_not_changed(self):
        base = {"prophet": {"changepoint_prior_scale": 0.05}}
        override = {"prophet": {"seasonality_prior_scale": 1.0}}
        before = (copy.deepcopy(base), copy.deepcopy(override))
        merged = _deep_merge(base, override)
        merged["prophet"]["changepoint_prior_scale"] = 0.99
        assert (base, override) == before
