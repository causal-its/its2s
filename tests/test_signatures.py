# Description: The form of the public calls' signatures: what each takes by
#   position, and that everything after it is passed by name only, so a call
#   cannot silently bind a value to the wrong argument.
# Usage: pytest tests/test_signatures.py
# Dependencies: pytest

import inspect

import pytest

import its2s
from its2s import Design

POSITIONAL = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)

# Each callable: the arguments it takes by position, then every argument it
# takes by name only, in signature order.
CASES = {
    "declare_design": (its2s.declare_design, ["design"], []),
    "screen_models": (its2s.screen_models, ["declared", "data"], ["rerun"]),
    "check_selected_model": (its2s.check_selected_model,
                             ["candidates", "candidate_id", "data"],
                             ["rationale", "C1", "C2", "C3"]),
    "fit_final_model": (its2s.fit_final_model, ["check", "data"], ["rerun"]),
    "estimate_excess": (its2s.estimate_excess, ["fit", "data"],
                        ["sub_periods", "interval_type", "level", "n_replications",
                         "block_length", "run_label", "style"]),
    "explore": (its2s.explore, ["df", "date_col", "outcome_col", "before"],
                ["cycles", "transform", "save_to"]),
    "Design": (Design, ["data"],
               ["date_col", "outcome_col", "event_date", "horizon", "seed",
                "output_dir", "series_label", "covariate_cols"]),
    "Design.starter": (Design.starter, ["data"],
                       ["date_col", "outcome_col", "event_date", "horizon", "seed",
                        "output_dir", "series_label", "covariate_cols"]),
}


@pytest.mark.parametrize("name", list(CASES))
def test_positional_then_keyword_only(name):
    func, positional, keyword_only = CASES[name]
    params = list(inspect.signature(func).parameters.values())
    assert [p.name for p in params if p.kind in POSITIONAL] == positional
    assert [p.name for p in params
            if p.kind == inspect.Parameter.KEYWORD_ONLY] == keyword_only
    assert all(p.kind in POSITIONAL or p.kind == inspect.Parameter.KEYWORD_ONLY
               for p in params), "no *args or **kwargs"


def test_design_covariates_default_to_none():
    param = inspect.signature(Design).parameters["covariate_cols"]
    assert param.default is None


def test_design_and_starter_agree():
    # The starter is the constructor plus three calls; the two cannot disagree
    # on what they take.
    def shape(func):
        return [(p.name, p.kind, p.default)
                for p in inspect.signature(func).parameters.values()]
    assert shape(Design) == shape(Design.starter)
