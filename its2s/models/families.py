# Description: The fixed map of shipped model families. Each FamilySpec holds a family's name, status, default parameters,
#   search space and class location. Importing this module imports none of
#   prophet, pmdarima or neuralprophet, so a declaration can be checked before
#   any heavy import or fit.
# Usage: from its2s.models.families import get_family, arima_period
# Dependencies: none (stdlib only)

import importlib
import math
import numbers
import warnings
from dataclasses import dataclass, field

# Search spaces: param_name -> (low, high, dtype, scale)
# These are the tuning ranges used by the Latin hypercube sampler. They are
# independent of a family's defaults, which are the fixed (non-tuning) values.
#   dtype : "int" or "float"
#   scale : "linear" or "log" (log produces a log-uniform distribution)
#
# Params prefixed "section__" are nested into {"section": {param: value}} in the
# model config dict before injection via config_overrides.
#
# NOTE on ARIMA: the R reference tunes fixed ARIMA orders (p,d,q,P,D,Q). The Python
# ARIMAModel uses pmdarima.auto_arima, which accepts upper bounds (max_p, max_d, etc.)
# and selects the best order within those bounds. Tuning these bounds controls the
# search space available to auto_arima rather than selecting a fixed order -- a
# methodological difference from the R implementation that should be noted in
# any downstream reporting.

_ARIMA_SPACE = {
    "max_p": (1, 5, "int", "linear"),
    "max_d": (0, 2, "int", "linear"),
    "max_q": (1, 5, "int", "linear"),
    "max_P": (0, 3, "int", "linear"),
    "max_D": (0, 1, "int", "linear"),
    "max_Q": (0, 3, "int", "linear"),
}

_NEURALPROPHET_SPACE = {
    # n_lags bounds are OBSERVATION counts (7..30 rows), not calendar days.
    "n_lags":          (7,     30,   "int",   "linear"),
    "epochs":          (50,    200,  "int",   "linear"),
    "learning_rate":   (0.001, 0.1,  "float", "log"),
    "batch_size":      (16,    128,  "int",   "linear"),
}

# Mirrors R phxgb: 3 Prophet params + 7 XGBoost params = 10 total (R had 11,
# including growth=linear and seasonality_yearly=TRUE which are fixed here).
_PROPHET_XGB_SPACE = {
    "prophet__changepoint_prior_scale": (0.01,  0.5,  "float", "log"),
    "prophet__seasonality_prior_scale": (0.1,   10.0, "float", "log"),
    "prophet__changepoint_range":       (0.4,   0.9,  "float", "linear"),
    "xgb__n_estimators":                (50,    500,  "int",   "linear"),
    "xgb__max_depth":                   (4,     20,   "int",   "linear"),
    "xgb__learning_rate":               (0.001, 0.3,  "float", "log"),
    "xgb__min_child_weight":            (1,     12,   "int",   "linear"),
    "xgb__subsample":                   (0.6,   1.0,  "float", "linear"),
    "xgb__colsample_bytree":            (0.5,   1.0,  "float", "linear"),
    "xgb__gamma":                       (0.001, 5.0,  "float", "log"),
}

# The values each dimension can take at all, whatever its search range:
# (low, high, low included, high included); None leaves that side open.
# A fixed value or bound outside them would seal and then fail every fit.
# ARIMA's orders may be 0, since the family clips each start order to its
# maximum.
_DOMAINS = {
    **{name: (0, None, True, False) for name in _ARIMA_SPACE},
    "n_lags": (0, None, True, False),
    "epochs": (1, None, True, False),
    "learning_rate": (0, None, False, False),
    "batch_size": (1, None, True, False),
    "prophet__changepoint_prior_scale": (0, None, False, False),
    "prophet__seasonality_prior_scale": (0, None, False, False),
    "prophet__changepoint_range": (0, 1, False, True),
    "xgb__n_estimators": (1, None, True, False),
    "xgb__max_depth": (1, None, True, False),
    "xgb__learning_rate": (0, 1, False, True),
    "xgb__min_child_weight": (0, None, True, False),
    "xgb__subsample": (0, 1, False, True),
    "xgb__colsample_bytree": (0, 1, False, True),
    "xgb__gamma": (0, None, True, False),
}


def _domain_text(name):
    low, high, low_in, high_in = _DOMAINS[name]
    if high is None:
        return f"{'at least' if low_in else 'above'} {low}"
    return (f"{'from' if low_in else 'above'} {low} "
            f"{'up to and including' if high_in else 'below'} {high}")


def _check_number(name, value, what):
    """A fixed value or bound must be a finite real number; ValueError
    otherwise, so step 0 lists it rather than crashing."""
    if not (isinstance(value, numbers.Real) and not isinstance(value, bool)):
        raise ValueError(f"{name}: {what} {value!r} is not a number.")
    if not math.isfinite(value):
        raise ValueError(f"{name}: {what} {value!r} is not finite.")


def _check_domain(name, value, what):
    """...and lie in the values the dimension can take at all."""
    low, high, low_in, high_in = _DOMAINS[name]
    if (value < low or (value == low and not low_in)
            or (high is not None and (value > high or (value == high and not high_in)))):
        raise ValueError(f"{name}: {what} {value!r} is outside the values it can take "
                         f"({_domain_text(name)}).")


# Dimensions that act only on a seasonal component; they are dropped from the
# space when no cycle is declared, since they have nothing to act on.
_SEASONAL_ONLY = {"prophet__seasonality_prior_scale", "max_P", "max_D", "max_Q"}


@dataclass(frozen=True)
class FamilySpec:
    """Everything about a model family that is known without importing it.

    defaults hold the family's fixed parameters only. Seasonal structure is
    never a parameter: it comes from the analysis' Seasonality.
    """

    name: str
    status: str                       # "available" | "withheld"
    withheld_reason: str | None
    withheld_issue: int | None
    defaults: dict
    search_space: dict
    starter_n_trials: int             # matches the R reference grid sizes
    class_path: tuple                 # (module, class name), imported on demand
    # Where the family's own random seed goes in its nested params, or None
    # when nothing in its fit draws at random. Step 1 sets it to each
    # candidate's derived seed; the old run path leaves the library default.
    seed_param: tuple | None = None


FAMILIES = {
    "prophet_xgb": FamilySpec(
        name="prophet_xgb",
        status="available",
        withheld_reason=None,
        withheld_issue=None,
        defaults={
            # seasonality_prior_scale and changepoint_range at Prophet's own
            # defaults, so an untuned fit is unchanged by their wiring (#76).
            "prophet": {"changepoint_prior_scale": 0.05,
                        "seasonality_prior_scale": 10.0,
                        "changepoint_range": 0.8},
            "xgb": {"n_estimators": 300, "max_depth": 6, "learning_rate": 0.05,
                    "subsample": 0.8, "colsample_bytree": 0.8,
                    "min_child_weight": 3, "gamma": 1.0},
        },
        search_space=_PROPHET_XGB_SPACE,
        starter_n_trials=100,
        class_path=(".prophet_xgb", "ProphetXGBHybridModel"),
        # XGBoost subsamples rows and columns for each tree.
        seed_param=("xgb", "random_state"),
    ),
    "arima": FamilySpec(
        name="arima",
        status="available",
        withheld_reason=None,
        withheld_issue=None,
        # max_P, max_D, max_Q at auto_arima's own defaults, so an untuned fit
        # is unchanged by their wiring.
        defaults={"max_p": 5, "max_d": 2, "max_q": 5,
                  "max_P": 2, "max_D": 1, "max_Q": 2,
                  "stepwise": True, "suppress_warnings": True},
        search_space=_ARIMA_SPACE,
        starter_n_trials=100,
        class_path=(".arima", "ARIMAModel"),
    ),
    "neuralprophet": FamilySpec(
        name="neuralprophet",
        status="withheld",
        withheld_reason=("its prediction routine consumes the observed outcomes "
                         "of the window it forecasts, so every score and every "
                         "excess it produces is contaminated"),
        withheld_issue=53,
        # n_lags is in OBSERVATIONS, not days: two weeks on daily data, 14
        # weeks on weekly (GH #59).
        defaults={"n_lags": 14, "learning_rate": 0.01, "epochs": 100,
                  "batch_size": 64},
        search_space=_NEURALPROPHET_SPACE,
        starter_n_trials=75,
        class_path=(".neuralprophet", "NeuralProphetModel"),
    ),
}


def get_family(name):
    """Return the FamilySpec for name; an unknown name raises, listing the three."""
    try:
        return FAMILIES[name]
    except KeyError:
        raise ValueError(
            f"Unknown model family {name!r}. Known families: {list(FAMILIES)}."
        ) from None


def load_family_class(name):
    """Import and return the class of family name.

    Raises ImportError naming the family when its library is missing.
    """
    module_path, class_name = get_family(name).class_path
    try:
        module = importlib.import_module(module_path, package=__package__)
    except ImportError as e:
        raise ImportError(
            f"Model '{name}' is not available because a required "
            f"dependency could not be imported: {e}. "
            f"Check that all dependencies for this model are installed."
        ) from e
    return getattr(module, class_name)


# Relative rounding of a declared period beyond which m is reported as far
# from an integer: 52.18 -> 52 moves m by 0.35%.
_M_ROUNDING_WARN = 0.01

# The (cycle, m) pairs ARIMA can honour: weekly on daily data; annual
# on weekly, monthly or quarterly data.
_HONOURED = {("weekly", 7), ("annual", 52), ("annual", 12), ("annual", 4)}


def arima_period(seasonality):
    """The integer seasonal period ARIMA carries for a declaration.

    ARIMA holds at most one seasonal period, and auto_arima cannot fit a
    period in the hundreds, so it accepts exactly: no cycle (m=1); weekly on
    daily data (7); annual on weekly (52), monthly (12) or quarterly (4)
    data. Anything else raises, naming prophet_xgb. Lives here, import-free,
    so step 0 can apply it before any heavy import.
    """
    cycles = seasonality.cycles
    if not cycles:
        return 1
    if len(cycles) > 1:
        raise ValueError(
            f"arima carries one seasonal period; {list(cycles)} are declared. "
            "Declare one cycle, or use prophet_xgb, which carries both.")
    period = seasonality.periods[cycles[0]]
    m = int(round(period))
    if (cycles[0], m) not in _HONOURED:
        raise ValueError(
            f"arima cannot carry the {cycles[0]} cycle on "
            f"{seasonality.freq.alias!r} data (m={m}). Use prophet_xgb, or "
            "aggregate the series to a coarser interval.")
    if abs(m - period) / period > _M_ROUNDING_WARN:
        warnings.warn(
            f"The {cycles[0]} cycle spans {period:.2f} observations on "
            f"{seasonality.freq.alias!r} data; arima rounds it to m={m}.",
            UserWarning, stacklevel=3)
    return m


def startup_rows_of(order, seasonal_order):
    """Leading fit rows with no forecast error in the ordinary sense: d + D*m.

    A model differenced d times, plus D times seasonally at period m, has no
    in-sample prediction for its first d + D*m rows, so their residuals
    measure the series' level, not an error. order is (p, d, q) and
    seasonal_order (P, D, Q, m), as ARIMA's selected structure states them;
    None for both (a family that selects no order) gives 0. Lives here,
    import-free, so step 4 can size the residual pool from the fit record
    before loading the model.
    """
    if order is None:
        return 0
    _, d, _ = order
    _, D, _, m = seasonal_order
    return int(d + D * m)


@dataclass(frozen=True)
class ResolvedSpace:
    """A family's search space after fixed= and bounds= are applied.

    sample : dims still to search, name -> (low, high, dtype, scale)
    fixed : name -> value, held at that value in every candidate
    flags : human-readable notes of every departure from the shipped space
    """

    sample: dict
    fixed: dict
    flags: list = field(default_factory=list)


def _check_int(name, value, what):
    if not float(value).is_integer():  # finite and real: checked first
        raise ValueError(f"{name} is an integer dimension; {what} {value!r} is not an integer.")


def resolve_space(spec, seasonality, fixed=None, bounds=None, covariates=True):
    """Apply fixed= and bounds= to spec's search space.

    Raises on a name the family does not have, a name in both fixed and
    bounds, low >= high, a non-positive bound on a log-scaled dimension, or a
    non-integer value on an integer dimension. Wider-than-shipped bounds are
    allowed. Seasonal-only dimensions vanish when no cycle is declared, and
    prophet_xgb's XGBoost dimensions vanish when there is neither a cycle nor
    a covariate (covariates=False), since its XGBoost stage then has no
    feature and is not fitted.
    """
    fixed, bounds = dict(fixed or {}), dict(bounds or {})
    space = dict(spec.search_space)
    unknown = sorted((set(fixed) | set(bounds)) - set(space))
    if unknown:
        raise ValueError(
            f"Family {spec.name!r} has no dimension(s) {unknown}; its dimensions "
            f"are {sorted(space)}.")
    both = sorted(set(fixed) & set(bounds))
    if both:
        raise ValueError(f"{both} given in both fixed= and bounds=; give each once.")

    flags = []
    if not seasonality.cycles:
        for name in sorted(_SEASONAL_ONLY & set(space)):
            if name in fixed or name in bounds:
                raise ValueError(
                    f"{name} acts only on a seasonal component, and no cycle is "
                    "declared.")
            del space[name]
            flags.append(f"{name} dropped: no seasonal cycle declared")
        if spec.name == "prophet_xgb" and not covariates:
            for name in sorted(n for n in space if n.startswith("xgb__")):
                if name in fixed or name in bounds:
                    raise ValueError(
                        f"{name} acts only on the XGBoost stage, which is not fitted "
                        "with no cycle and no covariate declared.")
                del space[name]
                flags.append(f"{name} dropped: no cycle and no covariate, so the "
                             "XGBoost stage is not fitted")

    for name, value in fixed.items():
        _check_number(name, value, "fixed value")
        _check_domain(name, value, "fixed value")
        if space[name][2] == "int":
            _check_int(name, value, "fixed value")
            value = int(value)
        else:
            value = float(value)
        flags.append(f"{name} fixed at {value!r}")
        fixed[name] = value
        del space[name]

    for name, (low, high) in bounds.items():
        _, _, dtype, scale = space[name]
        _check_number(name, low, "low bound")
        _check_number(name, high, "high bound")
        if low >= high:
            raise ValueError(f"bounds for {name}: low {low!r} must be below high {high!r}.")
        if scale == "log" and low <= 0:
            raise ValueError(f"bounds for {name}: log-scaled, so low must be positive.")
        _check_domain(name, low, "low bound")
        _check_domain(name, high, "high bound")
        if dtype == "int":
            _check_int(name, low, "bound")
            _check_int(name, high, "bound")
            low, high = int(low), int(high)
        else:
            low, high = float(low), float(high)
        flags.append(f"{name} bounds {spec.search_space[name][:2]} -> {(low, high)}")
        space[name] = (low, high, dtype, scale)

    return ResolvedSpace(sample=space, fixed=fixed, flags=flags)
