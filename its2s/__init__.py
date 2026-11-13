# Description: Public API for its2s: the five workflow calls, their records,
#   errors and warnings, plus explore and derive_seed.
# Usage: from its2s import Design, declare_design, screen_models,
#   check_selected_model, fit_final_model, estimate_excess

__version__ = "0.1.0"

from .candidates_record import CandidatesRecord
from .check import CheckError, CheckWarning, check_selected_model
from .check_record import CheckRecord
from .design import (Design, DesignError, DesignWarning, FrozenDesignError,
                     SealError, declare_design)
from .design_record import DesignRecord
from .estimate import EstimateError, EstimateWarning, estimate_excess
from .estimate_record import EstimateRecord
from .explore import explore
from .final_fit import FitError, fit_final_model
from .fit_record import FitRecord
from .screening import ScreeningError, screen_models
from .seeds import derive_seed

__all__ = [
    "__version__",
    "Design",
    "declare_design",
    "DesignError",
    "DesignWarning",
    "FrozenDesignError",
    "SealError",
    "DesignRecord",
    "explore",
    "screen_models",
    "CandidatesRecord",
    "ScreeningError",
    "check_selected_model",
    "CheckRecord",
    "CheckError",
    "CheckWarning",
    "fit_final_model",
    "FitRecord",
    "FitError",
    "estimate_excess",
    "EstimateRecord",
    "EstimateError",
    "EstimateWarning",
    "derive_seed",
]
