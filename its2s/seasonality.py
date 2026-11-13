# Description: The declared seasonal cycles of an analysis and their periods m
#   (contract P11.04 sections 3.5 and 5.4). Every model family consumes one
#   Seasonality, so no fit decides its own seasonal structure from its own
#   length (GH #74). This module holds only the value and its arithmetic;
#   validating and printing a declaration for the analyst belongs to step 0.
# Usage: from its2s.seasonality import make_seasonality
# Dependencies: pandas

from dataclasses import dataclass

import pandas as pd
from pandas.tseries import offsets

from .frequency import SeriesFrequency

CYCLES = ("weekly", "annual")

# Cycle lengths in calendar terms, for day- and week-based sampling.
_CYCLE_DAYS = {"weekly": 7.0, "annual": 365.25}


@dataclass(frozen=True)
class Seasonality:
    """The seasonal cycles every fit of an analysis carries.

    Attributes
    ----------
    cycles : tuple of str
        Subset of ("weekly", "annual"), in that order. () means the analyst
        is not willing to assert a cycle; no fit carries one.
    freq : SeriesFrequency
        The series' resolved sampling interval.
    periods : dict
        cycle -> period m in observations, e.g. {"annual": 52.18} on weekly
        data. Not rounded; a family needing an integer rounds it.
    declared : bool
        False when the cycles were left at the default rather than declared.
    """

    cycles: tuple
    freq: SeriesFrequency
    periods: dict
    declared: bool = True

    def to_dict(self):
        return {"cycles": list(self.cycles), "freq": self.freq.alias,
                "periods": dict(self.periods), "declared": self.declared}

    @classmethod
    def from_dict(cls, d):
        return make_seasonality(d["cycles"], SeriesFrequency.from_alias(d["freq"]),
                                declared=d["declared"])


def _sampling_interval(freq):
    """Return ("days", n) for day/week-based sampling or ("months", n)."""
    off = freq.offset
    # pandas 3 moved Day out of Tick (a calendar day, not 24 hours).
    if isinstance(off, (offsets.Tick, offsets.Day)):
        return "days", pd.Timedelta(off) / pd.Timedelta(days=1)
    if isinstance(off, offsets.Week):
        return "days", 7.0 * off.n
    if isinstance(off, (offsets.MonthBegin, offsets.MonthEnd)):
        return "months", float(off.n)
    if isinstance(off, (offsets.QuarterBegin, offsets.QuarterEnd)):
        return "months", 3.0 * off.n
    if isinstance(off, (offsets.YearBegin, offsets.YearEnd)):
        return "months", 12.0 * off.n
    raise ValueError(
        f"No seasonal period arithmetic for series frequency {freq.alias!r}; "
        "supported are day-, week-, month-, quarter- and year-based series.")


def cycle_period(cycle, freq):
    """Period m of one cycle at the series' sampling interval, in observations.

    Annual is 365.25 days on day- and week-based sampling and exactly 12 / 4
    on monthly / quarterly data. A cycle no longer than two sampling
    intervals cannot be estimated and raises.
    """
    if cycle not in CYCLES:
        raise ValueError(f"Unknown cycle {cycle!r}; expected one of {list(CYCLES)}.")
    unit, n = _sampling_interval(freq)
    if unit == "days":
        m = _CYCLE_DAYS[cycle] / n
    else:
        m = 12.0 / n if cycle == "annual" else 0.0
    if m <= 2:
        raise ValueError(
            f"A {cycle} cycle cannot be carried on {freq.alias!r} data: it spans "
            f"{m:.3g} observations, and a cycle needs more than two.")
    return m


def make_seasonality(cycles, freq, declared=True):
    """Build the Seasonality for the given cycles on a series of frequency freq."""
    unknown = set(cycles) - set(CYCLES)
    if unknown:
        raise ValueError(
            f"Unknown cycles {sorted(unknown)}; expected a subset of {list(CYCLES)}.")
    cycles = tuple(c for c in CYCLES if c in set(cycles))
    periods = {c: cycle_period(c, freq) for c in cycles}
    return Seasonality(cycles=cycles, freq=freq, periods=periods, declared=declared)
