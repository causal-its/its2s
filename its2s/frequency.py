# Description: Series frequency resolution for ITS analysis (GH #48, #52).
#   Resolves the frequency of a time series ONCE, from the data, and proves the
#   series is a complete, regularly spaced grid. Observation counts equal
#   calendar spans only under that assumption, so the resolver fails loudly on
#   gaps, duplicates, and irregular spacing rather than letting downstream
#   window arithmetic go silently wrong. Also maps a resolved frequency to its
#   dominant seasonal cycle, the single mapping shared by metrics (MASE m,
#   GH #62) and diagnostics (key ACF lags and Ljung-Box depth, GH #61, #35).
# Usage: from its2s.frequency import resolve_frequency, SeriesFrequency
# Dependencies: pandas

from dataclasses import dataclass, field

import pandas as pd
from pandas.tseries.frequencies import to_offset


@dataclass(frozen=True)
class SeriesFrequency:
    """Resolved frequency of a regular, complete time series.

    Attributes
    ----------
    alias : str
        Pandas offset alias inferred from the data (e.g. "D", "W-SAT", "MS").
    offset : pd.DateOffset
        The corresponding pandas offset object, for consumers that need
        calendar arithmetic. Consumers that need window sizes should count
        observations (consecutive rows), not calendar time.
    """

    alias: str
    offset: pd.DateOffset = field(compare=False)

    @classmethod
    def from_alias(cls, alias):
        return cls(alias=alias, offset=to_offset(alias))


def resolve_frequency(dates):
    """Resolve the frequency of a date sequence and prove it is regular.

    The alias is inferred with ``pd.infer_freq`` and then verified by
    reconstructing the full expected grid with ``pd.date_range`` and comparing
    it to the actual dates. Inference alone is not proof; the reconstruction
    is what guarantees the series is complete, so that a window of n
    observations reliably spans n periods.

    Parameters
    ----------
    dates : sequence of datetime-like
        The series' date column, sorted ascending. Anything
        ``pd.DatetimeIndex`` accepts.

    Returns
    -------
    SeriesFrequency

    Raises
    ------
    ValueError
        If the dates contain missing values or duplicates, are unsorted, are
        too few to infer from (fewer than 3), or do not form a complete
        regular grid. Gaps created upstream (e.g. by dropping rows with
        missing outcomes) are reported here: for surveillance data a missing
        period usually means missing outcomes, not zero outcomes, and
        observation-counted windows on a gapped grid are wrong.
    """
    idx = pd.DatetimeIndex(dates)

    if idx.hasnans:
        raise ValueError(
            "Cannot resolve series frequency: the date column contains "
            "missing values (NaT)."
        )
    if len(idx) < 3:
        raise ValueError(
            f"Cannot resolve series frequency from {len(idx)} dates; at "
            "least 3 are required."
        )
    if idx.has_duplicates:
        first_dup = idx[idx.duplicated()][0]
        raise ValueError(
            f"Cannot resolve series frequency: duplicate date {first_dup} "
            "in the series."
        )
    if not idx.is_monotonic_increasing:
        raise ValueError(
            "Cannot resolve series frequency: dates are not sorted "
            "ascending."
        )

    alias = _infer_alias(idx)
    if alias is None:
        _raise_irregular(idx)

    expected = pd.date_range(start=idx[0], periods=len(idx), freq=alias)
    if not expected.equals(idx):
        # infer_freq found a pattern the full grid does not obey; report the
        # first departure just as for an uninferrable series.
        _raise_irregular(idx)

    return SeriesFrequency.from_alias(alias)


def _infer_alias(idx):
    """pd.infer_freq as an alias string, without pandas 3.1's FutureWarning.

    pandas 3.1 warns that infer_freq will return an offset rather than a
    string; where that option exists, ask for the offset and take its alias.
    Older pandas has no such option and returns the string directly.
    """
    try:
        with pd.option_context("future.infer_freq_returns_offset", True):
            offset = pd.infer_freq(idx)
    except (KeyError, pd.errors.OptionError):
        return pd.infer_freq(idx)
    return None if offset is None else offset.freqstr


def _raise_irregular(idx):
    """Raise ValueError naming where the dates leave a regular grid: the first
    missing period, or the first date off the grid. Calendar frequencies are
    judged by calendar periods, since their spacing in days varies."""
    diffs = idx[1:] - idx[:-1]
    modal = diffs.value_counts().index[0]
    days = modal / pd.Timedelta(days=1)
    calendar = next((unit for unit, lo, hi in _CALENDAR_SPACINGS if lo <= days <= hi), None)
    detail = (_calendar_detail(idx, calendar) if calendar is not None
              else _fixed_detail(idx, diffs, modal))
    raise ValueError(
        "Cannot resolve series frequency: the series is not a complete, "
        f"regularly spaced grid. {detail}"
    )


# Spacings in days that mark a calendar frequency: (period, shortest, longest).
_CALENDAR_SPACINGS = (("M", 28, 31), ("Q", 89, 92), ("Y", 365, 366))
_PERIOD_WORDS = {"M": "month", "Q": "quarter", "Y": "year"}


def _calendar_detail(idx, unit):
    word = _PERIOD_WORDS[unit]
    periods = idx.to_period(unit)
    ordinals = periods.asi8
    steps = ordinals[1:] - ordinals[:-1]
    for i, step in enumerate(steps):
        if step != 1:
            if step < 1:
                return (f"{idx[i + 1].date()} falls in the same {word} as "
                        f"{idx[i].date()}; give one row per {word}.")
            missing = periods[i] + 1
            return (f"There is no row for the {word} {missing} (between "
                    f"{idx[i].date()} and {idx[i + 1].date()}). If rows were "
                    "removed (e.g. by dropping missing outcomes), fill or "
                    "aggregate the series to a regular grid before analysis.")
    # One row in every period, but on dates pandas cannot place on a grid.
    return (f"There is one row per {word} with none missing, but the dates are "
            f"not at the start or end of each {word} (the first is "
            f"{idx[0].date()}), which pandas needs to recognise a {word}ly "
            f"series. Relabel each row to its {word}'s first day, for example "
            f"df[date_col] = df[date_col].dt.to_period('{unit}').dt.to_timestamp().")


def _fixed_detail(idx, diffs, modal):
    position = next((i for i, d in enumerate(diffs) if d != modal), None)
    if position is None:
        return ""
    gap = diffs[position]
    if gap > modal and gap % modal == pd.Timedelta(0):
        n = int(gap / modal) - 1
        return (f"Most spacings are {modal}, and {n} row(s) are missing after "
                f"{idx[position]}: the next date is {idx[position + 1]}. If rows "
                "were removed (e.g. by dropping missing outcomes), fill or "
                "aggregate the series to a regular grid before analysis.")
    return (f"Most spacings are {modal}, but {idx[position + 1]} follows "
            f"{idx[position]} after {gap}, off that grid. Give every row the "
            "same spacing.")

