# Description: Tests for its2s.frequency (series frequency resolution, GH #48/#52).
#   Covers: resolution of daily, weekly, monthly and hourly grids; rejection
#   of gaps, duplicate dates, unsorted, too-short, missing and mixed-frequency
#   series; and the SeriesFrequency dataclass.
# Usage: python -m pytest tests/test_frequency.py -v --tb=short
# Dependencies: pytest, pandas, its2s

import warnings

import pandas as pd
import pytest

from its2s.frequency import SeriesFrequency, resolve_frequency


def _dates(freq, n=30, start="2022-01-01"):
    return pd.date_range(start, periods=n, freq=freq)


class TestResolveRegularGrids:
    def test_daily(self):
        assert resolve_frequency(_dates("D")).alias == "D"

    def test_weekly_preserves_anchor(self):
        alias = resolve_frequency(_dates("W-SAT")).alias
        assert alias == "W-SAT"

    def test_monthly_start(self):
        assert resolve_frequency(_dates("MS")).alias == "MS"

    def test_hourly(self):
        assert resolve_frequency(_dates("h")).alias == "h"

    def test_accepts_series_input(self):
        s = pd.Series(_dates("D"))
        assert resolve_frequency(s).alias == "D"

    @pytest.mark.parametrize("freq", ["D", "W-SAT", "MS", "h"])
    def test_resolution_emits_no_warning(self, freq):
        # pandas 3.1 warns on every plain infer_freq call; the resolver must not.
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert resolve_frequency(_dates(freq)).alias == freq

    def test_offset_reconstructs_grid(self):
        freq = resolve_frequency(_dates("W-SAT", n=5))
        d0 = pd.Timestamp("2022-01-01")
        assert d0 + freq.offset == pd.Timestamp("2022-01-08")


class TestRejectIrregularGrids:
    def test_gap_named_in_error(self):
        dates = _dates("W-SAT", n=10).delete(4)
        with pytest.raises(ValueError, match="regularly spaced grid"):
            resolve_frequency(dates)

    def test_gap_reports_first_offender(self):
        dates = _dates("D", n=10).delete(3)
        with pytest.raises(ValueError, match="2022-01-05"):
            resolve_frequency(dates)

    def test_duplicate_date(self):
        dates = pd.DatetimeIndex(
            list(_dates("D", n=5)) + [pd.Timestamp("2022-01-03")]
        ).sort_values()
        with pytest.raises(ValueError, match="duplicate"):
            resolve_frequency(dates)

    def test_unsorted(self):
        dates = _dates("D", n=5)[::-1]
        with pytest.raises(ValueError, match="sorted"):
            resolve_frequency(dates)

    def test_too_short(self):
        with pytest.raises(ValueError, match="at least 3"):
            resolve_frequency(_dates("D", n=2))

    def test_nat(self):
        dates = pd.DatetimeIndex(list(_dates("D", n=4)) + [pd.NaT])
        with pytest.raises(ValueError, match="NaT"):
            resolve_frequency(dates)

    def test_mixed_frequency(self):
        dates = pd.DatetimeIndex(
            list(_dates("D", n=5)) + list(_dates("W-SAT", n=5, start="2022-02-01"))
        )
        with pytest.raises(ValueError, match="regularly spaced grid"):
            resolve_frequency(dates)


class TestCalendarGridDiagnosis:
    # Calendar spacings vary in days, so a gap is named by the missing
    # period, never by an ordinary month that happens to be shorter.

    @pytest.mark.parametrize("alias, missing, word", [
        ("MS", "2022-05", "month"), ("ME", "2022-05", "month"),
        ("QS", "2023Q2", "quarter")])
    def test_a_missing_period_is_named(self, alias, missing, word):
        dates = pd.date_range("2022-01-01", periods=12, freq=alias)
        drop = 4 if word == "month" else 5
        with pytest.raises(ValueError, match=f"no row for the {word} {missing}"):
            resolve_frequency(dates.delete(drop))

    def test_complete_mid_month_labels_are_not_called_gapped(self):
        dates = pd.DatetimeIndex([f"2022-{m:02d}-15" for m in range(1, 13)])
        with pytest.raises(ValueError) as e:
            resolve_frequency(dates)
        msg = str(e.value)
        assert "one row per month with none missing" in msg
        assert "to_period('M')" in msg
        assert "gaps" not in msg and "missing outcomes" not in msg

    def test_two_rows_in_one_month_are_named(self):
        dates = pd.DatetimeIndex(["2022-01-01", "2022-02-01", "2022-02-15",
                                  "2022-03-01", "2022-04-01"])
        with pytest.raises(ValueError, match="2022-02-15 falls in the same month"):
            resolve_frequency(dates)

    def test_a_weekly_gap_counts_the_missing_rows(self):
        dates = _dates("W-SAT", n=10).delete([4, 5])
        with pytest.raises(ValueError, match="2 row\\(s\\) are missing"):
            resolve_frequency(dates)


class TestSeriesFrequencyDataclass:
    def test_from_alias(self):
        freq = SeriesFrequency.from_alias("D")
        assert freq.alias == "D"
        assert freq.offset == pd.tseries.frequencies.to_offset("D")

    def test_frozen(self):
        freq = SeriesFrequency.from_alias("D")
        with pytest.raises(AttributeError):
            freq.alias = "W"
