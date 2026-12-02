# Description: Steps 1 to 4 find a label's directory from where the previous
#   step's record lives on disk, never from the output_dir typed at step 0.
#   With a relative output_dir, a change of working directory used to let a
#   second check of the same test window run, and let steps 1 and 3 rerun
#   without being asked; a moved results folder did the same. These tests
#   change the working directory and move the folder between steps, and
#   check that every guard still holds and nothing is written elsewhere.
#   Synthetic data; stand-in families.
# Usage: pytest tests/test_results_folder.py
# Dependencies: pytest

import os
import shutil
import warnings

import pytest

from its2s import (CandidatesRecord, CheckError, CheckRecord, CheckWarning, EstimateError,
                   FitError, FitRecord, ScreeningError)
from its2s.check_record import RECORD_DIR as CHECK_DIR

from test_check_selected_model import SP1, _check
from test_design import _frame
from test_estimate_excess import _declare, _est, family  # noqa: F401 (fixture)
from test_fit_final_model import _fit
from test_screen_models import _quiet

LABEL = "heat2026"


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    """work/ holds the results; elsewhere/ is an empty directory to move to.
    The test starts in work/."""
    work, elsewhere = tmp_path / "work", tmp_path / "elsewhere"
    work.mkdir()
    elsewhere.mkdir()
    monkeypatch.chdir(work)
    return work, elsewhere


def _screened(label=LABEL):
    """Steps 0 and 1 with output_dir given as the relative path results/."""
    return _quiet(_declare(None, label=label, output_dir="results"), data=_frame())


def _checked(cands):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", CheckWarning)
        return _check(cands, SP1, data=_frame())


class TestAnotherWorkingDirectory:

    def test_step_1_rerun_is_refused(self, dirs, family, monkeypatch):
        work, elsewhere = dirs
        declared = _declare(None, label=LABEL, output_dir="results")
        _quiet(declared, data=_frame())
        monkeypatch.chdir(elsewhere)
        with pytest.raises(ScreeningError, match="was screened on"):
            _quiet(declared, data=_frame())
        assert not os.listdir(elsewhere)

    @pytest.mark.parametrize("from_disk", [False, True], ids=["in_memory", "loaded"])
    def test_a_second_check_is_refused(self, dirs, family, monkeypatch, from_disk):
        work, elsewhere = dirs
        cands = _screened()
        _checked(cands)
        monkeypatch.chdir(elsewhere)
        if from_disk:
            cands = CandidatesRecord.load(str(work / "results" / LABEL))
        with pytest.raises(CheckError, match="was spent on"):
            _checked(cands)
        assert not os.listdir(elsewhere)

    def test_step_3_rerun_is_refused(self, dirs, family, monkeypatch):
        work, elsewhere = dirs
        checked = _checked(_screened())
        _fit(checked, data=_frame())
        monkeypatch.chdir(elsewhere)
        with pytest.raises(FitError, match="was fitted on"):
            _fit(checked, data=_frame())
        assert not os.listdir(elsewhere)

    def test_step_4_writes_under_the_label_from_an_in_memory_fit(self, dirs, family,
                                                                 monkeypatch):
        work, elsewhere = dirs
        fit = _fit(_checked(_screened()), data=_frame())
        monkeypatch.chdir(elsewhere)
        est = _est(fit)
        assert est.path.startswith(str(work / "results" / LABEL) + os.sep)
        assert not os.listdir(elsewhere)

    def test_prior_checks_are_counted(self, dirs, family, monkeypatch):
        work, elsewhere = dirs
        _checked(_screened("first"))
        cands = _screened("second")
        monkeypatch.chdir(elsewhere)
        with pytest.warns(CheckWarning):
            second = _check(cands, SP1, data=_frame())
        assert second.prior_checks["count"] == 1

    def test_every_record_path_is_absolute(self, dirs, family):
        cands = _screened()
        checked = _checked(cands)
        fit = _fit(checked, data=_frame())
        for record in (cands, checked, fit):
            assert os.path.isabs(record.path)


class TestAMovedResultsFolder:

    def test_the_check_follows_the_folder(self, dirs, family):
        work, elsewhere = dirs
        _checked(_screened())
        shutil.move(str(work / "results"), str(elsewhere / "results"))
        moved = CandidatesRecord.load(str(elsewhere / "results" / LABEL))
        with pytest.raises(CheckError, match="was spent on"):
            _checked(moved)
        assert not (work / "results").exists()

    def test_a_record_whose_folder_moved_away_is_refused(self, dirs, family):
        work, elsewhere = dirs
        cands = _screened()
        shutil.move(str(work / "results"), str(elsewhere / "results"))
        with pytest.raises(CheckError, match="no longer at"):
            _checked(cands)
        assert not (work / "results").exists()
        assert not os.path.exists(elsewhere / "results" / LABEL / CHECK_DIR)

    @pytest.mark.parametrize("step", ["check", "fit", "estimate"])
    def test_a_record_not_read_from_disk_is_refused(self, dirs, family, step):
        cands = _screened()
        if step == "check":
            with pytest.raises(CheckError, match="not read from disk"):
                _checked(CandidatesRecord.from_dict(cands.to_dict()))
            return
        checked = _checked(cands)
        if step == "fit":
            with pytest.raises(FitError, match="not read from disk"):
                _fit(CheckRecord.from_dict(checked.to_dict()), data=_frame())
            return
        fit = _fit(checked, data=_frame())
        with pytest.raises(EstimateError, match="not read from disk"):
            _est(FitRecord.from_dict(fit.to_dict(), _fitted=fit._fitted))
