# Description: Moving Block Bootstrap for counterfactual CIs.
# Usage: from its2s.bootstrap.mbb import replicate, check_block_length
# Dependencies: numpy

import math
import warnings
from collections import Counter
from dataclasses import dataclass, field

import numpy as np


def check_block_length(n_pool, block_length):
    """Refuse a block length that leaves no room to move a block.

    A block must be shorter than the residual pool it is drawn from, or
    every draw would be the same single block. There is no fallback to
    resampling single residuals: that would silently change the method.
    """
    if block_length >= n_pool:
        raise ValueError(
            f"block_length {block_length} must be shorter than the residual "
            f"pool ({n_pool} observations).")


def _resample_blocks(residuals, block_length, rng, size=None):
    """Resample residuals using moving blocks.

    Parameters
    ----------
    residuals : np.ndarray
        Original residuals from the fitted model.
    block_length : int
        Length of each block, in observations (rows), never calendar days.
    rng : np.random.Generator
        Random number generator.
    size : int or None
        Length of the result. None (the default) gives a result as long as
        residuals. Whole blocks are drawn and the last one is truncated.

    Returns
    -------
    np.ndarray
        Resampled residuals of length size.

    Raises
    ------
    ValueError
        If block_length is not shorter than residuals (check_block_length).
    """
    n = len(residuals)
    check_block_length(n, block_length)
    if size is None:
        size = n
    n_blocks = math.ceil(size / block_length)
    max_start = n - block_length

    starts = rng.integers(0, max_start + 1, size=n_blocks)
    blocks = [residuals[s : s + block_length] for s in starts]
    resampled = np.concatenate(blocks)[:size]
    return resampled


@dataclass(frozen=True)
class ReplicateColumns:
    """The column names one replication fits and forecasts with."""

    target: str = "y"
    date: str = "ds"
    covariates: list | None = None


@dataclass(frozen=True)
class Replication:
    """One replication's outcome: its paths, or the kind of failure.

    On success failure is None and mean_path is the refitted model's
    forecast of the target rows; path is the replication's path: the mean
    path itself when no noise is drawn, the mean path plus the noise draw
    when it is. On failure both paths are None and
    failure names the kind: "raised" (the refit or forecast raised; detail
    holds the exception), "wrong_length" (no forecast, or one whose length
    differs from the target rows) or "non_finite" (a forecast holding NaN or
    an infinite value). A failed replication contributes no path.
    """

    index: int
    mean_path: np.ndarray | None = None
    path: np.ndarray | None = None
    failure: str | None = None
    detail: str | None = None
    # The exception's class name when failure is "raised".
    exception: str | None = None
    # Warnings the refit and forecast raised, counted by category name.
    warnings: dict = field(default_factory=dict)

    @property
    def ok(self):
        return self.failure is None


def replication_seeds(seed, n):
    """The n per-replication seeds drawn from one bootstrap seed.

    Replication r's seed is the r-th draw of a stream fixed by seed, so it
    does not depend on how many replications run after it.
    """
    return [int(s) for s in np.random.default_rng(seed).integers(0, 2**31, size=n)]


def residual_pool(residuals, startup_rows):
    """The residuals a replication resamples: those after the start-up rows,
    centred on their mean, so resampling them does not shift every perturbed
    series by that mean."""
    pool = np.asarray(residuals, dtype=float)[startup_rows:]
    return pool - pool.mean()


def replicate(r, model, fit_df, target_df, fitted, pool, block_length,
              seed_r, cols, startup_rows=0, noise=False):
    """Run bootstrap replication r and return its Replication outcome.

    Builds the perturbed series: the first startup_rows rows keep their
    observed values, every later row is fitted + block-resampled residuals
    drawn from pool (residual_pool). Then refits a fresh copy of the model
    on it and forecasts target_df: the mean path.

    With noise=True the replication also draws one residual per target row,
    in blocks of block_length from the same pool and the same random stream,
    after the perturbation's draws, and adds them to the mean path. Because
    the noise is drawn last, a run with and a run without noise under the
    same seed share every mean path. The noise is added to the forecast as
    it stands; it is not passed through the model's dynamics. This makes an
    interim prediction interval; it has not been shown to reach its stated
    coverage.

    Every random draw comes from seed_r alone, so replication r's outcome
    does not depend on which other replications run or in what order. Never
    raises for a failed refit or forecast: the failure is returned, named.
    Warnings the refit and forecast raise are counted by category on the
    outcome, not shown.
    """
    rng = np.random.default_rng(seed_r)
    perturbed = fit_df.copy()
    k = startup_rows
    observed = fit_df[cols.target].to_numpy(dtype=float)
    perturbed[cols.target] = np.concatenate([
        observed[:k],
        np.asarray(fitted, dtype=float)[k:] + _resample_blocks(pool, block_length, rng),
    ])
    counts = Counter()
    try:
        fresh_model = model.clone_fresh()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                fresh_model.fit(perturbed, target_col=cols.target,
                                date_col=cols.date, covariate_cols=cols.covariates)
                mean_path = fresh_model.predict(
                    target_df, target_col=cols.target, date_col=cols.date,
                    covariate_cols=cols.covariates).predicted
            finally:
                counts.update(w.category.__name__ for w in caught)
    except Exception as exc:
        return Replication(r, failure="raised", detail=repr(exc),
                           exception=type(exc).__name__, warnings=dict(counts))
    seen = dict(counts)
    if mean_path is None or len(mean_path) != len(target_df):
        return Replication(r, failure="wrong_length", warnings=seen)
    mean_path = np.asarray(mean_path, dtype=float)
    if not np.all(np.isfinite(mean_path)):
        return Replication(r, failure="non_finite", warnings=seen)
    if not noise:
        return Replication(r, mean_path=mean_path, path=mean_path, warnings=seen)
    noise_r = _resample_blocks(pool, block_length, rng, size=len(mean_path))
    return Replication(r, mean_path=mean_path, path=mean_path + noise_r, warnings=seen)
