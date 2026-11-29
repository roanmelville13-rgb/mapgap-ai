"""Review prioritisation: rank tiles, pick a review budget, and measure how much error is caught.

Error Capture Rate@k = (sum of actual error in the k selected tiles) / (sum of error over all tiles).
With error = 1 - IoU this is "captured tile-level error severity", not a count of missed buildings.

TIE RULE (fixed before the experiment, 2026-11-29):
- For EVALUATION, tied scores are treated as a random order among the tied tiles, and we report
  the EXPECTED value over all such orders. If the k-th slot falls inside a group of g tied tiles
  with m slots left for that group, each tied tile counts with weight m/g. This is exact (no seeds
  needed) and equals the average over infinitely many random tie-breaks, so tie order can never
  quietly help or hurt any method. ``capture_rate_random_ties`` checks it by simulation.
- For DISPLAY only (the review queue in the app), ties are listed by tile ID so the table is stable.
  ``rank_tiles`` does this; it must not be used to compute evaluation numbers.

How to test: ``pytest tests/test_prioritization.py``
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def budget_to_k(n_tiles: int, budget: float) -> int:
    """Number of tiles reviewed for a budget fraction (rounded up, at least 1)."""
    if n_tiles <= 0:
        raise ValueError("n_tiles must be positive")
    if not 0 < budget <= 1:
        raise ValueError(f"budget must be in (0, 1], got {budget}")
    return max(1, math.ceil(budget * n_tiles - 1e-9))


def rank_tiles(scores: pd.Series) -> pd.Series:
    """DISPLAY ORDER: tile IDs from highest to lowest score; ties listed by tile ID.

    ``scores`` must be indexed by tile ID. NaN scores are rejected. Do not use this order to
    compute evaluation metrics; use :func:`selection_weights` (expected value over ties).
    """
    if scores.isna().any():
        raise ValueError("scores contain NaN; every tile needs a score before ranking")
    frame = pd.DataFrame({"tile_id": scores.index, "score": scores.to_numpy()})
    frame = frame.sort_values(["score", "tile_id"], ascending=[False, True], kind="mergesort")
    return pd.Series(frame["tile_id"].to_numpy(), index=pd.RangeIndex(1, len(frame) + 1, name="rank"), name="tile_id")


def selection_weights(scores: pd.Series, k: int, decimals: int = 9) -> pd.Series:
    """Probability that each tile is in the top ``k`` when ties are broken uniformly at random.

    Tiles strictly above the cut get 1, tiles strictly below get 0, and each of the ``g`` tiles in
    the group straddling the cut gets ``m / g`` (``m`` = slots left for that group). Weights sum
    to ``k``. Scores are rounded to ``decimals`` so floating-point noise does not hide real ties.
    """
    if scores.isna().any():
        raise ValueError("scores contain NaN; every tile needs a score before ranking")
    if not 0 < k <= len(scores):
        raise ValueError(f"k must be between 1 and {len(scores)}, got {k}")
    rounded = scores.round(decimals)
    weights = pd.Series(0.0, index=scores.index)
    remaining = k
    for value in sorted(rounded.unique(), reverse=True):
        group = rounded.index[rounded == value]
        if remaining >= len(group):
            weights[group] = 1.0
            remaining -= len(group)
        else:
            weights[group] = remaining / len(group)
            remaining = 0
        if remaining == 0:
            break
    return weights


def _check_same_tiles(scores: pd.Series, errors: pd.Series) -> None:
    if set(scores.index) != set(errors.index) or len(scores) != len(errors):
        raise ValueError("scores and errors must cover the same tile IDs")


def error_capture_rate(scores: pd.Series, errors: pd.Series, budget: float) -> float:
    """Expected share of total error found by reviewing the top ``budget`` fraction (tie rule above)."""
    _check_same_tiles(scores, errors)
    total = float(errors.sum())
    if total == 0:
        return math.nan  # no error anywhere: capture rate is undefined
    w = selection_weights(scores, budget_to_k(len(scores), budget))
    return float((w * errors.loc[w.index]).sum() / total)


def mean_selected_error(scores: pd.Series, errors: pd.Series, budget: float) -> float:
    """Expected mean error of the reviewed tiles (tie rule above)."""
    _check_same_tiles(scores, errors)
    k = budget_to_k(len(scores), budget)
    w = selection_weights(scores, k)
    return float((w * errors.loc[w.index]).sum() / k)


def precision_at_k(scores: pd.Series, errors: pd.Series, budget: float, high_error_threshold: float) -> float:
    """Expected share of reviewed tiles whose error is at least ``high_error_threshold`` (tie rule above)."""
    _check_same_tiles(scores, errors)
    k = budget_to_k(len(scores), budget)
    w = selection_weights(scores, k)
    return float((w * (errors.loc[w.index] >= high_error_threshold)).sum() / k)


def capture_rate_random_ties(scores: pd.Series, errors: pd.Series, budget: float, n_repeats: int = 2000,
                             seed: int = 42) -> dict[str, float]:
    """Simulation check of the tie rule: break ties with random noise many times and average.

    Should agree with :func:`error_capture_rate` up to simulation noise.
    """
    _check_same_tiles(scores, errors)
    total = float(errors.sum())
    if total == 0:
        return dict(mean=math.nan, std=math.nan)
    rng = np.random.default_rng(seed)
    k = budget_to_k(len(scores), budget)
    s = scores.round(9).to_numpy(); e = errors.loc[scores.index].to_numpy(dtype=float)
    rates = []
    for _ in range(n_repeats):
        order = np.lexsort((rng.random(len(s)), -s))  # primary: score desc, secondary: random
        rates.append(e[order[:k]].sum() / total)
    return dict(mean=float(np.mean(rates)), std=float(np.std(rates, ddof=1)))


def random_baseline(errors: pd.Series, budget: float, n_repeats: int = 1000, seed: int = 42) -> dict[str, float]:
    """Mean and spread of Error Capture Rate for random review orders (reproducible via ``seed``)."""
    total = float(errors.sum())
    if total == 0:
        return dict(mean=math.nan, std=math.nan, p05=math.nan, p95=math.nan)
    rng = np.random.default_rng(seed)
    values, k = errors.to_numpy(dtype=float), budget_to_k(len(errors), budget)
    rates = np.array([values[rng.permutation(len(values))[:k]].sum() / total for _ in range(n_repeats)])
    return dict(mean=float(rates.mean()), std=float(rates.std(ddof=1)) if n_repeats > 1 else 0.0,
                p05=float(np.percentile(rates, 5)), p95=float(np.percentile(rates, 95)))


def oracle_capture_rate(errors: pd.Series, budget: float) -> float:
    """Upper bound: rank by the true error itself. Retrospective only, impossible in real use."""
    return error_capture_rate(errors, errors, budget)
