"""Review prioritisation: rank tiles, pick a review budget, and measure how much error is caught.

Error Capture Rate@k = (sum of actual error in the k selected tiles) / (sum of error over all tiles).
With error = 1 - IoU this is "captured tile-level error severity", not a count of missed buildings.

Ties are broken by tile ID (ascending) so every ranking is deterministic and reproducible.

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
    """Return tile IDs ordered from highest to lowest score; ties broken by tile ID.

    ``scores`` must be indexed by tile ID. NaN scores are rejected.
    """
    if scores.isna().any():
        raise ValueError("scores contain NaN; every tile needs a score before ranking")
    frame = pd.DataFrame({"tile_id": scores.index, "score": scores.to_numpy()})
    frame = frame.sort_values(["score", "tile_id"], ascending=[False, True], kind="mergesort")
    return pd.Series(frame["tile_id"].to_numpy(), index=pd.RangeIndex(1, len(frame) + 1, name="rank"), name="tile_id")


def error_capture_rate(scores: pd.Series, errors: pd.Series, budget: float) -> float:
    """Share of total error found by reviewing the top ``budget`` fraction of tiles ranked by ``scores``."""
    if not scores.index.equals(errors.index) and set(scores.index) != set(errors.index):
        raise ValueError("scores and errors must cover the same tile IDs")
    total = float(errors.sum())
    if total == 0:
        return math.nan  # no error anywhere: capture rate is undefined
    selected = rank_tiles(scores).iloc[: budget_to_k(len(scores), budget)]
    return float(errors.loc[selected].sum() / total)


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
