"""MapGap Risk Score v1: a weighted sum of robustly normalised features, scaled to 0-100.

The score ranks tiles for review. It is NOT a probability of error (CLAUDE.md rule 6).
Normalisation bounds are fitted on a reference set (dev areas only) and then reused unchanged
on test tiles, so test data never shapes the score.

How to test: ``pytest tests/test_risk_scoring.py``
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Which feature-table column feeds each score component.
COMPONENT_COLUMNS: dict[str, str] = {
    "coverage": "coverage",
    "connected_region": "large_region_share",
    "shape_irregularity": "shape_irregularity",
}


def fit_normalizer(reference: pd.DataFrame, columns: list[str], percentiles: tuple[float, float] = (5, 95)) -> dict[str, tuple[float, float]]:
    """Learn (low, high) percentile bounds per column from the reference tiles.

    Percentiles instead of min/max stop one extreme tile from squashing everyone else.
    """
    missing = set(columns) - set(reference.columns)
    if missing:
        raise KeyError(f"Reference table is missing columns: {sorted(missing)}")
    low_pct, high_pct = percentiles
    if not 0 <= low_pct < high_pct <= 100:
        raise ValueError(f"Invalid percentiles {percentiles}")
    return {c: (float(np.nanpercentile(reference[c], low_pct)), float(np.nanpercentile(reference[c], high_pct))) for c in columns}


def normalize(features: pd.DataFrame, bounds: dict[str, tuple[float, float]]) -> pd.DataFrame:
    """Scale each column to [0, 1] with the fitted bounds, clipping values outside them.

    A column whose bounds are equal (no variation in the reference set) becomes 0 everywhere,
    so it adds no ranking information instead of dividing by zero.
    """
    out = pd.DataFrame(index=features.index)
    for col, (low, high) in bounds.items():
        if high > low:
            out[col] = ((features[col] - low) / (high - low)).clip(0.0, 1.0)
        else:
            out[col] = 0.0
    return out


def risk_score(normalized: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    """Combine normalised components into a 0-100 score.

    Raises ``ValueError`` if weights are negative, do not sum to 1, or a needed value is NaN
    (decide explicitly how to handle missing features before scoring).
    """
    if any(w < 0 for w in weights.values()) or abs(sum(weights.values()) - 1.0) > 1e-9:
        raise ValueError(f"Weights must be non-negative and sum to 1, got {weights}")
    columns = [COMPONENT_COLUMNS[name] for name in weights]
    if normalized[columns].isna().any().any():
        raise ValueError("Normalised features contain NaN; fill or drop those tiles before scoring")
    total = sum(w * normalized[COMPONENT_COLUMNS[name]] for name, w in weights.items())
    return (100.0 * total).clip(0.0, 100.0).rename("risk_score")


def explain_score(normalized_row: pd.Series, weights: dict[str, float]) -> list[str]:
    """Plain-language contribution of each component for one tile, largest first.

    Only reports measured values; it never claims an error was found.
    """
    parts = []
    for name, w in weights.items():
        value = float(normalized_row[COMPONENT_COLUMNS[name]])
        parts.append((100 * w * value, f"{name.replace('_', ' ')}: {100 * w * value:.1f} points (normalised value {value:.2f}, weight {w:.2f})"))
    return [text for _, text in sorted(parts, reverse=True)]
