"""MapGap Risk Score v1: a weighted sum of robustly normalised features, scaled to 0-100.

The score ranks tiles for review. It is NOT a probability of error (CLAUDE.md rule 6).

Workflow:
1. ``fit_scoring_config`` learns percentile bounds on the VALIDATION tiles only.
2. ``save_scoring_config`` writes those bounds + weights to JSON, so the exact same scoring can
   be reapplied later (and by the app) without refitting.
3. ``score_tiles`` normalises any tiles with the frozen bounds and returns, per tile, each
   component's normalised value, its contribution in points, and the total score.

Missing values: a tile with no predicted region big enough to measure has NaN shape features.
Its shape component is set to 0 ("no shape evidence") and flagged in ``shape_missing``.

How to test: ``pytest tests/test_risk_scoring.py``
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

# Which feature-table column feeds each score component.
COMPONENT_COLUMNS: dict[str, str] = {
    "coverage": "coverage",
    "connected_region": "large_region_share",
    "shape_irregularity": "shape_irregularity",
}

# Plain-language phrase per component, used in explanations (measured facts only).
COMPONENT_PHRASES: dict[str, str] = {
    "coverage": "a large share of the tile is predicted as building",
    "connected_region": "much of the predicted area sits in unusually large connected regions",
    "shape_irregularity": "predicted regions have irregular, non-compact outlines",
}


def check_weights(weights: dict[str, float]) -> None:
    """Raise ``ValueError`` unless weights are non-negative, sum to 1 and name known components."""
    unknown = set(weights) - set(COMPONENT_COLUMNS)
    if unknown:
        raise ValueError(f"Unknown score components: {sorted(unknown)}")
    if any(w < 0 for w in weights.values()) or abs(sum(weights.values()) - 1.0) > 1e-9:
        raise ValueError(f"Weights must be non-negative and sum to 1, got {weights}")


def fit_normalizer(reference: pd.DataFrame, columns: list[str], percentiles: tuple[float, float] = (5, 95)) -> dict[str, tuple[float, float]]:
    """Learn (low, high) percentile bounds per column from the reference tiles.

    Percentiles instead of min/max stop one extreme tile from squashing everyone else.
    """
    missing = set(columns) - set(reference.columns)
    if missing:
        raise KeyError(f"Reference table is missing columns: {sorted(missing)}")
    if reference.empty:
        raise ValueError("Reference table is empty; cannot fit normalisation")
    low_pct, high_pct = percentiles
    if not 0 <= low_pct < high_pct <= 100:
        raise ValueError(f"Invalid percentiles {percentiles}")
    return {c: (float(np.nanpercentile(reference[c], low_pct)), float(np.nanpercentile(reference[c], high_pct))) for c in columns}


def normalize(features: pd.DataFrame, bounds: dict[str, tuple[float, float]]) -> pd.DataFrame:
    """Scale each column to [0, 1] with the fitted bounds, clipping values outside them.

    A column whose bounds are equal (no variation in the reference set) becomes 0 everywhere,
    so it adds no ranking information instead of dividing by zero. NaN stays NaN.
    """
    out = pd.DataFrame(index=features.index)
    for col, (low, high) in bounds.items():
        if high > low:
            out[col] = ((features[col] - low) / (high - low)).clip(0.0, 1.0)
        else:
            out[col] = np.where(features[col].isna(), np.nan, 0.0)
    return out


def risk_score(normalized: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    """Combine normalised components into a 0-100 score (raises on NaN or invalid weights)."""
    check_weights(weights)
    columns = [COMPONENT_COLUMNS[name] for name in weights]
    if normalized[columns].isna().any().any():
        raise ValueError("Normalised features contain NaN; fill or drop those tiles before scoring")
    total = sum(w * normalized[COMPONENT_COLUMNS[name]] for name, w in weights.items())
    return (100.0 * total).clip(0.0, 100.0).rename("risk_score")


def fit_scoring_config(validation_features: pd.DataFrame, weights: dict[str, float],
                       percentiles: tuple[float, float] = (5, 95), reference_name: str = "validation") -> dict:
    """Fit percentile bounds on the validation tiles and bundle them with the weights."""
    check_weights(weights)
    columns = [COMPONENT_COLUMNS[name] for name in weights]
    bounds = fit_normalizer(validation_features, columns, percentiles)
    return dict(version="v1-rule-based", weights=dict(weights), component_columns={k: COMPONENT_COLUMNS[k] for k in weights},
                percentiles=list(percentiles), bounds={c: list(b) for c, b in bounds.items()},
                reference_split=reference_name, reference_tiles=int(len(validation_features)),
                note="Hand-set weights from SPEC.md section 7, not fitted to error data. Score is a review "
                     "priority, not a probability of error.")


def save_scoring_config(config: dict, path: Path | str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(config, indent=2))


def load_scoring_config(path: Path | str) -> dict:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Scoring config not found: {path}. Run scripts/run_analysis.py first.")
    config = json.loads(path.read_text())
    check_weights(config["weights"])
    return config


def score_tiles(features: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Score tiles with a frozen config.

    Returns a DataFrame (same index) with, for each component ``c``: ``c_value`` (raw feature),
    ``c_norm`` (0-1), ``c_points`` (contribution, 100 x weight x norm); plus ``shape_missing``
    and ``risk_score`` (sum of points, 0-100).
    """
    weights = config["weights"]
    check_weights(weights)
    bounds = {c: tuple(b) for c, b in config["bounds"].items()}
    norm = normalize(features, bounds)
    shape_col = COMPONENT_COLUMNS["shape_irregularity"]
    shape_missing = norm[shape_col].isna() if shape_col in norm else pd.Series(False, index=features.index)
    if shape_col in norm:
        norm[shape_col] = norm[shape_col].fillna(0.0)  # no measurable region -> no shape evidence
    out = pd.DataFrame(index=features.index)
    for name, w in weights.items():
        col = COMPONENT_COLUMNS[name]
        out[f"{name}_value"] = features[col]
        out[f"{name}_norm"] = norm[col]
        out[f"{name}_points"] = 100.0 * w * norm[col]
    out["shape_missing"] = shape_missing
    out["risk_score"] = risk_score(norm, weights)
    return out


def explain_score(scored_row: pd.Series, weights: dict[str, float], top_n: int = 2) -> str:
    """One plain-language sentence explaining a tile's score from its measured contributions.

    It describes what the PREDICTIONS look like; it never claims an error was found.
    """
    parts = sorted(((float(scored_row[f"{name}_points"]), name) for name in weights), reverse=True)
    score = float(scored_row["risk_score"])
    strong = [COMPONENT_PHRASES[name] for points, name in parts[:top_n] if points >= 10]
    if not strong:
        return f"Review priority {score:.0f}/100: none of the indicators is high for this tile."
    return f"Review priority {score:.0f}/100, mainly because " + " and ".join(strong) + "."
