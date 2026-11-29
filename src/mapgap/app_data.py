"""Data and text helpers for the Streamlit app (no Streamlit code here).

The app only DISPLAYS saved results. Everything in this module reads files written by the
scripts in ``scripts/`` and returns ``None`` when a file is missing, so the UI can show an
empty state instead of crashing or inventing numbers (CLAUDE.md rule 3).

Explanations are built from each tile's measured feature values and the frozen scoring config.
They describe what the PREDICTIONS look like and never claim that an error was found.

How to test: ``pytest tests/test_app_data.py``
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from mapgap.evaluation import error_overlay
from mapgap.risk_scoring import explain_score

# Display names, shared by every page so wording stays consistent.
STRATEGY_LABELS: dict[str, str] = {
    "mapgap_combined": "MapGap combined (v1)",
    "coverage_only": "Coverage only",
    "connected_region_only": "Connected-region only",
    "shape_only": "Shape only",
    "oracle": "Oracle (retrospective upper bound)",
    "random": "Random review (1000 orders)",
}
FITTED_LABELS: dict[str, str] = {
    "v1_heuristic": "v1 heuristic (hand-set weights)",
    "tuned_weights": "Tuned weights (fitted)",
    "logreg_main": "Logistic regression, 3 features (fitted)",
    "logreg_exploratory": "Logistic regression + polygon features (fitted)",
}
ERROR_LABELS: dict[str, str] = {
    "error_severity": "Tile error (1 − IoU), primary",
    "fn_rate": "False-negative rate, secondary",
}

# label, what the raw value measures, how to format it
COMPONENTS: dict[str, dict[str, str]] = {
    "coverage": dict(label="Building coverage", unit="percent",
                     measures="share of the tile predicted as building"),
    "connected_region": dict(label="Connected-region", unit="percent",
                             measures="share of predicted building area inside unusually large connected regions "
                                      "(more than 5× the tile's median region)"),
    "shape_irregularity": dict(label="Shape irregularity", unit="index",
                               measures="area-weighted irregularity of predicted region outlines "
                                        "(0 = compact, 1 = very irregular)"),
}

# Colours (hex). Priority colours mean "review first", never "confirmed error".
PALETTE = dict(navy="#0B1F3A", teal="#14B8A6", gray="#6B7280", light="#F3F5F8", white="#FFFFFF",
               orange="#F28C28", red="#D64545", gt_blue="#3B82F6",
               tp="#28A745", fp="#FF8C00", fn="#DC143C")


# ---------------------------------------------------------------- file loading
def read_csv_if_exists(path: Path | str) -> pd.DataFrame | None:
    """Read a CSV, or return None if it does not exist or is empty."""
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        return None
    return pd.read_csv(path)


def read_json_if_exists(path: Path | str) -> dict | None:
    """Read a JSON file, or return None if it does not exist."""
    path = Path(path)
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def load_results(results_dir: Path | str) -> dict[str, object]:
    """Load every saved result the app uses. Missing files come back as None."""
    m = Path(results_dir) / "metrics"
    csvs = ["risk_scores", "features", "tile_metrics", "evaluation_results", "random_baseline", "spearman",
            "feature_correlations", "fitted_evaluation_results", "fitted_spearman"]
    jsons = ["evaluation_summary", "prediction_summary", "risk_scoring_config", "fitted_models"]
    out: dict[str, object] = {name: read_csv_if_exists(m / f"{name}.csv") for name in csvs}
    out.update({name: read_json_if_exists(m / f"{name}.json") for name in jsons})
    return out


def load_tile_table(results: dict[str, object], tiles_csv: Path | str | None = None) -> pd.DataFrame | None:
    """One row per tile: score + contributions, display-relevant features, and (if saved) evaluation metrics.

    Ground-truth columns (``iou``, ``error_severity``, ``fn_rate``, ``fp_share``) are only for evaluation
    mode; the UI must hide them otherwise. Returns None if ``risk_scores.csv`` is missing.
    """
    scores = results.get("risk_scores")
    if scores is None:
        return None
    table = scores.copy()
    features = results.get("features")
    if features is not None:
        keep = ["tile_id", "region", "largest_region_m2", "n_regions", "n_pred_polygons", "confidence_mean"]
        table = table.merge(features[[c for c in keep if c in features]], on="tile_id", how="left")
    metrics = results.get("tile_metrics")
    if metrics is not None:
        keep = ["tile_id", "iou", "error_severity", "fn_rate", "fp_share", "gt_coverage"]
        table = table.merge(metrics[[c for c in keep if c in metrics]], on="tile_id", how="left")
    if tiles_csv is not None and Path(tiles_csv).is_file():
        meta = pd.read_csv(tiles_csv)
        keep = ["tile_id", "image_date", "image_licence", "label_licence", "centre_lat", "centre_lon"]
        table = table.merge(meta[[c for c in keep if c in meta]], on="tile_id", how="left")
    return table


def display_order(table: pd.DataFrame, score_column: str = "risk_score") -> pd.DataFrame:
    """Sort for DISPLAY: highest score first, ties by tile ID, with a 1-based ``rank`` column.

    Same order as :func:`mapgap.prioritization.rank_tiles`. Not used for evaluation numbers.
    """
    ordered = table.sort_values([score_column, "tile_id"], ascending=[False, True], kind="mergesort").reset_index(drop=True)
    ordered.insert(0, "rank", np.arange(1, len(ordered) + 1))
    return ordered


# ---------------------------------------------------------------- tile images
def load_tile_layers(tile_id: str, data_dir: Path | str) -> dict[str, np.ndarray | None]:
    """Load the aerial image, prediction mask and ground-truth mask for a tile (None where missing).

    Images and masks live under ``data/`` (gitignored); they exist after running
    ``scripts/prepare_dataset.py`` and ``scripts/prepare_predictions.py``.
    """
    from PIL import Image

    data_dir = Path(data_dir)
    paths = dict(image=data_dir / "processed" / "images" / f"{tile_id}.png",
                 prediction=data_dir / "predictions" / "masks" / f"{tile_id}.png",
                 ground_truth=data_dir / "processed" / "gt_masks" / f"{tile_id}.png")
    layers: dict[str, np.ndarray | None] = {}
    for name, path in paths.items():
        if not path.is_file():
            layers[name] = None
        elif name == "image":
            layers[name] = np.asarray(Image.open(path).convert("RGB"))
        else:
            layers[name] = np.asarray(Image.open(path)) > 0
    return layers


def _hex_to_rgb(color: str) -> np.ndarray:
    color = color.lstrip("#")
    return np.array([int(color[i:i + 2], 16) for i in (0, 2, 4)], dtype=float)


def _boundary(mask: np.ndarray) -> np.ndarray:
    """Pixels of ``mask`` that touch a non-mask pixel (4-neighbourhood)."""
    padded = np.pad(mask, 1, constant_values=False)
    interior = padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
    return mask & ~interior


def overlay_mask(image: np.ndarray, mask: np.ndarray, color: str, opacity: float, outline: bool = True) -> np.ndarray:
    """Blend a coloured mask onto an RGB image. ``opacity`` (0–1) sets the fill; outlines stay solid."""
    if image.shape[:2] != mask.shape:
        raise ValueError(f"image {image.shape[:2]} and mask {mask.shape} sizes differ")
    if not 0 <= opacity <= 1:
        raise ValueError(f"opacity must be between 0 and 1, got {opacity}")
    out = image.astype(float).copy()
    rgb = _hex_to_rgb(color)
    out[mask] = (1 - opacity) * out[mask] + opacity * rgb
    if outline:
        out[_boundary(mask)] = rgb
    return np.clip(out, 0, 255).astype(np.uint8)


def overlay_errors(image: np.ndarray, prediction: np.ndarray, ground_truth: np.ndarray, opacity: float) -> np.ndarray:
    """TP green / FP orange / FN red on top of the image, using the colours of ``error_overlay``."""
    rgba = error_overlay(prediction, ground_truth)
    if image.shape[:2] != rgba.shape[:2]:
        raise ValueError("image and masks have different sizes")
    coloured = rgba[..., 3] > 0
    out = image.astype(float).copy()
    out[coloured] = (1 - opacity) * out[coloured] + opacity * rgba[coloured, :3]
    return np.clip(out, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- explanations
def priority_band(score: float, bands: dict[str, float]) -> tuple[str, str]:
    """Display band for a score: ("Higher" | "Medium" | "Lower" review priority, colour).

    Bands are a display convention from ``config.yaml`` (``app.priority_bands``), not a statistic.
    """
    if score >= bands["high"]:
        return "Higher review priority", PALETTE["red"]
    if score >= bands["medium"]:
        return "Medium review priority", PALETTE["orange"]
    return "Lower review priority", PALETTE["teal"]


def _format_value(value: float, unit: str) -> str:
    if pd.isna(value):
        return "not measurable"
    return f"{100 * value:.0f}%" if unit == "percent" else f"{value:.2f}"


def component_breakdown(row: pd.Series, scoring_config: dict) -> pd.DataFrame:
    """Per-component table for one scored tile, built only from saved values.

    Columns: component, label, measured (formatted), validation_5th, validation_95th, norm, points,
    max_points, position (plain-language place of the value within the validation range).
    """
    weights = scoring_config["weights"]
    cols = scoring_config["component_columns"]
    lo_pct, hi_pct = scoring_config.get("percentiles", [5, 95])
    rows = []
    for name, weight in weights.items():
        info = COMPONENTS[name]
        lo, hi = scoring_config["bounds"][cols[name]]
        value = row[f"{name}_value"]
        norm = float(row[f"{name}_norm"])
        if name == "shape_irregularity" and bool(row.get("shape_missing", False)):
            position = "no predicted region large enough to measure; counted as 0"
        elif pd.isna(value):
            position = "not measurable"
        elif value >= hi:
            position = f"at or above the validation {hi_pct:g}th percentile, so capped at the maximum"
        elif value <= lo:
            position = f"at or below the validation {lo_pct:g}th percentile, so it adds nothing"
        else:
            position = f"{100 * norm:.0f}% of the way between the validation {lo_pct:g}th and {hi_pct:g}th percentiles"
        rows.append(dict(component=name, label=info["label"], measures=info["measures"],
                         measured=_format_value(value, info["unit"]),
                         validation_low=_format_value(lo, info["unit"]), validation_high=_format_value(hi, info["unit"]),
                         norm=norm, points=float(row[f"{name}_points"]), max_points=100.0 * weight, position=position))
    return pd.DataFrame(rows)


def explain_tile(row: pd.Series, scoring_config: dict) -> list[str]:
    """Plain-language explanation of one tile's score: a headline, then one sentence per component.

    Every sentence quotes the tile's measured value and the frozen validation bounds. Nothing is
    inferred about errors; the score is a review priority.
    """
    weights = scoring_config["weights"]
    headline = explain_score(row, weights).replace("Review priority", "This tile has review priority", 1)
    sentences = [headline]
    for item in component_breakdown(row, scoring_config).itertuples():
        sentences.append(f"**{item.label}** ({item.measures}): {item.measured}. This is {item.position}, "
                         f"giving {item.points:.1f} of {item.max_points:.0f} points.")
    return sentences


def compare_to_random(difference: float, ci: list[float] | tuple[float, float]) -> str:
    """Plain-language verdict for an ECR difference against random, from its bootstrap CI."""
    lo, hi = ci
    if lo > 0:
        return "better than random review (95% CI above zero)"
    if hi < 0:
        return "worse than random review (95% CI below zero)"
    return "not distinguishable from random review (95% CI includes zero)"


def markdown_section(path: Path | str, heading_contains: str) -> str | None:
    """Return the body of the first ``## `` section whose heading contains the given text, or None."""
    path = Path(path)
    if not path.is_file():
        return None
    text = path.read_text()
    match = re.search(rf"^## [^\n]*{re.escape(heading_contains)}[^\n]*\n(.*?)(?=^## |\Z)", text, flags=re.M | re.S)
    return match.group(1).strip() if match else None
