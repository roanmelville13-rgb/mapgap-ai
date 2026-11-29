"""Tests for the app's data helpers (synthetic data only) and an empty-state smoke test of the app."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from mapgap.app_data import (compare_to_random, component_breakdown, display_order, explain_tile, load_results,
                             load_tile_layers, load_tile_table, markdown_section, overlay_errors, overlay_mask,
                             priority_band)
from mapgap.config import REPO_ROOT

CONFIG = {"weights": {"coverage": 0.35, "connected_region": 0.40, "shape_irregularity": 0.25},
          "component_columns": {"coverage": "coverage", "connected_region": "large_region_share",
                                "shape_irregularity": "shape_irregularity"},
          "percentiles": [5, 95],
          "bounds": {"coverage": [0.1, 0.5], "large_region_share": [0.0, 0.8], "shape_irregularity": [0.3, 0.7]}}


def scored_row(**over) -> pd.Series:
    row = dict(coverage_value=0.6, coverage_norm=1.0, coverage_points=35.0,
               connected_region_value=0.4, connected_region_norm=0.5, connected_region_points=20.0,
               shape_irregularity_value=0.2, shape_irregularity_norm=0.0, shape_irregularity_points=0.0,
               shape_missing=False, risk_score=55.0)
    row.update(over)
    return pd.Series(row)


def test_missing_results_return_none(tmp_path):
    results = load_results(tmp_path)
    assert all(v is None for v in results.values())
    assert load_tile_table(results) is None


def test_tile_layers_missing_files(tmp_path):
    assert load_tile_layers("nope", tmp_path) == {"image": None, "prediction": None, "ground_truth": None}


def test_explanation_quotes_measured_values():
    text = " ".join(explain_tile(scored_row(), CONFIG))
    assert "60%" in text and "35.0 of 35 points" in text          # capped coverage
    assert "50% of the way" in text and "20.0 of 40 points" in text  # mid-range connected region
    assert "adds nothing" in text                                  # below the 5th percentile
    assert "error" not in text.lower()                             # never claims an error


def test_breakdown_handles_missing_shape():
    row = scored_row(shape_irregularity_value=np.nan, shape_missing=True)
    b = component_breakdown(row, CONFIG).set_index("component")
    assert "counted as 0" in b.loc["shape_irregularity", "position"]
    assert b.points.sum() == pytest.approx(55.0)


def test_priority_bands():
    bands = {"high": 70, "medium": 40}
    assert priority_band(70, bands)[0].startswith("Higher")
    assert priority_band(69.9, bands)[0].startswith("Medium")
    assert priority_band(0, bands)[0].startswith("Lower")


def test_compare_to_random():
    assert compare_to_random(0.01, (-0.03, 0.05)).startswith("not distinguishable")
    assert compare_to_random(0.05, (0.01, 0.09)).startswith("better")
    assert compare_to_random(-0.05, (-0.09, -0.01)).startswith("worse")


def test_display_order_breaks_ties_by_tile_id():
    t = pd.DataFrame({"tile_id": ["b", "a", "c"], "risk_score": [100.0, 100.0, 50.0]})
    assert display_order(t)[["rank", "tile_id"]].values.tolist() == [[1, "a"], [2, "b"], [3, "c"]]


def test_overlays():
    img = np.zeros((4, 4, 3), np.uint8)
    pred = np.zeros((4, 4), bool); pred[:2] = True
    gt = np.zeros((4, 4), bool); gt[:, :2] = True
    out = overlay_mask(img, pred, "#14B8A6", 0.5)
    assert out.shape == img.shape and out[3, 3].sum() == 0 and out[0, 0].sum() > 0
    err = overlay_errors(img, pred, gt, 1.0)
    assert tuple(err[0, 0]) == (40, 167, 69) and tuple(err[0, 3]) == (255, 140, 0) and tuple(err[3, 0]) == (220, 20, 60)
    with pytest.raises(ValueError):
        overlay_mask(img, np.zeros((3, 3), bool), "#000000", 0.5)
    with pytest.raises(ValueError):
        overlay_mask(img, pred, "#000000", 1.5)


def test_markdown_section(tmp_path):
    f = tmp_path / "F.md"
    f.write_text("# T\n## 1. Intro\nhello\n## 8. Limitations\n1. small\n2. labels\n")
    assert markdown_section(f, "Limitations") == "1. small\n2. labels"
    assert markdown_section(f, "Missing") is None
    assert markdown_section(tmp_path / "none.md", "Limitations") is None


@pytest.mark.parametrize("page", ["Overview", "Map Explorer", "Risk Analysis", "Review Queue", "Evaluation",
                                  "About the Research"])
def test_app_pages_show_empty_state_without_results(tmp_path, monkeypatch, page):
    """With an empty results folder every page renders an empty state and raises nothing."""
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("MAPGAP_RESULTS_DIR", str(tmp_path))
    monkeypatch.setenv("MAPGAP_DATA_DIR", str(tmp_path))
    at = AppTest.from_file(str(REPO_ROOT / "app" / "main.py"), default_timeout=60)
    at.session_state["page"] = page
    at.run()
    assert not at.exception
    if page != "About the Research":
        assert any("not available yet" in i.value for i in at.info)


@pytest.mark.parametrize("evaluation_mode", [False, True])
@pytest.mark.parametrize("page", ["Overview", "Map Explorer", "Risk Analysis", "Review Queue", "Evaluation",
                                  "About the Research"])
def test_app_pages_run_on_saved_results(page, evaluation_mode):
    """Smoke test on the real saved results (skipped in a clean clone before the pipeline has run)."""
    from streamlit.testing.v1 import AppTest

    if not (REPO_ROOT / "results" / "metrics" / "risk_scores.csv").is_file():
        pytest.skip("results not generated yet")
    at = AppTest.from_file(str(REPO_ROOT / "app" / "main.py"), default_timeout=60)
    at.session_state["page"] = page
    at.session_state["evaluation_mode"] = evaluation_mode
    at.run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "confirmed error" not in text.lower().replace("not confirmed errors", "").replace("not a confirmed", "")
