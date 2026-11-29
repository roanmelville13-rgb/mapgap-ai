import json

import numpy as np
import pandas as pd
import pytest

from mapgap.prioritization import rank_tiles
from mapgap.risk_scoring import (COMPONENT_COLUMNS, explain_score, fit_normalizer, fit_scoring_config,
                                 load_scoring_config, normalize, risk_score, save_scoring_config, score_tiles)

WEIGHTS = {"coverage": 0.35, "connected_region": 0.40, "shape_irregularity": 0.25}
COLS = list(COMPONENT_COLUMNS.values())


@pytest.fixture
def table() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(rng.uniform(0, 1, size=(50, 3)), columns=COLS, index=[f"t{i:02d}" for i in range(50)])


@pytest.fixture
def config(table) -> dict:
    return fit_scoring_config(table, WEIGHTS)


def test_scores_within_0_100(table, config):
    assert score_tiles(table, config)["risk_score"].between(0, 100).all()


def test_unseen_extreme_values_are_clipped(config):
    extreme = pd.DataFrame([[50.0, 50.0, 50.0], [-5.0, -5.0, -5.0]], columns=COLS, index=["hi", "lo"])
    scores = score_tiles(extreme, config)["risk_score"]
    assert scores["hi"] == pytest.approx(100.0) and scores["lo"] == 0.0


def test_contributions_add_up_to_score(table, config):
    s = score_tiles(table, config)
    points = s[[f"{n}_points" for n in WEIGHTS]].sum(axis=1)
    assert np.allclose(points, s["risk_score"])


def test_each_contribution_capped_by_its_weight(table, config):
    s = score_tiles(table, config)
    for name, w in WEIGHTS.items():
        assert s[f"{name}_points"].between(0, 100 * w + 1e-9).all()


def test_normalisation_uses_reference_only(table):
    """Fitting on validation tiles must not change when test tiles change."""
    validation, test = table.iloc[:25], table.iloc[25:]
    c1 = fit_scoring_config(validation, WEIGHTS)
    c2 = fit_scoring_config(validation, WEIGHTS)
    weird_test = test * 100
    assert c1 == c2
    assert score_tiles(validation, c1)["risk_score"].equals(score_tiles(validation, fit_scoring_config(validation, WEIGHTS))["risk_score"])
    assert score_tiles(weird_test, c1)["risk_score"].max() <= 100


def test_one_outlier_does_not_squash_others(table):
    with_outlier = table.copy(); with_outlier.iloc[0] = 1000.0
    norm = normalize(with_outlier, fit_normalizer(with_outlier, COLS))
    assert norm.iloc[1:].std().min() > 0.1


def test_constant_feature_gives_zero_not_division_error():
    t = pd.DataFrame({c: [0.3] * 5 for c in COLS})
    assert (normalize(t, fit_normalizer(t, COLS)) == 0.0).all().all()


def test_missing_shape_scored_as_zero_and_flagged(table, config):
    t = table.copy(); t.loc["t00", "shape_irregularity"] = np.nan
    s = score_tiles(t, config)
    assert s.loc["t00", "shape_irregularity_points"] == 0.0 and bool(s.loc["t00", "shape_missing"])
    assert not s.drop(index="t00")["shape_missing"].any()


def test_nan_in_other_feature_still_rejected(table, config):
    t = table.copy(); t.loc["t00", "coverage"] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        score_tiles(t, config)


@pytest.mark.parametrize("weights", [{"coverage": 0.5, "connected_region": 0.4, "shape_irregularity": 0.25},
                                     {"coverage": 1.2, "connected_region": -0.2, "shape_irregularity": 0.0},
                                     {"coverage": 0.5, "made_up": 0.5}])
def test_bad_weights_rejected(table, weights):
    with pytest.raises(ValueError):
        fit_scoring_config(table, weights)


def test_config_json_round_trip(tmp_path, table, config):
    path = tmp_path / "scoring.json"
    save_scoring_config(config, path)
    loaded = load_scoring_config(path)
    assert json.loads(path.read_text())["reference_split"] == "validation"
    assert score_tiles(table, loaded)["risk_score"].equals(score_tiles(table, config)["risk_score"])


def test_identical_features_tie_and_rank_by_tile_id(config):
    t = pd.DataFrame([[0.5, 0.5, 0.5]] * 3, columns=COLS, index=["t_c", "t_a", "t_b"])
    s = score_tiles(t, config)["risk_score"]
    assert s.nunique() == 1
    assert rank_tiles(s).tolist() == ["t_a", "t_b", "t_c"]


def test_plain_risk_score_raises_on_nan(table):
    norm = normalize(table, fit_normalizer(table, COLS)); norm.iloc[0, 0] = np.nan
    with pytest.raises(ValueError):
        risk_score(norm, WEIGHTS)


def test_explanation_uses_measured_components(table, config):
    s = score_tiles(table, config)
    top = s["risk_score"].idxmax(); low = s["risk_score"].idxmin()
    assert "mainly because" in explain_score(s.loc[top], WEIGHTS)
    assert "error" not in explain_score(s.loc[top], WEIGHTS).lower()
    zero = s.loc[low].copy(); zero[[f"{n}_points" for n in WEIGHTS]] = 0; zero["risk_score"] = 0
    assert "none of the indicators" in explain_score(zero, WEIGHTS)
