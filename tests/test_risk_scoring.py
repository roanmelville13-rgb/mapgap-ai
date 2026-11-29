import numpy as np
import pandas as pd
import pytest

from mapgap.risk_scoring import COMPONENT_COLUMNS, explain_score, fit_normalizer, normalize, risk_score

WEIGHTS = {"coverage": 0.35, "connected_region": 0.40, "shape_irregularity": 0.25}
COLS = list(COMPONENT_COLUMNS.values())


@pytest.fixture
def table() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(rng.uniform(0, 1, size=(50, 3)), columns=COLS, index=[f"t{i:02d}" for i in range(50)])


def test_scores_within_0_100(table):
    scores = risk_score(normalize(table, fit_normalizer(table, COLS)), WEIGHTS)
    assert scores.between(0, 100).all()


def test_unseen_extreme_values_are_clipped(table):
    bounds = fit_normalizer(table, COLS)
    extreme = pd.DataFrame([[50.0, 50.0, 50.0], [-5.0, -5.0, -5.0]], columns=COLS, index=["hi", "lo"])
    scores = risk_score(normalize(extreme, bounds), WEIGHTS)
    assert scores["hi"] == 100.0 and scores["lo"] == 0.0


def test_one_outlier_does_not_squash_others(table):
    with_outlier = table.copy(); with_outlier.iloc[0] = 1000.0
    norm = normalize(with_outlier, fit_normalizer(with_outlier, COLS))
    assert norm.iloc[1:].std().min() > 0.1  # other tiles still spread out


def test_constant_feature_gives_zero_not_division_error():
    t = pd.DataFrame({c: [0.3] * 5 for c in COLS})
    assert (normalize(t, fit_normalizer(t, COLS)) == 0.0).all().all()


@pytest.mark.parametrize("weights", [{"coverage": 0.5, "connected_region": 0.4, "shape_irregularity": 0.25},
                                     {"coverage": 1.2, "connected_region": -0.2, "shape_irregularity": 0.0}])
def test_bad_weights_rejected(table, weights):
    with pytest.raises(ValueError):
        risk_score(normalize(table, fit_normalizer(table, COLS)), weights)


def test_nan_feature_rejected(table):
    t = table.copy(); t.iloc[0, 2] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        risk_score(normalize(t, fit_normalizer(table, COLS)), WEIGHTS)


def test_explanation_lists_every_component(table):
    norm = normalize(table, fit_normalizer(table, COLS))
    assert len(explain_score(norm.iloc[0], WEIGHTS)) == 3
