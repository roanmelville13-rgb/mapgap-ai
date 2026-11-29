import numpy as np
import math

import pandas as pd
import pytest

from mapgap.prioritization import (budget_to_k, error_capture_rate, oracle_capture_rate,
                                   random_baseline, rank_tiles)

ERRORS = pd.Series([0.9, 0.1, 0.5, 0.0, 0.5], index=["a", "b", "c", "d", "e"])


def test_ties_broken_by_tile_id():
    scores = pd.Series([50.0, 50.0, 80.0, 50.0], index=["t3", "t1", "t9", "t2"])
    assert rank_tiles(scores).tolist() == ["t9", "t1", "t2", "t3"]


def test_ranking_is_deterministic_regardless_of_input_order():
    s1 = pd.Series([1.0, 1.0, 1.0], index=["c", "a", "b"])
    assert rank_tiles(s1).tolist() == rank_tiles(s1.sample(frac=1, random_state=3)).tolist() == ["a", "b", "c"]


def test_nan_score_rejected():
    with pytest.raises(ValueError):
        rank_tiles(pd.Series([1.0, float("nan")], index=["a", "b"]))


@pytest.mark.parametrize("n,budget,k", [(10, 0.1, 1), (10, 0.2, 2), (5, 0.2, 1), (7, 0.5, 4), (3, 0.01, 1)])
def test_budget_to_k(n, budget, k):
    assert budget_to_k(n, budget) == k


def test_oracle_capture():
    assert oracle_capture_rate(ERRORS, 0.2) == pytest.approx(0.9 / 2.0)


def test_capture_rate_between_0_and_1():
    scores = pd.Series([1, 2, 3, 4, 5], index=ERRORS.index, dtype=float)
    assert 0.0 <= error_capture_rate(scores, ERRORS, 0.4) <= 1.0


def test_capture_rate_undefined_without_errors():
    zeros = pd.Series([0.0, 0.0], index=["a", "b"])
    assert math.isnan(error_capture_rate(zeros, zeros, 0.5))


def test_random_baseline_reproducible_and_near_budget():
    r1 = random_baseline(ERRORS, 0.4, n_repeats=2000, seed=7)
    assert r1 == random_baseline(ERRORS, 0.4, n_repeats=2000, seed=7)
    assert r1["mean"] == pytest.approx(0.4, abs=0.03)  # random review catches ~budget share on average


# ---- tie rule: expected value over random tie order ----
from mapgap.prioritization import (capture_rate_random_ties, mean_selected_error, precision_at_k,
                                   selection_weights)


def test_selection_weights_split_tied_group():
    scores = pd.Series([100.0, 100.0, 100.0, 50.0], index=["a", "b", "c", "d"])
    w = selection_weights(scores, k=2)
    assert w.tolist() == pytest.approx([2 / 3, 2 / 3, 2 / 3, 0.0]) and w.sum() == pytest.approx(2)


def test_selection_weights_no_ties_are_zero_or_one():
    scores = pd.Series([4.0, 3.0, 2.0, 1.0], index=list("abcd"))
    assert selection_weights(scores, k=2).tolist() == [1.0, 1.0, 0.0, 0.0]


def test_tie_order_cannot_help_or_hurt():
    """Renaming tiles (which changes tile-ID order) must not change the evaluation result."""
    errors = pd.Series([0.9, 0.1, 0.5, 0.2], index=["a", "b", "c", "d"])
    scores = pd.Series([100.0, 100.0, 100.0, 10.0], index=["a", "b", "c", "d"])
    renamed = {"a": "z", "b": "a", "c": "m", "d": "d"}
    r1 = error_capture_rate(scores, errors, 0.25)
    r2 = error_capture_rate(scores.rename(renamed), errors.rename(renamed), 0.25)
    assert r1 == pytest.approx(r2) == pytest.approx((0.9 + 0.1 + 0.5) / 3 / 1.7)


def test_expected_value_matches_random_tie_simulation():
    rng = np.random.default_rng(3)
    errors = pd.Series(rng.uniform(0, 1, 20), index=[f"t{i:02d}" for i in range(20)])
    scores = pd.Series(np.repeat([100.0, 80.0, 50.0, 10.0], 5), index=errors.index)  # big tied groups
    sim = capture_rate_random_ties(scores, errors, 0.3, n_repeats=20000, seed=1)
    assert error_capture_rate(scores, errors, 0.3) == pytest.approx(sim["mean"], abs=0.005)


def test_mean_selected_error_and_precision_with_ties():
    errors = pd.Series([0.8, 0.2, 0.6, 0.1], index=list("abcd"))
    scores = pd.Series([5.0, 5.0, 1.0, 0.0], index=list("abcd"))
    assert mean_selected_error(scores, errors, 0.25) == pytest.approx(0.5)  # k=1: half of a + half of b
    assert precision_at_k(scores, errors, 0.25, high_error_threshold=0.5) == pytest.approx(0.5)


def test_mismatched_tiles_rejected():
    with pytest.raises(ValueError):
        error_capture_rate(pd.Series([1.0], index=["a"]), pd.Series([1.0], index=["b"]), 0.5)
