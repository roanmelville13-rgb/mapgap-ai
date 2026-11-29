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
