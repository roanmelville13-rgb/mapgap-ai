import numpy as np
import pytest
from affine import Affine
from shapely.geometry import box

from mapgap.data_loader import check_same_shape, polygons_to_mask, validate_mask


def test_validate_accepts_zero_one_ints():
    assert validate_mask(np.array([[0, 1], [1, 0]])).dtype == bool


def test_validate_rejects_3d():
    with pytest.raises(ValueError, match="2-D"):
        validate_mask(np.zeros((4, 4, 3)))


def test_validate_rejects_probabilities():
    with pytest.raises(ValueError, match="0/1"):
        validate_mask(np.full((4, 4), 0.5))


def test_validate_rejects_empty_array():
    with pytest.raises(ValueError, match="empty"):
        validate_mask(np.zeros((0, 0)))


def test_mismatched_shapes_raise():
    with pytest.raises(ValueError, match="Shape mismatch"):
        check_same_shape(np.zeros((64, 64)), np.zeros((32, 64)))


def test_polygons_to_mask_burns_square():
    # 1 m pixels, origin at (0, 10): a 4x4 m box should cover 16 pixels
    mask = polygons_to_mask([box(2, 2, 6, 6)], Affine(1, 0, 0, 0, -1, 10), (10, 10))
    assert mask.sum() == 16


def test_polygons_to_mask_no_polygons_gives_empty():
    assert polygons_to_mask([], Affine.identity(), (5, 5)).sum() == 0
