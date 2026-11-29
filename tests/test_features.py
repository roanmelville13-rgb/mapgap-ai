import math

import numpy as np
import pytest

from mapgap.features import (building_coverage, confidence_features, connected_region_features,
                             extract_tile_features, label_regions, shape_features)


def test_empty_mask(empty):
    f = extract_tile_features(empty)
    assert f["coverage"] == 0.0
    assert f["n_regions"] == 0 and f["large_region_share"] == 0.0
    assert math.isnan(f["shape_irregularity"])  # no region to measure: explicit NaN, not a guess


def test_full_mask(full):
    f = extract_tile_features(full)
    assert f["coverage"] == 1.0
    assert f["n_regions"] == 1 and f["largest_to_median"] == 1.0


def test_coverage_with_no_valid_pixels(single_building):
    assert building_coverage(single_building, valid=np.zeros_like(single_building)) == 0.0


def test_coverage_ignores_invalid_pixels(single_building):
    valid = np.zeros_like(single_building); valid[:32] = True
    assert building_coverage(single_building, valid) == pytest.approx(400 / (32 * 64))


def test_single_building(single_building):
    f = connected_region_features(single_building)
    assert f["n_regions"] == 1 and f["largest_region_px"] == 400


def test_separated_buildings(separated_buildings):
    f = connected_region_features(separated_buildings)
    assert f["n_regions"] == 4 and f["largest_to_median"] == 1.0 and f["large_region_share"] == 0.0


def test_touching_buildings_merge_into_one_region(touching_buildings):
    """Documents the core problem: two touching buildings look like ONE region in a semantic mask."""
    _, areas = label_regions(touching_buildings)
    assert len(areas) == 1 and areas[0] == 200


def test_diagonal_touch_depends_on_connectivity():
    m = np.zeros((10, 10), dtype=bool); m[2:4, 2:4] = True; m[4:6, 4:6] = True
    assert len(label_regions(m, connectivity=1)[1]) == 2
    assert len(label_regions(m, connectivity=2)[1]) == 1


def test_large_region_share_flags_one_big_blob(separated_buildings):
    m = separated_buildings.copy(); m[20:38, 14:50] = True  # one blob much larger than the rest
    f = connected_region_features(m, large_region_factor=3.0)
    assert f["large_region_share"] > 0.5


def test_square_more_compact_than_l_shape():
    sq = np.zeros((40, 40), dtype=bool); sq[5:25, 5:25] = True
    ell = np.zeros((40, 40), dtype=bool); ell[5:35, 5:10] = True; ell[30:35, 5:35] = True
    assert shape_features(sq)["shape_irregularity"] < shape_features(ell)["shape_irregularity"]


def test_shape_irregularity_in_range(separated_buildings):
    assert 0.0 <= shape_features(separated_buildings)["shape_irregularity"] <= 1.0


def test_missing_probability_map_omits_confidence_features(single_building):
    assert confidence_features(None) == {}
    assert "mean_confidence" not in extract_tile_features(single_building, confidences=None)


def test_confidence_features_computed_when_given():
    f = confidence_features([0.65, 0.9, 0.8])
    assert f["mean_confidence"] == pytest.approx(0.7833, abs=1e-3)
    assert f["low_confidence_share"] == pytest.approx(1 / 3)


def test_confidence_out_of_range_rejected():
    with pytest.raises(ValueError):
        confidence_features([1.2])
