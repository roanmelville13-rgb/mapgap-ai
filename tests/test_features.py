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
    assert f["n_regions"] == 1 and f["largest_region_m2"] == 400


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
    assert "confidence_mean" not in extract_tile_features(single_building, confidences=None)


def test_confidence_features_computed_when_given():
    f = confidence_features([0.65, 0.9, 0.8])
    assert f["confidence_mean"] == pytest.approx(0.7833, abs=1e-3)
    assert f["confidence_low_share"] == pytest.approx(1 / 3)


def test_confidence_out_of_range_rejected():
    with pytest.raises(ValueError):
        confidence_features([1.2])


# ---- added with the real feature table ----
import pandas as pd

from mapgap.features import drop_ground_truth_columns, uncertainty_features


def test_region_areas_in_square_metres(single_building):
    f = connected_region_features(single_building, pixel_area_m2=0.0625)  # 0.25 m pixels
    assert f["largest_region_m2"] == pytest.approx(25.0)
    assert f["regions_per_ha"] == pytest.approx(1 / (64 * 64 * 0.0625 / 10_000))


def test_square_compactness_close_to_theory():
    sq = np.zeros((60, 60), dtype=bool); sq[10:50, 10:50] = True
    c = shape_features(sq)["mean_compactness"]
    assert 0.7 < c <= 0.95  # pi/4 = 0.785 for a perfect square; pixel perimeters are approximate


def test_solidity_lower_for_l_shape():
    sq = np.zeros((40, 40), dtype=bool); sq[5:25, 5:25] = True
    ell = np.zeros((40, 40), dtype=bool); ell[5:35, 5:10] = True; ell[30:35, 5:35] = True
    assert shape_features(ell)["mean_solidity"] < shape_features(sq)["mean_solidity"] == pytest.approx(1.0)


def test_tiny_specks_ignored_for_shape():
    m = np.zeros((20, 20), dtype=bool); m[2, 2] = True; m[10, 10] = True
    assert math.isnan(shape_features(m, min_region_px=16)["shape_irregularity"])


def test_valid_mask_shape_mismatch(single_building):
    with pytest.raises(ValueError, match="does not match"):
        building_coverage(single_building, valid=np.ones((10, 10), dtype=bool))


def test_no_probability_map_means_no_uncertainty_features(single_building):
    assert uncertainty_features(None) == {}
    assert not any("uncertainty" in k for k in extract_tile_features(single_building))


def test_uncertainty_from_real_probabilities():
    p = np.array([[0.5, 1.0], [0.0, 0.75]])
    f = uncertainty_features(p)
    assert f["mean_uncertainty"] == pytest.approx((1 + 0 + 0 + 0.5) / 4)


def test_uncertainty_rejects_binary_masks_dressed_as_probabilities():
    with pytest.raises(ValueError):
        uncertainty_features(np.full((4, 4), 255))


def test_drop_ground_truth_columns():
    t = pd.DataFrame(columns=["tile_id", "region", "gt_coverage", "iou", "error_severity", "coverage", "label_licence"])
    kept = drop_ground_truth_columns(t, keep=["label_licence"]).columns.tolist()
    assert kept == ["tile_id", "region", "coverage", "label_licence"]


# ---- polygon-level features (model's own outlines) ----
from shapely.geometry import Polygon, box as sbox

from mapgap.features import polygon_features


def test_polygon_features_empty():
    f = polygon_features([], tile_area_m2=10_000)
    assert f["poly_largest_m2"] == 0 and math.isnan(f["poly_compactness"]) and f["poly_count_per_ha"] == 0


def test_touching_polygons_stay_separate():
    """Two outlines sharing a wall are ONE region in a mask but TWO polygons here."""
    f = polygon_features([sbox(0, 0, 10, 10), sbox(10, 0, 20, 10)], tile_area_m2=10_000)
    assert f["poly_largest_m2"] == 100 and f["poly_largest_to_median"] == 1.0
    assert f["poly_touching_share"] == 1.0


def test_one_merged_outline_flagged_as_large():
    polys = [sbox(i * 20, 0, i * 20 + 8, 8) for i in range(5)] + [sbox(0, 50, 60, 80)]
    f = polygon_features(polys, tile_area_m2=10_000)
    assert f["poly_largest_m2"] == 1800 and f["poly_large_share"] > 0.8 and f["poly_touching_share"] == 0.0


def test_polygon_square_compactness_is_exact():
    f = polygon_features([sbox(0, 0, 10, 10)], tile_area_m2=10_000)
    assert f["poly_compactness"] == pytest.approx(math.pi / 4) and f["poly_solidity"] == pytest.approx(1.0)


def test_polygon_l_shape_less_solid():
    ell = Polygon([(0, 0), (30, 0), (30, 5), (5, 5), (5, 30), (0, 30)])
    assert polygon_features([ell], tile_area_m2=10_000)["poly_solidity"] < 0.6


def test_polygon_count_per_ha():
    f = polygon_features([sbox(0, 0, 1, 1)] * 3, tile_area_m2=20_000)
    assert f["poly_count_per_ha"] == pytest.approx(1.5)
