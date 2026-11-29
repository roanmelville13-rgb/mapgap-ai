import math

import numpy as np
import pytest

from mapgap.evaluation import error_overlay, tile_iou, tile_metrics


def test_perfect_prediction(single_building):
    m = tile_metrics(single_building, single_building)
    assert m["iou"] == 1.0 and m["error_severity"] == 0.0 and m["fn_rate"] == 0.0 and m["fp_share"] == 0.0


def test_completely_wrong_prediction(single_building):
    m = tile_metrics(~single_building, single_building)
    assert m["iou"] == 0.0 and m["error_severity"] == 1.0 and m["fn_rate"] == 1.0 and m["fp_share"] == 1.0


def test_both_empty_counts_as_perfect(empty):
    m = tile_metrics(empty, empty)
    assert m["iou"] == 1.0 and math.isnan(m["fn_rate"]) and math.isnan(m["fp_share"])


def test_empty_prediction_on_buildings(empty, single_building):
    m = tile_metrics(empty, single_building)
    assert m["iou"] == 0.0 and m["fn_rate"] == 1.0 and math.isnan(m["fp_share"])


def test_full_prediction(full, single_building):
    assert tile_iou(full, single_building) == pytest.approx(400 / 4096)


def test_half_overlap():
    a = np.zeros((10, 10), bool); a[:, :6] = True
    b = np.zeros((10, 10), bool); b[:, 4:] = True
    assert tile_iou(a, b) == pytest.approx(20 / 100)


def test_mismatched_shapes_raise(single_building):
    with pytest.raises(ValueError, match="Shape mismatch"):
        tile_iou(single_building, np.zeros((32, 32), bool))


def test_error_overlay_colours(single_building, empty):
    ov = error_overlay(single_building, empty)  # all predicted pixels are false positives
    assert ov.shape == (64, 64, 4) and (ov[single_building][:, :3] == (255, 140, 0)).all()


def test_both_empty_flagged(empty):
    assert tile_metrics(empty, empty)["both_empty"] is True


def test_fp_rate_uses_background(single_building, full):
    m = tile_metrics(full, single_building)  # every background pixel predicted as building
    assert m["fp_rate"] == 1.0 and m["fn_rate"] == 0.0


def test_fp_rate_nan_when_gt_is_all_building(full):
    assert math.isnan(tile_metrics(full, full)["fp_rate"])


def test_pooled_iou():
    from mapgap.evaluation import pooled_iou
    rows = [dict(tp=10, fp=0, fn=0), dict(tp=0, fp=5, fn=5)]
    assert pooled_iou(rows) == pytest.approx(10 / 20)
