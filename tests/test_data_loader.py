import pandas as pd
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


# ---- real-file readers, tested on a tiny synthetic GeoTIFF written to a temp folder ----
import geopandas as gpd
import rasterio

from mapgap.data_loader import (check_alignment, labels_to_tile_mask, load_label_polygons,
                                read_image_window, read_scene_info)

CRS = "EPSG:32630"


@pytest.fixture
def geotiff(tmp_path):
    """100 x 100 px RGBA image, 1 m pixels, top-left corner at (1000, 2000) in UTM 30N.
    Left half has alpha 255, right half alpha 0 (no imagery)."""
    data = np.zeros((4, 100, 100), dtype=np.uint8)
    data[0] = 200
    data[3, :, :50] = 255
    path = tmp_path / "scene.tif"
    with rasterio.open(path, "w", driver="GTiff", width=100, height=100, count=4, dtype="uint8",
                       crs=CRS, transform=Affine(1, 0, 1000, 0, -1, 2000)) as dst:
        dst.write(data)
    return path


def test_read_scene_info(geotiff):
    info = read_scene_info(geotiff)
    assert info["crs"] == CRS and info["width"] == 100 and info["bounds"] == (1000, 1900, 1100, 2000)


def test_read_image_window_resamples_and_reports_valid(geotiff):
    rgb, valid, transform, crs = read_image_window(geotiff, (1000, 1900, 1100, 2000), out_px=50)
    assert rgb.shape == (50, 50, 3) and rgb[..., 0].max() == 200
    assert transform.a == 2.0 and (transform.c, transform.f) == (1000, 2000)
    assert valid[:, :25].all() and not valid[:, 25:].any()


def test_read_image_window_outside_bounds_raises(geotiff):
    with pytest.raises(ValueError, match="not fully inside"):
        read_image_window(geotiff, (1050, 1950, 1150, 2050), out_px=10)


def test_read_image_window_invalid_bounds_raises(geotiff):
    with pytest.raises(ValueError, match="Invalid bounds"):
        read_image_window(geotiff, (1100, 1900, 1000, 2000), out_px=10)


def test_labels_rasterised_in_the_right_place():
    labels = gpd.GeoDataFrame(geometry=[box(1010, 1980, 1020, 1990)], crs=CRS)  # 10 x 10 m
    mask = labels_to_tile_mask(labels, CRS, Affine(1, 0, 1000, 0, -1, 2000), (100, 100))
    assert mask.sum() == 100
    assert mask[10:20, 10:20].all()  # rows 10-19 (y 1990..1980), cols 10-19 (x 1010..1020)


def test_alignment_crs_mismatch_raises():
    labels = gpd.GeoDataFrame(geometry=[box(0, 0, 1, 1)], crs="EPSG:4326")
    with pytest.raises(ValueError, match="CRS mismatch"):
        check_alignment(labels, CRS, (0, 0, 10, 10))


def test_alignment_no_overlap_raises():
    labels = gpd.GeoDataFrame(geometry=[box(5000, 5000, 5010, 5010)], crs=CRS)
    with pytest.raises(ValueError, match="inside the tile"):
        check_alignment(labels, CRS, (0, 0, 100, 100), min_overlap_fraction=0.01)


def test_load_label_polygons_reprojects(tmp_path):
    path = tmp_path / "labels.geojson"
    gpd.GeoDataFrame(geometry=[box(-0.24, 5.61, -0.2399, 5.6101)], crs="EPSG:4326").to_file(path)
    labels = load_label_polygons(path, CRS)
    assert labels.crs.to_epsg() == 32630 and 100 < labels.area.iloc[0] < 150  # ~11 m x 11 m


def test_load_label_polygons_missing_file():
    with pytest.raises(FileNotFoundError):
        load_label_polygons("does/not/exist.geojson", CRS)


def test_estimate_scene_shift_recovers_known_offset():
    from mapgap.data_loader import apply_shift, estimate_scene_shift
    rng = np.random.default_rng(1)
    boxes = [box(x, y, x + rng.uniform(4, 10), y + rng.uniform(4, 10))
             for x, y in rng.uniform(5, 85, size=(40, 2))]
    labels = gpd.GeoDataFrame(geometry=boxes, crs=CRS)
    preds = apply_shift(labels, -3.0, 2.5)  # predictions displaced 3 m west, 2.5 m north
    dx, dy, before, after = estimate_scene_shift(preds, labels, [(0, 0, 100, 100)], resolution_m=0.25, max_shift_m=6)
    assert (dx, dy) == (3.0, -2.5) and after > 0.99 and before < after


def test_scene_split_keeps_scenes_whole():
    from mapgap.data_loader import make_scene_split
    tiles = pd.DataFrame(dict(tile_id=["a1", "a2", "b1", "c1"], scene_id=["A", "A", "B", "C"], region=["x"] * 4))
    split = make_scene_split(tiles, ["A", "C"], ["B"])
    assert split.groupby("scene_id")["split"].nunique().max() == 1
    assert split.set_index("tile_id")["split"].to_dict() == {"a1": "validation", "a2": "validation", "b1": "test", "c1": "validation"}


def test_scene_split_rejects_unassigned_or_double_scenes():
    from mapgap.data_loader import make_scene_split
    tiles = pd.DataFrame(dict(tile_id=["a1", "b1"], scene_id=["A", "B"], region=["x"] * 2))
    with pytest.raises(ValueError, match="not assigned"):
        make_scene_split(tiles, ["A"], [])
    with pytest.raises(ValueError, match="both"):
        make_scene_split(tiles, ["A", "B"], ["B"])


def test_cross_split_distance_detects_neighbours():
    from mapgap.data_loader import min_cross_split_distance
    tiles = pd.DataFrame(dict(tile_id=["v", "t"], crs=[CRS, CRS], minx=[0, 128], miny=[0, 0], maxx=[128, 256], maxy=[128, 128]))
    split = pd.DataFrame(dict(tile_id=["v", "t"], split=["validation", "test"]))
    assert min_cross_split_distance(tiles, split) == 0.0
    tiles.loc[1, ["minx", "maxx"]] = [1128, 1256]
    assert min_cross_split_distance(tiles, split) == 1000.0
