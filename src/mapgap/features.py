"""Per-tile features computed from PREDICTIONS ONLY (never ground truth).

Core features (SPEC.md section 6):
1. Building coverage: predicted building pixels / valid pixels. This is *coverage*, not density.
2. Connected-region features: sizes of connected blobs of predicted building pixels. Touching
   predicted footprints merge into one blob, so a blob is a "predicted region", never a confirmed
   building (CLAUDE.md rule 5). Unusually large blobs may be several merged buildings.
3. Shape irregularity: compactness (4*pi*A/P**2) and solidity (area / convex-hull area).
4. Polygon-level features: the same ideas measured on the model's OWN building outlines
   (Google Open Buildings polygons), so a big outline means the model itself drew one large
   footprint, rather than separate footprints that merely touch in the raster mask.

Uncertainty features are only computed from real per-pixel probability maps. Google Open
Buildings has none, so for this dataset they are skipped (never derived from binary masks).
Per-building confidence scores are a different thing: they can be added as optional
``confidence_*`` columns, and are kept out of the v1 risk score.

How to test: ``pytest tests/test_features.py``
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import ndimage
from skimage.measure import perimeter, regionprops

from mapgap.data_loader import validate_mask

# Columns that hold ground truth or evaluation results. Feature code must never see them.
GROUND_TRUTH_MARKERS = ("gt_", "iou", "error", "fn_", "fp_", "tp", "label")


def drop_ground_truth_columns(table: pd.DataFrame, keep: Iterable[str] = ()) -> pd.DataFrame:
    """Remove any column that could carry ground-truth information.

    A safety net for scripts that read shared metadata tables (e.g. ``tiles.csv`` has a
    ``gt_coverage`` column). Columns listed in ``keep`` are never dropped.
    """
    keep = set(keep)
    leaking = [c for c in table.columns if c not in keep and any(c.lower().startswith(m) for m in GROUND_TRUTH_MARKERS)]
    return table.drop(columns=leaking)


def building_coverage(mask: np.ndarray, valid: np.ndarray | None = None) -> float:
    """Fraction of valid pixels predicted as building, in [0, 1].

    ``valid`` marks pixels with real image data (e.g. alpha > 0). Returns 0.0 if no pixel is valid.
    """
    mask = validate_mask(mask)
    valid = np.ones_like(mask) if valid is None else validate_mask(valid, "valid")
    if valid.shape != mask.shape:
        raise ValueError(f"valid mask shape {valid.shape} does not match prediction shape {mask.shape}")
    n_valid = int(valid.sum())
    if n_valid == 0:
        return 0.0
    return float((mask & valid).sum() / n_valid)


def label_regions(mask: np.ndarray, connectivity: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Label connected predicted regions.

    Args:
        connectivity: 1 for 4-connected (edges only), 2 for 8-connected (edges + corners).

    Returns:
        ``(labels, areas)``: an int label image (0 = background) and the pixel area of each region.
    """
    mask = validate_mask(mask)
    if connectivity not in (1, 2):
        raise ValueError(f"connectivity must be 1 or 2, got {connectivity}")
    structure = ndimage.generate_binary_structure(2, connectivity)
    labels, n = ndimage.label(mask, structure=structure)
    areas = np.bincount(labels.ravel())[1:] if n else np.array([], dtype=int)
    return labels, areas


def connected_region_features(mask: np.ndarray, connectivity: int = 1, large_region_factor: float = 5.0,
                              pixel_area_m2: float = 1.0) -> dict[str, float]:
    """Connected-region features for one tile.

    Returns:
        ``n_regions``; ``largest_region_m2`` and ``median_region_m2`` (pixel counts x ``pixel_area_m2``);
        ``largest_to_median`` (largest / median area); ``large_region_share``: share of predicted pixels
        in regions bigger than ``large_region_factor`` x the tile's median region area; and
        ``regions_per_ha``, a region count per hectare (a PROXY, not a building count).
        An empty mask returns zeros. Regions cut by the tile edge are counted as they appear.
    """
    mask = validate_mask(mask)
    _, areas = label_regions(mask, connectivity)
    tile_ha = mask.size * pixel_area_m2 / 10_000
    if areas.size == 0:
        return dict(n_regions=0, regions_per_ha=0.0, largest_region_m2=0.0, median_region_m2=0.0,
                    largest_to_median=0.0, large_region_share=0.0)
    median = float(np.median(areas))
    largest = float(areas.max())
    large = areas[areas > large_region_factor * median]
    return dict(
        n_regions=int(areas.size),
        regions_per_ha=float(areas.size / tile_ha) if tile_ha > 0 else 0.0,
        largest_region_m2=largest * pixel_area_m2,
        median_region_m2=median * pixel_area_m2,
        largest_to_median=largest / median,  # median >= 1 px, so never divides by zero
        large_region_share=float(large.sum() / areas.sum()),
    )


def shape_features(mask: np.ndarray, connectivity: int = 1, min_region_px: int = 16) -> dict[str, float]:
    """Shape features for one tile, area-weighted so big regions count more than specks.

    Compactness = 4*pi*area / perimeter**2 (1 for a circle, about 0.785 for a square, lower for
    irregular shapes). Solidity = area / convex-hull area (1 for convex shapes). Pixel staircase
    edges make tiny regions look irregular, so regions under ``min_region_px`` are ignored.

    Returns NaN for every value when no region is big enough (e.g. an empty tile); the caller
    decides how to handle that, nothing is guessed here.
    """
    labels, _ = label_regions(mask, connectivity)
    props = [p for p in regionprops(labels) if p.area >= min_region_px]
    if not props:
        return dict(mean_compactness=math.nan, mean_solidity=math.nan, shape_irregularity=math.nan)
    areas = np.array([p.area for p in props], dtype=float)
    compactness = []
    for p in props:
        per = perimeter(np.pad(p.image, 1))  # pad so regions touching the bbox edge get a closed outline
        compactness.append(min(1.0, 4 * math.pi * p.area / per**2) if per > 0 else 1.0)
    compactness = np.array(compactness)
    solidity = np.array([p.solidity for p in props])
    weights = areas / areas.sum()
    weighted_compactness = float((compactness * weights).sum())
    return dict(
        mean_compactness=weighted_compactness,
        mean_solidity=float((solidity * weights).sum()),
        shape_irregularity=1.0 - weighted_compactness,
    )


def polygon_features(polygons: Sequence, tile_area_m2: float, large_factor: float = 5.0,
                     touch_tolerance_m: float = 0.5) -> dict[str, float]:
    """Features from the model's individual predicted building polygons (projected CRS, metres).

    Pass the polygons that belong to the tile (e.g. centroid inside the tile). Each polygon is
    one footprint as drawn by the model, so these are instance outputs, not merged pixel blobs.

    Returns ``poly_count_per_ha``; ``poly_largest_m2``, ``poly_median_m2`` and
    ``poly_largest_to_median``; ``poly_large_share`` (share of polygon area in polygons larger
    than ``large_factor`` x the tile's median polygon); area-weighted ``poly_compactness``
    (Polsby-Popper 4*pi*A/P**2 on the vector outline, no pixel staircase) and ``poly_solidity``;
    and ``poly_touching_share`` (share of polygons within ``touch_tolerance_m`` of another one).
    An empty tile gives zeros for counts/areas and NaN for shape values.
    """
    geoms = [g for g in polygons if g is not None and not g.is_empty and g.area > 0]
    per_ha = len(geoms) / (tile_area_m2 / 10_000) if tile_area_m2 > 0 else 0.0
    if not geoms:
        return dict(poly_count_per_ha=0.0, poly_largest_m2=0.0, poly_median_m2=0.0, poly_largest_to_median=0.0,
                    poly_large_share=0.0, poly_compactness=math.nan, poly_solidity=math.nan, poly_touching_share=0.0)
    areas = np.array([g.area for g in geoms])
    median, largest = float(np.median(areas)), float(areas.max())
    compactness = np.array([4 * math.pi * g.area / g.length**2 for g in geoms])
    solidity = np.array([g.area / g.convex_hull.area for g in geoms])
    weights = areas / areas.sum()
    if len(geoms) > 1:
        from shapely import STRtree
        tree = STRtree(geoms)
        touching = sum(1 for i, g in enumerate(geoms)
                       if any(j != i for j in tree.query(g, predicate="dwithin", distance=touch_tolerance_m)))
        touching_share = touching / len(geoms)
    else:
        touching_share = 0.0
    return dict(
        poly_count_per_ha=per_ha,
        poly_largest_m2=largest,
        poly_median_m2=median,
        poly_largest_to_median=largest / median,
        poly_large_share=float(areas[areas > large_factor * median].sum() / areas.sum()),
        poly_compactness=float((compactness * weights).sum()),
        poly_solidity=float((solidity * weights).sum()),
        poly_touching_share=float(touching_share),
    )


def uncertainty_features(probability_map: np.ndarray | None, threshold_band: float = 0.2) -> dict[str, float]:
    """Pixel uncertainty from a REAL probability map: u = 1 - 2|p - 0.5|.

    Returns an empty dict when no probability map exists: never fabricated from binary masks
    (CLAUDE.md rule 7). This is a simple proxy, not calibrated model confidence.
    """
    if probability_map is None:
        return {}
    p = np.asarray(probability_map, dtype=float)
    if p.ndim != 2:
        raise ValueError(f"probability map must be 2-D, got shape {p.shape}")
    if np.any((p < 0) | (p > 1)):
        raise ValueError("probability map values must be in [0, 1]")
    u = 1.0 - 2.0 * np.abs(p - 0.5)
    return dict(mean_uncertainty=float(u.mean()), near_threshold_share=float((np.abs(p - 0.5) < threshold_band).mean()))


def confidence_features(confidences: Sequence[float] | None, low_threshold: float = 0.7) -> dict[str, float]:
    """Per-building confidence features (e.g. Google Open Buildings scores). Optional, not in v1 score.

    Returns an EMPTY dict when no confidences are available. These are per-building scores,
    not per-pixel probabilities.
    """
    if confidences is None or len(confidences) == 0:
        return {}
    c = np.asarray(confidences, dtype=float)
    if np.any((c < 0) | (c > 1)):
        raise ValueError("confidence values must be in [0, 1]")
    return dict(confidence_mean=float(c.mean()), confidence_low_share=float((c < low_threshold).mean()))


def extract_tile_features(prediction_mask: np.ndarray, valid: np.ndarray | None = None,
                          probability_map: np.ndarray | None = None, confidences: Sequence[float] | None = None,
                          connectivity: int = 1, large_region_factor: float = 5.0, min_region_px: int = 16,
                          pixel_area_m2: float = 1.0, polygons: Sequence | None = None) -> dict[str, float]:
    """All features for one tile, as a flat dict (one row of the feature table).

    Takes only prediction-side inputs; there is deliberately no ground-truth argument.
    ``polygons`` are the model's own footprints for this tile (optional).
    """
    features: dict[str, float] = {"coverage": building_coverage(prediction_mask, valid)}
    features.update(connected_region_features(prediction_mask, connectivity, large_region_factor, pixel_area_m2))
    features.update(shape_features(prediction_mask, connectivity, min_region_px))
    if polygons is not None:
        features.update(polygon_features(polygons, prediction_mask.size * pixel_area_m2, large_region_factor))
    features.update(uncertainty_features(probability_map))
    features.update(confidence_features(confidences))
    return features
