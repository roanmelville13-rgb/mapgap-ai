"""Per-tile features computed from PREDICTIONS ONLY (never ground truth).

Three core features (SPEC.md section 6):
1. Building coverage: predicted building pixels / valid pixels. This is *coverage*, not density.
2. Connected-region anomaly: how much of the predicted area sits in unusually large blobs.
   A blob is a "predicted region", never a confirmed building (CLAUDE.md rule 5).
3. Shape irregularity: 1 minus the area-weighted compactness of predicted regions.

Optional: confidence features from per-building scores (Google Open Buildings). If none are
given, they are left out, never invented.

How to test: ``pytest tests/test_features.py``
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy import ndimage
from skimage.measure import perimeter, regionprops

from mapgap.data_loader import validate_mask


def building_coverage(mask: np.ndarray, valid: np.ndarray | None = None) -> float:
    """Fraction of valid pixels predicted as building, in [0, 1].

    ``valid`` marks pixels with real image data (e.g. alpha > 0). Returns 0.0 if no pixel is valid.
    """
    mask = validate_mask(mask)
    valid = np.ones_like(mask) if valid is None else validate_mask(valid, "valid")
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


def connected_region_features(mask: np.ndarray, connectivity: int = 1, large_region_factor: float = 5.0) -> dict[str, float]:
    """Connected-region anomaly features for one tile.

    Returns ``n_regions``, ``largest_region_px``, ``median_region_px``, ``largest_to_median``
    and ``large_region_share`` (share of predicted pixels in regions bigger than
    ``large_region_factor`` x the median area). An empty mask returns zeros.
    """
    _, areas = label_regions(mask, connectivity)
    if areas.size == 0:
        return dict(n_regions=0, largest_region_px=0.0, median_region_px=0.0, largest_to_median=0.0, large_region_share=0.0)
    median = float(np.median(areas))
    largest = float(areas.max())
    large = areas[areas > large_region_factor * median]
    return dict(
        n_regions=int(areas.size),
        largest_region_px=largest,
        median_region_px=median,
        largest_to_median=largest / median,  # median >= 1 px, so never divides by zero
        large_region_share=float(large.sum() / areas.sum()),
    )


def shape_features(mask: np.ndarray, connectivity: int = 1, min_region_px: int = 16) -> dict[str, float]:
    """Shape irregularity features for one tile.

    Compactness = 4*pi*area / perimeter**2 (1 for a circle, lower for irregular shapes). Pixel
    edges make small regions look irregular, so regions under ``min_region_px`` are ignored.
    Returns NaN values when no region is big enough, so the caller must decide how to treat them.
    """
    labels, _ = label_regions(mask, connectivity)
    props = [p for p in regionprops(labels) if p.area >= min_region_px]
    if not props:
        return dict(mean_compactness=math.nan, mean_solidity=math.nan, shape_irregularity=math.nan)
    areas = np.array([p.area for p in props], dtype=float)
    compactness = []
    for p in props:
        per = perimeter(p.image)
        compactness.append(min(1.0, 4 * math.pi * p.area / per**2) if per > 0 else 1.0)
    compactness = np.array(compactness)
    solidity = np.array([p.solidity for p in props])
    weighted_compactness = float((compactness * areas).sum() / areas.sum())
    return dict(
        mean_compactness=float(compactness.mean()),
        mean_solidity=float(solidity.mean()),
        shape_irregularity=1.0 - weighted_compactness,
    )


def confidence_features(confidences: Sequence[float] | None, low_threshold: float = 0.7) -> dict[str, float]:
    """Per-building confidence features (e.g. Google Open Buildings scores).

    Returns an EMPTY dict when no confidences are available: missing probabilities are omitted,
    never fabricated (CLAUDE.md rule 7). These are per-building scores, not per-pixel probabilities.
    """
    if confidences is None or len(confidences) == 0:
        return {}
    c = np.asarray(confidences, dtype=float)
    if np.any((c < 0) | (c > 1)):
        raise ValueError("confidence values must be in [0, 1]")
    return dict(mean_confidence=float(c.mean()), low_confidence_share=float((c < low_threshold).mean()))


def extract_tile_features(prediction_mask: np.ndarray, valid: np.ndarray | None = None,
                          confidences: Sequence[float] | None = None, connectivity: int = 1,
                          large_region_factor: float = 5.0, min_region_px: int = 16) -> dict[str, float]:
    """All features for one tile, as a flat dict (one row of the feature table)."""
    features: dict[str, float] = {"coverage": building_coverage(prediction_mask, valid)}
    features.update(connected_region_features(prediction_mask, connectivity, large_region_factor))
    features.update(shape_features(prediction_mask, connectivity, min_region_px))
    features.update(confidence_features(confidences))
    return features
