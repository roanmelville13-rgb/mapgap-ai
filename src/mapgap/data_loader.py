"""Data ingestion: read tiles and polygons, turn polygons into masks, check alignment.

Inputs are GeoTIFF image tiles and vector footprints (GeoJSON or Google Open Buildings CSV).
Outputs are NumPy arrays: an RGB image ``(H, W, 3)`` and boolean masks ``(H, W)`` on the same grid.

How to test: ``pytest tests/test_data_loader.py``
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from affine import Affine
from rasterio.features import rasterize
from shapely import wkt
from shapely.affinity import translate


def validate_mask(mask: np.ndarray, name: str = "mask") -> np.ndarray:
    """Return ``mask`` as a 2-D boolean array, or raise a clear error.

    Accepts bool arrays or 0/1 numeric arrays. Anything else (3-D arrays, values like 255
    or probabilities) is rejected, so binary masks and probability maps never get mixed up.
    """
    arr = np.asarray(mask)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2-D (H, W), got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} is empty (shape {arr.shape})")
    if arr.dtype != bool:
        unique = np.unique(arr)
        if not np.isin(unique, [0, 1]).all():
            raise ValueError(f"{name} must contain only 0/1 or True/False, found values {unique[:5]}")
        arr = arr.astype(bool)
    return arr


def check_same_shape(a: np.ndarray, b: np.ndarray, names: tuple[str, str] = ("prediction", "ground truth")) -> None:
    """Raise ``ValueError`` if two arrays do not share the same (H, W) shape."""
    if a.shape[:2] != b.shape[:2]:
        raise ValueError(f"Shape mismatch: {names[0]} {a.shape[:2]} vs {names[1]} {b.shape[:2]}. "
                         "Masks must be rasterised onto the same tile grid.")


def polygons_to_mask(geometries, transform: Affine, out_shape: tuple[int, int]) -> np.ndarray:
    """Burn polygons into a boolean mask on the grid defined by ``transform`` and ``out_shape``.

    Geometries must already be in the tile's CRS. Note: touching polygons become one connected
    blob in the mask, so instance information is lost here (see CLAUDE.md rule 5).
    """
    shapes = [(geom, 1) for geom in geometries if geom is not None and not geom.is_empty]
    if not shapes:
        return np.zeros(out_shape, dtype=bool)
    return rasterize(shapes, out_shape=out_shape, transform=transform, dtype="uint8").astype(bool)


def load_tile_image(path: Path | str) -> tuple[np.ndarray, Affine, str]:
    """Read an RGB(A) GeoTIFF tile. Returns ``(image HxWx3 uint8, transform, crs string)``."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Tile image not found: {path}")
    with rasterio.open(path) as src:
        if src.count < 3:
            raise ValueError(f"{path.name} has {src.count} band(s); expected at least 3 (RGB)")
        image = src.read([1, 2, 3]).transpose(1, 2, 0)
        return image, src.transform, src.crs.to_string()


def load_label_polygons(path: Path | str, crs: str) -> gpd.GeoDataFrame:
    """Load ground-truth building polygons (GeoJSON) and reproject them to ``crs``.

    Ground truth is for evaluation only: never pass these into feature extraction or scoring.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Label file not found: {path}")
    return gpd.read_file(path).to_crs(crs)


def load_google_open_buildings(path: Path | str, crs: str, min_confidence: float = 0.0) -> gpd.GeoDataFrame:
    """Load a Google Open Buildings v3 CSV (WKT ``geometry`` + ``confidence``) as predictions in ``crs``."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Google Open Buildings file not found: {path}")
    df = pd.read_csv(path)
    missing = {"geometry", "confidence"} - set(df.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
    df = df[df["confidence"] >= min_confidence]
    return gpd.GeoDataFrame(df, geometry=df["geometry"].map(wkt.loads), crs="EPSG:4326").to_crs(crs)


def apply_shift(polygons: gpd.GeoDataFrame, dx_m: float, dy_m: float) -> gpd.GeoDataFrame:
    """Translate all polygons by a constant offset in metres (CRS must be projected, e.g. UTM).

    Used to correct the per-scene registration offset between predictions and labels
    (see DATA_DECISION.md). The offset is recorded in the results, never used as a feature.
    """
    shifted = polygons.copy()
    shifted["geometry"] = shifted.geometry.map(lambda g: translate(g, xoff=dx_m, yoff=dy_m))
    return shifted


def estimate_scene_shift(prediction_polygons: gpd.GeoDataFrame, label_polygons: gpd.GeoDataFrame,
                         max_shift_m: float = 6.0, step_m: float = 0.5) -> tuple[float, float]:
    """Estimate one constant (dx, dy) shift per scene that best aligns predictions to labels.

    STUB: prototype logic exists in ``scripts/data_probe/offset.py``; port it here in Week 1.
    """
    raise NotImplementedError("estimate_scene_shift is not implemented yet (see scripts/data_probe/offset.py)")
