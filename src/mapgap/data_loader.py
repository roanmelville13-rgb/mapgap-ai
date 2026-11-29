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
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.windows import from_bounds
from shapely import wkt
from shapely.affinity import translate
from shapely.geometry import box

# Settings so GDAL reads remote Cloud-Optimised GeoTIFFs with a few small HTTP range requests.
REMOTE_GDAL_OPTIONS = {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR", "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif"}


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


def as_rasterio_path(path_or_url: Path | str) -> str:
    """Turn an http(s) URL into GDAL's ``/vsicurl/`` path; leave local paths unchanged."""
    text = str(path_or_url)
    return f"/vsicurl/{text}" if text.startswith(("http://", "https://")) else text


def read_scene_info(path_or_url: Path | str) -> dict:
    """Read a scene's CRS, resolution, size and bounds without loading any pixels."""
    with rasterio.Env(**REMOTE_GDAL_OPTIONS), rasterio.open(as_rasterio_path(path_or_url)) as src:
        if src.crs is None:
            raise ValueError(f"{path_or_url} has no CRS; cannot align labels to it")
        if not src.crs.is_projected:
            raise ValueError(f"{path_or_url} uses a geographic CRS ({src.crs}); tiles need a projected CRS in metres")
        return dict(crs=src.crs.to_string(), resolution=src.res, width=src.width, height=src.height,
                    bounds=tuple(src.bounds), count=src.count)


def read_image_window(path_or_url: Path | str, bounds: tuple[float, float, float, float],
                      out_px: int) -> tuple[np.ndarray, np.ndarray, Affine, str]:
    """Read one square window of a (possibly remote) GeoTIFF, resampled to ``out_px`` x ``out_px``.

    Args:
        bounds: ``(minx, miny, maxx, maxy)`` in the scene's own CRS (metres).
        out_px: output edge length in pixels. GDAL uses the file's overviews when downsampling.

    Returns:
        ``(rgb HxWx3 uint8, valid HxW bool, transform of the output grid, crs string)``.
        ``valid`` is False where the alpha band is 0 (no imagery); all True if there is no alpha band.
    """
    minx, miny, maxx, maxy = bounds
    if maxx <= minx or maxy <= miny:
        raise ValueError(f"Invalid bounds {bounds}: max must be greater than min")
    with rasterio.Env(**REMOTE_GDAL_OPTIONS), rasterio.open(as_rasterio_path(path_or_url)) as src:
        if src.count < 3:
            raise ValueError(f"{path_or_url} has {src.count} band(s); expected at least 3 (RGB)")
        if not box(*src.bounds).contains(box(*bounds)):
            raise ValueError(f"Requested window {bounds} is not fully inside the image bounds {tuple(src.bounds)}")
        window = from_bounds(*bounds, transform=src.transform)
        bands = [1, 2, 3, 4] if src.count >= 4 else [1, 2, 3]
        data = src.read(bands, window=window, out_shape=(len(bands), out_px, out_px), resampling=Resampling.average)
        transform = Affine((maxx - minx) / out_px, 0, minx, 0, -(maxy - miny) / out_px, maxy)
        rgb = data[:3].transpose(1, 2, 0).astype(np.uint8)
        valid = data[3] > 0 if len(bands) == 4 else np.ones((out_px, out_px), dtype=bool)
        return rgb, valid, transform, src.crs.to_string()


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


def check_alignment(polygons: gpd.GeoDataFrame, crs: str, bounds: tuple[float, float, float, float],
                    min_overlap_fraction: float = 0.0) -> float:
    """Sanity-check that polygons and a tile share a CRS and actually overlap.

    Returns the fraction of the polygons' total area that lies inside ``bounds``. Raises
    ``ValueError`` on a CRS mismatch or when that fraction is below ``min_overlap_fraction``
    (a typical sign of swapped x/y, wrong CRS or the wrong scene). A clean result does NOT prove
    pixel-perfect registration: always check an overlay figure by eye too.
    """
    if polygons.crs is None:
        raise ValueError("Polygons have no CRS; cannot check alignment")
    if polygons.crs != gpd.GeoSeries([], crs=crs).crs:
        raise ValueError(f"CRS mismatch: polygons are in {polygons.crs}, tile is in {crs}. Reproject first.")
    total = float(polygons.area.sum())
    if total == 0:
        return 0.0
    inside = float(polygons.clip(box(*bounds)).area.sum()) / total
    if inside < min_overlap_fraction:
        raise ValueError(f"Only {inside:.1%} of polygon area falls inside the tile {bounds}; "
                         f"expected at least {min_overlap_fraction:.1%}. Check CRS and coordinates.")
    return inside


def labels_to_tile_mask(labels: gpd.GeoDataFrame, crs: str, transform: Affine, out_shape: tuple[int, int]) -> np.ndarray:
    """Rasterise ground-truth polygons onto a tile grid after checking CRS (evaluation only)."""
    height, width = out_shape
    bounds = (transform.c, transform.f + transform.e * height, transform.c + transform.a * width, transform.f)
    check_alignment(labels, crs, bounds)
    subset = labels[labels.intersects(box(*bounds))]
    return polygons_to_mask(subset.geometry, transform, out_shape)


def load_label_polygons(path: Path | str, crs: str) -> gpd.GeoDataFrame:
    """Load ground-truth building polygons (GeoJSON) and reproject them to ``crs``.

    Invalid geometries are repaired with ``make_valid`` and non-polygon pieces dropped.
    Ground truth is for evaluation only: never pass these into feature extraction or scoring.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Label file not found: {path}")
    labels = gpd.read_file(path)
    if labels.empty:
        raise ValueError(f"{path.name} contains no label polygons")
    if labels.crs is None:
        raise ValueError(f"{path.name} has no CRS; cannot place labels on the map")
    labels["geometry"] = labels.geometry.make_valid()
    labels = labels[labels.geometry.geom_type.isin(["Polygon", "MultiPolygon"])]
    return labels.to_crs(crs)


def load_processed_tile(tile_id: str, processed_dir: Path | str) -> tuple[np.ndarray, np.ndarray, pd.Series]:
    """Load a tile written by ``scripts/prepare_dataset.py``.

    Returns ``(rgb HxWx3 uint8, ground-truth mask HxW bool, metadata row)``.
    """
    from PIL import Image  # Pillow ships with matplotlib/streamlit

    processed_dir = Path(processed_dir)
    meta_path = processed_dir / "tiles.csv"
    if not meta_path.is_file():
        raise FileNotFoundError(f"{meta_path} not found. Run scripts/prepare_dataset.py first.")
    meta = pd.read_csv(meta_path).set_index("tile_id")
    if tile_id not in meta.index:
        raise KeyError(f"Unknown tile_id {tile_id!r}; available: {list(meta.index)[:5]}...")
    row = meta.loc[tile_id]
    image = np.asarray(Image.open(processed_dir / row["image_path"]).convert("RGB"))
    gt = validate_mask(np.asarray(Image.open(processed_dir / row["gt_mask_path"])) > 0, "ground truth")
    check_same_shape(image, gt, ("image", "ground truth"))
    return image, gt, row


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
