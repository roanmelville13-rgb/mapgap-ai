"""Build AI prediction masks for every prepared tile from Google Open Buildings v3.

No GPU or model inference is needed: Google's building polygons ARE the AI predictions
(DATA_DECISION.md, option b). They come with a per-building confidence score but NO per-pixel
probability map, so no probability maps are written.

Steps per scene:
1. Stream the Google S2 level-6 file(s) covering the scene and keep buildings inside the scene's
   bounding box (cached in data/raw/google_open_buildings/<scene>.csv).
2. Estimate ONE registration shift per scene on grid cells that are NOT evaluation tiles
   (so test tiles never influence the correction), and apply it to all predictions.
3. For each tile write:
   - data/predictions/masks/<tile_id>.png             shifted binary mask (primary)
   - data/predictions/masks_unshifted/<tile_id>.png   raw mask, for a sensitivity check
   - data/predictions/polygons/<tile_id>.geojson      shifted polygons with confidence
   and one table data/predictions/predictions.csv (no ground-truth columns).

Usage: python scripts/prepare_predictions.py   (run scripts/prepare_dataset.py first)
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import sys
import urllib.request
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import s2sphere
from affine import Affine
from PIL import Image
from shapely.geometry import box, shape

from mapgap.config import load_config
from mapgap.data_loader import (apply_shift, estimate_scene_shift, grid_cells_inside, load_google_open_buildings,
                                load_label_polygons, polygons_to_mask)

GOB_COLUMNS = ["latitude", "longitude", "area_in_meters", "confidence", "geometry", "full_plus_code"]


def s2_level6_tokens(lon_min: float, lat_min: float, lon_max: float, lat_max: float) -> list[str]:
    """S2 level-6 cell tokens covering a lon/lat box (Google ships one file per cell)."""
    region = s2sphere.LatLngRect(s2sphere.LatLng.from_degrees(lat_min, lon_min), s2sphere.LatLng.from_degrees(lat_max, lon_max))
    coverer = s2sphere.RegionCoverer(); coverer.min_level = coverer.max_level = 6
    return sorted(c.to_token() for c in coverer.get_covering(region))


def fetch_google_buildings(bbox: tuple[float, float, float, float], url_template: str, destination: Path) -> Path:
    """Stream Google Open Buildings files for ``bbox`` (lon/lat) and keep rows whose centre lies inside it.

    Files are several hundred MB, so they are streamed and filtered without being stored.
    """
    if destination.is_file():
        print(f"  using cached {destination.name}")
        return destination
    lon_min, lat_min, lon_max, lat_max = bbox
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(".part")
    kept = 0
    with open(tmp, "w", newline="") as fh:
        writer = csv.writer(fh); writer.writerow(GOB_COLUMNS)
        for token in s2_level6_tokens(*bbox):
            url = url_template.format(token=token)
            print(f"  streaming {url}")
            with urllib.request.urlopen(url, timeout=300) as response:
                for row in csv.reader(io.TextIOWrapper(gzip.GzipFile(fileobj=response), encoding="utf-8")):
                    lat, lon = float(row[0]), float(row[1])
                    if lat_min <= lat <= lat_max and lon_min <= lon <= lon_max:
                        writer.writerow(row); kept += 1
    tmp.rename(destination)
    print(f"  kept {kept} buildings")
    return destination


def main() -> int:
    cfg = load_config()
    pcfg = cfg.predictions
    tiles_csv = cfg.processed_dir / "tiles.csv"
    if not tiles_csv.is_file():
        print(f"{tiles_csv} not found. Run scripts/prepare_dataset.py first.", file=sys.stderr)
        return 1
    tiles = pd.read_csv(tiles_csv)
    out = cfg.data_dir / "predictions"
    for sub in ("masks", "masks_unshifted", "polygons"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.seed)

    rows, shifts = [], []
    for scene in cfg.scenes:
        sid = scene["scene_id"]
        scene_tiles = tiles[tiles.scene_id == sid]
        if scene_tiles.empty:
            continue
        crs = scene_tiles.crs.iloc[0]
        item = json.loads((cfg.data_dir / scene["stac_item"]).read_text())
        print(f"[{sid}] {len(scene_tiles)} tiles")
        gob_csv = fetch_google_buildings(tuple(item["bbox"]), pcfg["url_template"],
                                         cfg.data_dir / pcfg["raw_dir"] / f"{scene['region']}_{sid}.csv")
        preds = load_google_open_buildings(gob_csv, crs, min_confidence=float(pcfg["min_confidence"]))

        # Registration windows: grid cells of the SAME grid that are not evaluation tiles.
        footprint = gpd.GeoSeries([shape(item["geometry"])], crs="EPSG:4326").to_crs(crs).iloc[0]
        tile_bounds = {tuple(b) for b in scene_tiles[["minx", "miny", "maxx", "maxy"]].itertuples(index=False)}
        free = [b for _, _, b in grid_cells_inside(footprint, cfg.tile_size_m, cfg.edge_buffer_m) if b not in tile_bounds]
        n_reg = min(int(pcfg["shift_registration_cells"]), len(free))
        windows = [free[i] for i in rng.choice(len(free), size=n_reg, replace=False)]
        labels = load_label_polygons(cfg.data_dir / scene["labels"], crs)  # registration only, never a feature
        dx, dy, iou_before, iou_after = estimate_scene_shift(preds, labels, windows, cfg.resolution_m, float(pcfg["shift_max_m"]))
        print(f"  shift dx={dx:+.2f} m, dy={dy:+.2f} m on {n_reg} non-tile cells; pooled IoU {iou_before:.3f} -> {iou_after:.3f}")
        shifts.append(dict(scene_id=sid, region=scene["region"], dx_m=dx, dy_m=dy, n_registration_cells=n_reg,
                           registration_iou_before=round(iou_before, 4), registration_iou_after=round(iou_after, 4)))
        shifted = apply_shift(preds, dx, dy)

        for t in scene_tiles.itertuples(index=False):
            bounds = (t.minx, t.miny, t.maxx, t.maxy)
            transform = Affine(t.resolution_m, 0, t.minx, 0, -t.resolution_m, t.maxy)
            shape_px = (t.height_px, t.width_px)
            in_tile = shifted[shifted.intersects(box(*bounds))]
            mask = polygons_to_mask(in_tile.geometry, transform, shape_px)
            raw = polygons_to_mask(preds[preds.intersects(box(*bounds))].geometry, transform, shape_px)
            Image.fromarray((mask * 255).astype(np.uint8)).save(out / "masks" / f"{t.tile_id}.png")
            Image.fromarray((raw * 255).astype(np.uint8)).save(out / "masks_unshifted" / f"{t.tile_id}.png")
            in_tile[["confidence", "area_in_meters", "geometry"]].to_file(out / "polygons" / f"{t.tile_id}.geojson", driver="GeoJSON")
            rows.append(dict(tile_id=t.tile_id, scene_id=sid, source=pcfg["source"], shift_dx_m=dx, shift_dy_m=dy,
                             n_pred_polygons=len(in_tile), pred_coverage=round(float(mask.mean()), 4),
                             mean_confidence=round(float(in_tile.confidence.mean()), 4) if len(in_tile) else np.nan,
                             mask_path=f"masks/{t.tile_id}.png", polygons_path=f"polygons/{t.tile_id}.geojson",
                             has_probability_map=False))

    pd.DataFrame(rows).to_csv(out / "predictions.csv", index=False)
    pd.DataFrame(shifts).to_csv(out / "scene_shifts.csv", index=False)
    print(f"Wrote {len(rows)} prediction masks to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
