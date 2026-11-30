"""Fetch one Open Cities tile (window of a remote COG) + clip its labels. Prints what it did."""
import json, sys
import numpy as np, geopandas as gpd, rasterio
from rasterio.windows import from_bounds
from rasterio.enums import Resampling
from shapely.geometry import box, shape

SCENE_URL = "/vsicurl/https://radiant-mlhub.s3.us-west-2.amazonaws.com/open-cities-ai-challenge/train_tier_1/acc/a42435/a42435.tif"
from pathlib import Path
OUT = str(Path(__file__).resolve().parents[2] / "data" / "raw" / "open_cities" / "acc_a42435")  # repo-relative
TILE_M, OUT_PX = 256.0, 1024          # 256 m square, saved at 0.25 m/px

labels = gpd.read_file(f"{OUT}/a42435.geojson")
footprint = shape(json.load(open(f"{OUT}/a42435.json"))["geometry"])
with rasterio.open(SCENE_URL) as src:
    crs = src.crs
    lab = labels.to_crs(crs)
    fp = gpd.GeoSeries([footprint], crs="EPSG:4326").to_crs(crs).iloc[0]
    minx, miny, maxx, maxy = fp.bounds
    best = None
    for x in np.arange(minx, maxx - TILE_M, TILE_M / 2):
        for y in np.arange(miny, maxy - TILE_M, TILE_M / 2):
            b = box(x, y, x + TILE_M, y + TILE_M)
            if not fp.buffer(-5).contains(b):
                continue
            cov = lab.clip(b).area.sum() / b.area
            if best is None or cov > best[0]:
                best = (cov, b)
    cov, tile = best
    print(f"chosen tile bounds (EPSG:{crs.to_epsg()}): {tuple(round(v,1) for v in tile.bounds)}, label coverage {cov:.3f}")
    win = from_bounds(*tile.bounds, transform=src.transform)
    data = src.read(window=win, out_shape=(src.count, OUT_PX, OUT_PX), resampling=Resampling.average)
    transform = rasterio.windows.transform(win, src.transform) * rasterio.Affine.scale(win.width / OUT_PX, win.height / OUT_PX)
    profile = dict(driver="GTiff", width=OUT_PX, height=OUT_PX, count=src.count, dtype="uint8", crs=crs,
                   transform=transform, compress="deflate", photometric="RGB" if src.count == 3 else None)
    profile = {k: v for k, v in profile.items() if v is not None}
    with rasterio.open(f"{OUT}/tile_acc_a42435_0.tif", "w", **profile) as dst:
        dst.write(data)
    print("image shape", data.shape, "res m/px", round(transform.a, 4), "alpha min/max", data[-1].min(), data[-1].max())
    clipped = lab.clip(tile)
    clipped.to_file(f"{OUT}/tile_acc_a42435_0_labels.geojson", driver="GeoJSON")
    print("labels in tile:", len(clipped))
    json.dump({"crs": crs.to_string(), "bounds": tile.bounds,
               "bounds_wgs84": gpd.GeoSeries([tile], crs=crs).to_crs(4326).total_bounds.tolist()},
              open(f"{OUT}/tile_acc_a42435_0_meta.json", "w"), indent=1)
