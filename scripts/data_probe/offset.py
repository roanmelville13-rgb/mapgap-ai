"""Check whether the GOB-vs-label offset is constant across scene a42435 (labels only, no imagery)."""
import json, numpy as np, pandas as pd, geopandas as gpd
from rasterio.features import rasterize
from rasterio.transform import from_origin
from shapely import wkt
from shapely.geometry import box, shape
from pathlib import Path
D = str(Path(__file__).resolve().parents[2] / "data" / "raw"); T = f"{D}/open_cities/acc_a42435"
crs = "EPSG:32630"
lab = gpd.read_file(f"{T}/a42435.geojson").to_crs(crs)
fp = gpd.GeoSeries([shape(json.load(open(f"{T}/a42435.json"))["geometry"])], crs=4326).to_crs(crs).iloc[0]
df = pd.read_csv(f"{D}/google_open_buildings/acc_a42435_bbox.csv")
gob = gpd.GeoDataFrame(df, geometry=df.geometry.map(wkt.loads), crs=4326).to_crs(crs)
def iou(a, b): u = (a | b).sum(); return (a & b).sum() / u if u else float("nan")
rng = np.random.default_rng(0); minx, miny, maxx, maxy = fp.bounds; done = 0
while done < 6:
    x, y = rng.uniform(minx, maxx - 256), rng.uniform(miny, maxy - 256); b = box(x, y, x + 256, y + 256)
    if not fp.buffer(-5).contains(b): continue
    tr = from_origin(x, y + 256, 0.25, 0.25)
    R = lambda g: rasterize(((q, 1) for q in g), out_shape=(1024, 1024), transform=tr, dtype="uint8").astype(bool)
    G, P = R(lab.clip(b).geometry), R(gob[gob.intersects(b)].geometry)
    if G.mean() < 0.05: continue
    best = max((iou(np.roll(np.roll(P, dy, 0), dx, 1), G), dy, dx) for dy in range(-24, 25, 2) for dx in range(-24, 25, 2))
    print(f"tile@({x:.0f},{y:.0f}) gt_cov={G.mean():.2f} IoU0={iou(P,G):.3f} best=({best[1]*.25:+.1f} m rows,{best[2]*.25:+.1f} m cols) IoU={best[0]:.3f}")
    done += 1
