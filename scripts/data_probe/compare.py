"""Feasibility probe: Google Open Buildings vs Open Cities labels on one tile. Not an experiment result."""
import json, numpy as np, pandas as pd, geopandas as gpd, rasterio
from rasterio.features import rasterize
from shapely import wkt
from shapely.geometry import box
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

from pathlib import Path
D = str(Path(__file__).resolve().parents[2] / "data" / "raw")  # repo-relative
T = f"{D}/open_cities/acc_a42435"
with rasterio.open(f"{T}/tile_acc_a42435_0.tif") as src:
    img = src.read([1, 2, 3]).transpose(1, 2, 0); tr, crs, shp = src.transform, src.crs, (src.height, src.width)
tile = box(*json.load(open(f"{T}/tile_acc_a42435_0_meta.json"))["bounds"])
gt = gpd.read_file(f"{T}/tile_acc_a42435_0_labels.geojson").to_crs(crs)
df = pd.read_csv(f"{D}/google_open_buildings/acc_a42435_bbox.csv")
gob = gpd.GeoDataFrame(df, geometry=df.geometry.map(wkt.loads), crs=4326).to_crs(crs)
gob = gob[gob.intersects(tile)]
print("GOB polygons touching tile:", len(gob), "| confidence min/median/max:",
      gob.confidence.min().round(3), gob.confidence.median().round(3), gob.confidence.max().round(3))
print("GT polygons in tile:", len(gt))
R = lambda g: rasterize(((x, 1) for x in g), out_shape=shp, transform=tr, dtype="uint8").astype(bool)
G = R(gt.geometry)
def iou(a, b): u = (a | b).sum(); return (a & b).sum() / u if u else float("nan")
for th in [0.0, 0.65, 0.70, 0.75]:
    P = R(gob[gob.confidence >= th].geometry)
    fn = (G & ~P).sum() / G.sum(); fp = (P & ~G).sum() / max(P.sum(), 1)
    print(f"conf>={th:.2f}: n={int((gob.confidence>=th).sum())} pred cov={P.mean():.3f} gt cov={G.mean():.3f} IoU={iou(P,G):.3f} FN-rate={fn:.3f} FP-share={fp:.3f}")
P = R(gob.geometry)
# alignment check: best integer shift within +-20 px (5 m)
best = max(((iou(np.roll(np.roll(P, dy, 0), dx, 1), G), dy, dx) for dy in range(-20, 21, 2) for dx in range(-20, 21, 2)))
print(f"alignment: IoU at zero shift={iou(P,G):.3f}; best shift dy={best[1]} dx={best[2]} px ({best[1]*0.25:.1f} m, {best[2]*0.25:.1f} m) -> IoU={best[0]:.3f}")
# overlay figure
fig, ax = plt.subplots(1, 3, figsize=(18, 6.4))
ax[0].imshow(img); ax[0].set_title("Open Cities drone image (2018-10-06), 0.25 m/px")
ax[1].imshow(img); gt.boundary.plot(ax=ax[1], color="cyan", lw=0.6, transform=None) if False else None
ov = np.zeros((*shp, 4)); ov[G & P] = [0, .8, 0, .5]; ov[P & ~G] = [1, .55, 0, .6]; ov[G & ~P] = [1, 0, 0, .6]
ax[1].imshow(img); ax[1].imshow(ov); ax[1].set_title("green = both, orange = GOB only (FP), red = labels only (FN)")
ax[2].imshow(G, cmap="gray"); ax[2].set_title("Open Cities label mask")
for a in ax: a.axis("off")
fig.suptitle("Feasibility probe, one tile, Accra scene a42435. Real data, not an experiment result.")
fig.tight_layout(); fig.savefig(f"{D}/../../results/probe/probe_acc_a42435_tile0.png", dpi=110)
