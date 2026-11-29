"""Cut Open Cities scenes into fixed-size tiles with ground-truth masks.

For each scene in config.yaml this script:
1. reads the scene's CRS and footprint (no pixels downloaded),
2. lays a non-overlapping grid of ``tiles.size_m`` squares inside the footprint,
3. randomly samples ``tiles.n_tiles_per_scene`` cells (fixed seed; chosen WITHOUT looking at labels),
4. reads only those windows of the remote image, resampled to ``tiles.resolution_m``,
5. rasterises the ground-truth polygons onto each tile grid,
6. writes ``data/processed/images/<tile_id>.png``, ``data/processed/gt_masks/<tile_id>.png``
   and one metadata table ``data/processed/tiles.csv``.

Usage:
    python scripts/prepare_dataset.py            # all scenes in config.yaml
    python scripts/prepare_dataset.py --figures  # also write results/examples/*.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from PIL import Image
from shapely.geometry import box, shape

from mapgap.config import load_config
from mapgap.data_loader import labels_to_tile_mask, load_label_polygons, read_image_window, read_scene_info


def candidate_cells(footprint, size_m: float, buffer_m: float) -> list[tuple[int, int, tuple[float, float, float, float]]]:
    """Grid cells (row, col, bounds) that lie fully inside the footprint shrunk by ``buffer_m``.

    The grid is anchored at multiples of ``size_m`` so the same cell always gets the same ID.
    """
    inner = footprint.buffer(-buffer_m)
    minx, miny, maxx, maxy = inner.bounds
    x0, y0 = np.floor(minx / size_m) * size_m, np.floor(miny / size_m) * size_m
    cells = []
    for col, x in enumerate(np.arange(x0, maxx, size_m)):
        for row, y in enumerate(np.arange(y0, maxy, size_m)):
            bounds = (float(x), float(y), float(x + size_m), float(y + size_m))
            if inner.contains(box(*bounds)):
                cells.append((row, col, bounds))
    return cells


def prepare_scene(scene: dict, cfg, out_dir: Path, rng: np.random.Generator) -> list[dict]:
    """Cut tiles for one scene and return their metadata rows."""
    info = read_scene_info(scene["image_url"])
    crs = info["crs"]
    footprint = gpd.GeoSeries([shape(json.loads((cfg.data_dir / scene["stac_item"]).read_text())["geometry"])],
                              crs="EPSG:4326").to_crs(crs).iloc[0]
    labels = load_label_polygons(cfg.data_dir / scene["labels"], crs)
    cells = candidate_cells(footprint, cfg.tile_size_m, cfg.edge_buffer_m)
    print(f"[{scene['scene_id']}] CRS {crs}, native res {info['resolution'][0]:.4f} m, "
          f"{len(labels)} label polygons, {len(cells)} candidate {cfg.tile_size_m:.0f} m cells")
    if not cells:
        raise RuntimeError(f"No full tiles fit inside scene {scene['scene_id']}")

    rows: list[dict] = []
    for idx in rng.permutation(len(cells)):
        if len(rows) == cfg.n_tiles_per_scene:
            break
        r, c, bounds = cells[idx]
        tile_id = f"{scene['region']}_{scene['scene_id']}_r{r:03d}_c{c:03d}"
        rgb, valid, transform, tile_crs = read_image_window(scene["image_url"], bounds, cfg.tile_px)
        valid_fraction = float(valid.mean())
        if valid_fraction < cfg.min_valid_fraction:
            print(f"  skip {tile_id}: only {valid_fraction:.1%} of pixels have imagery")
            continue
        gt = labels_to_tile_mask(labels, tile_crs, transform, rgb.shape[:2])
        Image.fromarray(rgb).save(out_dir / "images" / f"{tile_id}.png")
        Image.fromarray((gt * 255).astype(np.uint8)).save(out_dir / "gt_masks" / f"{tile_id}.png")
        centre = gpd.GeoSeries([box(*bounds).centroid], crs=tile_crs).to_crs(4326).iloc[0]
        n_polys = int(labels.intersects(box(*bounds)).sum())
        rows.append(dict(
            tile_id=tile_id, region=scene["region"], scene_id=scene["scene_id"], crs=tile_crs,
            minx=bounds[0], miny=bounds[1], maxx=bounds[2], maxy=bounds[3],
            centre_lon=round(centre.x, 7), centre_lat=round(centre.y, 7),
            resolution_m=cfg.resolution_m, width_px=rgb.shape[1], height_px=rgb.shape[0],
            valid_fraction=round(valid_fraction, 4), gt_coverage=round(float(gt.mean()), 4),
            n_gt_polygons_touching=n_polys,
            image_path=f"images/{tile_id}.png", gt_mask_path=f"gt_masks/{tile_id}.png",
            image_licence=scene["image_licence"], label_licence=scene["label_licence"],
        ))
        print(f"  saved {tile_id}: GT coverage {gt.mean():.3f}, {n_polys} polygons touching")
    return rows


def save_figures(meta: pd.DataFrame, processed: Path, labels_by_scene: dict, examples: Path) -> None:
    """first_tile.png (image | mask overlay + vector outlines) and an overview of all tiles."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    def overlay(ax, rgb, gt, alpha=0.35):
        ax.imshow(rgb)
        layer = np.zeros((*gt.shape, 4)); layer[gt] = (0.0, 0.85, 1.0, alpha)
        ax.imshow(layer)

    first = meta.iloc[0]
    rgb = np.asarray(Image.open(processed / first.image_path).convert("RGB"))
    gt = np.asarray(Image.open(processed / first.gt_mask_path)) > 0
    fig, axes = plt.subplots(1, 2, figsize=(14, 7.4))
    axes[0].imshow(rgb); axes[0].set_title("Aerial image (Open Cities drone imagery)")
    overlay(axes[1], rgb, gt)
    # Vector outlines drawn independently of the mask: if outline and fill coincide on the roofs,
    # the polygon -> pixel transform is right.
    labels = labels_by_scene[first.scene_id]
    tile_box = box(first.minx, first.miny, first.maxx, first.maxy)
    res = first.resolution_m
    for geom in labels[labels.intersects(tile_box)].clip(tile_box).geometry:
        for poly in getattr(geom, "geoms", [geom]):
            if poly.geom_type != "Polygon":
                continue
            xs, ys = poly.exterior.xy
            axes[1].plot((np.array(xs) - first.minx) / res, (first.maxy - np.array(ys)) / res, color="yellow", lw=0.6)
    axes[1].set_title("Ground truth: mask (cyan fill) + polygon outlines (yellow)")
    axes[1].legend(handles=[Patch(color=(0, .85, 1, .5), label="GT mask"), Patch(color="yellow", label="GT polygon outline")],
                   loc="lower right", fontsize=9)
    for ax in axes:
        ax.set_xlim(0, rgb.shape[1]); ax.set_ylim(rgb.shape[0], 0); ax.axis("off")
    fig.suptitle(f"Tile {first.tile_id} | {first.tile_id.split('_')[0].upper()} | "
                 f"{first.maxx - first.minx:.0f} m x {first.maxy - first.miny:.0f} m at {res} m/px | "
                 f"GT coverage {first.gt_coverage:.2f} | real data", fontsize=11)
    fig.text(0.5, 0.01, "Imagery: Open Cities AI Challenge (CC BY 4.0). Labels: Open Cities / OpenStreetMap contributors (ODbL).",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95)); fig.savefig(examples / "first_tile.png", dpi=150); plt.close(fig)

    n = len(meta); cols = 5; rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.4 * rows))
    for ax, (_, row) in zip(np.ravel(axes), meta.iterrows()):
        overlay(ax, np.asarray(Image.open(processed / row.image_path).convert("RGB")),
                np.asarray(Image.open(processed / row.gt_mask_path)) > 0)
        ax.set_title(f"{row.tile_id.split('_', 2)[2]}  GT cov {row.gt_coverage:.2f}", fontsize=9)
    for ax in np.ravel(axes):
        ax.axis("off")
    fig.suptitle("All prepared tiles with ground-truth overlay (cyan). Real data.", fontsize=11)
    fig.tight_layout(); fig.savefig(examples / "tiles_overview.png", dpi=110); plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--figures", action="store_true", help="also write results/examples/first_tile.png and tiles_overview.png")
    args = parser.parse_args()

    cfg = load_config()
    if not cfg.scenes:
        print("No scenes listed in config.yaml", file=sys.stderr); return 1
    out = cfg.processed_dir
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "gt_masks").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.seed)

    rows, labels_by_scene = [], {}
    for scene in cfg.scenes:
        rows += prepare_scene(scene, cfg, out, rng)
    meta = pd.DataFrame(rows).sort_values("tile_id").reset_index(drop=True)
    meta.to_csv(out / "tiles.csv", index=False)
    print(f"Wrote {len(meta)} tiles and {out / 'tiles.csv'}")

    if args.figures:
        for scene in cfg.scenes:
            crs = meta.loc[meta.scene_id == scene["scene_id"], "crs"].iloc[0]
            labels_by_scene[scene["scene_id"]] = load_label_polygons(cfg.data_dir / scene["labels"], crs)
        examples = cfg.results_dir / "examples"; examples.mkdir(parents=True, exist_ok=True)
        save_figures(meta, out, labels_by_scene, examples)
        print(f"Wrote figures to {examples}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
