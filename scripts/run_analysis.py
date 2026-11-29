"""Compute the per-tile feature table from AI predictions ONLY.

Reads:  data/processed/tiles.csv (ground-truth columns are dropped on load),
        data/predictions/predictions.csv, masks/, polygons/
Writes: data/processed/split.csv       scene-level validation/test split
        results/metrics/features.csv   one row per tile
        results/metrics/risk_scoring_config.json   frozen v1 scoring (bounds fitted on validation only)
        results/metrics/risk_scores.csv   score, per-feature contributions and DISPLAY ranks for every tile
                                          (ties listed by tile ID; evaluation uses expected value over ties)
        results/metrics/feature_correlations.csv   Spearman correlations between core features
        results/examples/feature_extremes.png   3 most extreme tiles for each mask feature
        results/examples/polygon_feature_extremes.png   same for polygon (model-outline) features

No ground-truth mask or label file is opened by this script.

Usage: python scripts/run_analysis.py
"""

from __future__ import annotations

import sys

import geopandas as gpd
import numpy as np
import pandas as pd
from PIL import Image
from shapely.geometry import box

from mapgap.config import load_config
from mapgap.data_loader import make_scene_split, min_cross_split_distance
from mapgap.features import drop_ground_truth_columns, extract_tile_features, label_regions
from mapgap.prioritization import rank_tiles
from mapgap.risk_scoring import explain_score, fit_scoring_config, save_scoring_config, score_tiles

# feature -> (direction that counts as "extreme", label for the figure)
EXTREMES = {
    "coverage": ("high", "highest predicted building coverage"),
    "largest_region_m2": ("high", "largest single predicted region"),
    "largest_to_median": ("high", "highest largest/median region ratio"),
    "large_region_share": ("high", "most predicted area in unusually large regions"),
    "shape_irregularity": ("high", "most irregular shapes (lowest compactness)"),
    "mean_solidity": ("low", "lowest solidity (most concave shapes)"),
}


def main() -> int:
    cfg = load_config()
    tiles = drop_ground_truth_columns(pd.read_csv(cfg.processed_dir / "tiles.csv"), keep=["label_licence"])
    pred_dir = cfg.data_dir / "predictions"
    preds = drop_ground_truth_columns(pd.read_csv(pred_dir / "predictions.csv"))
    table = tiles[["tile_id", "region", "scene_id", "resolution_m", "valid_fraction", "image_path",
                   "minx", "miny", "maxx", "maxy"]].merge(
        preds[["tile_id", "mask_path", "polygons_path", "has_probability_map"]], on="tile_id", how="inner")
    if table.empty:
        print("No tiles with predictions found. Run prepare_dataset.py and prepare_predictions.py first.", file=sys.stderr)
        return 1
    if table["has_probability_map"].any():
        print("Probability maps are listed, but loading them is not implemented yet.", file=sys.stderr)
        return 1

    rows = []
    for t in table.itertuples(index=False):
        mask = np.asarray(Image.open(pred_dir / t.mask_path)) > 0
        polys = gpd.read_file(pred_dir / t.polygons_path)
        confidences = polys["confidence"].to_numpy() if len(polys) else None
        # The model's own outlines that belong to this tile: centroid inside the tile, so each
        # building is counted in exactly one tile. Full (unclipped) outlines keep true sizes.
        tile_box = box(t.minx, t.miny, t.maxx, t.maxy)
        own = polys[polys.geometry.centroid.within(tile_box)] if len(polys) else polys
        feats = extract_tile_features(
            mask, valid=None,  # every tile has valid_fraction >= tiles.min_valid_fraction (checked in prepare_dataset)
            probability_map=None,  # Google Open Buildings provides no per-pixel probabilities -> uncertainty skipped
            confidences=confidences, connectivity=cfg.connectivity, large_region_factor=cfg.large_region_factor,
            min_region_px=cfg.min_region_px, pixel_area_m2=t.resolution_m ** 2, polygons=list(own.geometry))
        rows.append(dict(tile_id=t.tile_id, region=t.region, scene_id=t.scene_id, n_pred_polygons=len(polys), **feats))

    features = pd.DataFrame(rows)
    out = cfg.metrics_dir; out.mkdir(parents=True, exist_ok=True)
    features.round(6).to_csv(out / "features.csv", index=False)
    print(f"Wrote {len(features)} rows x {features.shape[1]} columns to {out / 'features.csv'}")
    print(features.drop(columns=["tile_id", "region", "scene_id"]).describe().T[["mean", "min", "50%", "max"]].round(3).to_string())
    print("NaN values per column:", features.isna().sum()[features.isna().sum() > 0].to_dict() or "none")

    # How much do the features overlap? (Spearman rank correlation; predictions only, no ground truth)
    core = ["coverage", "largest_region_m2", "largest_to_median", "large_region_share", "shape_irregularity", "mean_solidity",
            "poly_largest_m2", "poly_largest_to_median", "poly_large_share", "poly_compactness", "poly_solidity",
            "poly_touching_share", "poly_count_per_ha"]
    corr = features[core].corr(method="spearman").round(3)
    corr.to_csv(out / "feature_correlations.csv")
    print("Spearman correlation with coverage:\n" + corr["coverage"].to_string())
    print("Spearman: mask-region vs polygon versions:\n" + corr.loc[core[1:6], core[6:11]].to_string())
    print("Extreme tiles by scene:", features.groupby("scene_id")["coverage"].median().round(3).to_dict(), "(median coverage)")

    save_extremes(features, table.set_index("tile_id"), cfg, pred_dir)
    save_polygon_extremes(features, table.set_index("tile_id"), cfg, pred_dir)

    score_and_rank(features, tiles, cfg)
    return 0


def score_and_rank(features: pd.DataFrame, tiles: pd.DataFrame, cfg) -> None:
    """Scene-level split, fit v1 normalisation on validation only, score and rank every tile."""
    split = make_scene_split(tiles, cfg.split["validation_scenes"], cfg.split["test_scenes"])
    gap = min_cross_split_distance(tiles, split)
    if gap < float(cfg.split["min_gap_m"]):
        raise RuntimeError(f"Validation and test tiles are only {gap:.0f} m apart (need >= {cfg.split['min_gap_m']} m)")
    split.to_csv(cfg.processed_dir / "split.csv", index=False)
    counts = split.groupby(["split", "scene_id"]).size().to_dict()
    print(f"Split: {counts}; closest validation-test tiles are {gap:,.0f} m apart")

    feats = features.merge(split[["tile_id", "split"]], on="tile_id").set_index("tile_id")
    validation = feats[feats["split"] == "validation"]
    config = fit_scoring_config(validation, cfg.weights, tuple(cfg.normalization_percentiles), "validation")
    config["validation_scenes"] = cfg.split["validation_scenes"]
    save_scoring_config(config, cfg.metrics_dir / "risk_scoring_config.json")

    scored = score_tiles(feats, config)
    scored.insert(0, "split", feats["split"]); scored.insert(0, "scene_id", feats["scene_id"])
    overall = rank_tiles(scored["risk_score"])
    scored["rank_overall"] = pd.Series(overall.index, index=overall.values)
    scored["rank_in_split"] = 0
    for name, group in scored.groupby("split"):
        r = rank_tiles(group["risk_score"])
        scored.loc[r.values, "rank_in_split"] = r.index.to_numpy()
    # Ranks are DISPLAY order (ties listed by tile ID). Evaluation never uses them: it takes the
    # expected value over random tie order (see mapgap.prioritization, "TIE RULE").
    scored["tie_group_size"] = scored.groupby(scored["risk_score"].round(9))["risk_score"].transform("size")
    scored["explanation"] = [explain_score(row, cfg.weights) for _, row in scored.iterrows()]
    scored = scored.sort_values("rank_overall")
    scored.reset_index().round(4).to_csv(cfg.metrics_dir / "risk_scores.csv", index=False)
    print(f"Wrote {cfg.metrics_dir / 'risk_scores.csv'} and risk_scoring_config.json")
    print("Bounds (fitted on validation):", config["bounds"])
    print(scored.groupby("split")["risk_score"].describe()[["count", "mean", "min", "50%", "max"]].round(1).to_string())
    print(scored[["scene_id", "split", "risk_score", "rank_overall", "rank_in_split"]].head(5).to_string())
    print(scored[["scene_id", "split", "risk_score", "rank_overall", "rank_in_split"]].tail(3).to_string())
    ties = scored["risk_score"].round(6).duplicated(keep=False).sum()
    print(f"Tiles sharing an identical score: {ties}")


def save_extremes(features: pd.DataFrame, table: pd.DataFrame, cfg, pred_dir) -> None:
    """Grid: one row per feature, its 3 most extreme tiles, with predicted regions drawn.

    Regions larger than ``large_region_factor`` x the tile median are filled red, others teal.
    Ground truth is NOT shown: this checks what the features react to, not whether they are right.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(len(EXTREMES), 3, figsize=(12, 4.3 * len(EXTREMES)))
    for row, (feat, (direction, label)) in enumerate(EXTREMES.items()):
        ranked = features.dropna(subset=[feat]).sort_values([feat, "tile_id"], ascending=[direction == "low", True])
        for col, rec in enumerate(ranked.head(3).itertuples(index=False)):
            ax = axes[row, col]
            rgb = np.asarray(Image.open(cfg.processed_dir / table.loc[rec.tile_id, "image_path"]).convert("RGB"))
            labels, areas = label_regions(np.asarray(Image.open(pred_dir / table.loc[rec.tile_id, "mask_path"])) > 0, cfg.connectivity)
            layer = np.zeros((*labels.shape, 4))
            if areas.size:
                large_ids = np.flatnonzero(areas > cfg.large_region_factor * np.median(areas)) + 1
                is_large = np.isin(labels, large_ids)
                layer[(labels > 0) & ~is_large] = (0.0, 0.6, 0.6, 0.45)
                layer[is_large] = (0.9, 0.1, 0.1, 0.5)
            ax.imshow(rgb); ax.imshow(layer); ax.axis("off")
            ax.set_title(f"{rec.tile_id}\n{feat} = {getattr(rec, feat):.3g}", fontsize=9)
        axes[row, 0].text(-0.06, 0.5, label, transform=axes[row, 0].transAxes, rotation=90, va="center", ha="right", fontsize=10)
    fig.legend(handles=[Patch(color=(0, .6, .6, .6), label="predicted region"),
                        Patch(color=(.9, .1, .1, .6), label=f"region > {cfg.large_region_factor:g} x tile median area")],
               loc="lower center", ncol=2, fontsize=10)
    fig.suptitle("3 most extreme tiles per feature (predictions only, no ground truth). Real data.", fontsize=12)
    fig.tight_layout(rect=(0.02, 0.02, 1, 0.98), h_pad=2.0)
    examples = cfg.results_dir / "examples"; examples.mkdir(parents=True, exist_ok=True)
    fig.savefig(examples / "feature_extremes.png", dpi=100); plt.close(fig)
    print(f"Wrote {examples / 'feature_extremes.png'}")


POLYGON_EXTREMES = {
    "poly_largest_m2": ("high", "largest single outline drawn by the model"),
    "poly_large_share": ("high", "most outline area in unusually large outlines"),
    "poly_compactness": ("low", "least compact outlines"),
    "poly_solidity": ("low", "most concave outlines"),
}


def save_polygon_extremes(features: pd.DataFrame, table: pd.DataFrame, cfg, pred_dir) -> None:
    """Grid of the 3 most extreme tiles per polygon feature, drawing the model's own outlines.

    Outlines larger than ``large_region_factor`` x the tile's median outline are red, others yellow.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(len(POLYGON_EXTREMES), 3, figsize=(12, 4.3 * len(POLYGON_EXTREMES)))
    for row, (feat, (direction, label)) in enumerate(POLYGON_EXTREMES.items()):
        ranked = features.dropna(subset=[feat]).sort_values([feat, "tile_id"], ascending=[direction == "low", True])
        for col, rec in enumerate(ranked.head(3).itertuples(index=False)):
            ax = axes[row, col]
            t = table.loc[rec.tile_id]
            ax.imshow(np.asarray(Image.open(cfg.processed_dir / t["image_path"]).convert("RGB")))
            polys = gpd.read_file(pred_dir / t["polygons_path"])
            if len(polys):
                median = np.median(polys.area)
                for geom, area in zip(polys.geometry, polys.area):
                    for poly in getattr(geom, "geoms", [geom]):
                        xs, ys = poly.exterior.xy
                        big = area > cfg.large_region_factor * median
                        ax.plot((np.array(xs) - t["minx"]) / t["resolution_m"], (t["maxy"] - np.array(ys)) / t["resolution_m"],
                                color="red" if big else "yellow", lw=1.4 if big else 0.6)
            ax.set_xlim(0, 512); ax.set_ylim(512, 0); ax.axis("off")
            ax.set_title(f"{rec.tile_id}\n{feat} = {getattr(rec, feat):.3g}", fontsize=9)
        axes[row, 0].text(-0.06, 0.5, label, transform=axes[row, 0].transAxes, rotation=90, va="center", ha="right", fontsize=10)
    fig.legend(handles=[Line2D([], [], color="yellow", label="model outline"),
                        Line2D([], [], color="red", lw=2, label=f"outline > {cfg.large_region_factor:g} x tile median")],
               loc="lower center", ncol=2, fontsize=10)
    fig.suptitle("3 most extreme tiles per polygon feature (Google's own outlines, no ground truth). Real data.", fontsize=12)
    fig.tight_layout(rect=(0.02, 0.02, 1, 0.98), h_pad=2.0)
    fig.savefig(cfg.results_dir / "examples" / "polygon_feature_extremes.png", dpi=100); plt.close(fig)
    print(f"Wrote {cfg.results_dir / 'examples' / 'polygon_feature_extremes.png'}")


if __name__ == "__main__":
    sys.exit(main())
