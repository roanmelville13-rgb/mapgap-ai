"""Compare cached AI prediction masks with ground-truth masks, tile by tile.

Writes:
- results/metrics/tile_metrics.csv          one row per tile (shift-corrected and uncorrected)
- results/metrics/prediction_summary.json   pooled and mean IoU, per scene and overall
- results/examples/prediction_overlays.png  error overlays for 2 random tiles per scene (seeded,
                                            not hand-picked)
- results/examples/alignment_check.png      predicted outlines over imagery, before vs after shift

This file contains ground truth, so it must NEVER be read by feature extraction or risk scoring.

Usage: python scripts/evaluate_predictions.py   (after prepare_dataset.py and prepare_predictions.py)
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from PIL import Image

from mapgap.config import load_config
from mapgap.evaluation import error_overlay, pooled_iou, tile_metrics


def read_mask(path) -> np.ndarray:
    return np.asarray(Image.open(path)) > 0


def summarise(df: pd.DataFrame, prefix: str) -> dict:
    sub = df[[c for c in df.columns if c.startswith(prefix)]].rename(columns=lambda c: c[len(prefix):])
    return dict(n_tiles=int(len(sub)), pooled_iou=round(pooled_iou(sub), 4),
                mean_iou=round(float(sub["iou"].mean()), 4), median_iou=round(float(sub["iou"].median()), 4),
                min_iou=round(float(sub["iou"].min()), 4), max_iou=round(float(sub["iou"].max()), 4),
                mean_fn_rate=round(float(sub["fn_rate"].mean()), 4), mean_fp_share=round(float(sub["fp_share"].mean()), 4))


def main() -> int:
    cfg = load_config()
    processed, preds_dir = cfg.processed_dir, cfg.data_dir / "predictions"
    tiles = pd.read_csv(processed / "tiles.csv")
    preds = pd.read_csv(preds_dir / "predictions.csv")
    df = tiles.merge(preds[["tile_id", "shift_dx_m", "shift_dy_m", "n_pred_polygons", "mean_confidence"]], on="tile_id", how="inner")
    if len(df) != len(tiles):
        print(f"Warning: {len(tiles) - len(df)} tiles have no predictions", file=sys.stderr)

    rows = []
    for t in df.itertuples(index=False):
        gt = read_mask(processed / t.gt_mask_path)
        row = dict(tile_id=t.tile_id, scene_id=t.scene_id, region=t.region)
        for prefix, folder in (("", "masks"), ("unshifted_", "masks_unshifted")):
            m = tile_metrics(read_mask(preds_dir / folder / f"{t.tile_id}.png"), gt)
            row.update({prefix + k: v for k, v in m.items()})
        rows.append(row)
    metrics = pd.DataFrame(rows)
    out = cfg.metrics_dir; out.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out / "tile_metrics.csv", index=False)

    core = ["iou", "fn_rate", "fp_share", "tp", "fp", "fn"]
    shifted = metrics[["scene_id"] + core]
    unshifted = metrics[["scene_id"] + ["unshifted_" + c for c in core]]
    summary = dict(
        note="Real data. Predictions: Google Open Buildings v3; labels: Open Cities AI Challenge. "
             "Shift-corrected = one translation per scene estimated on non-evaluation cells.",
        overall=dict(shift_corrected=summarise(shifted, ""), uncorrected=summarise(unshifted, "unshifted_")),
        per_scene={sid: dict(shift_corrected=summarise(shifted[shifted.scene_id == sid], ""),
                             uncorrected=summarise(unshifted[unshifted.scene_id == sid], "unshifted_"))
                   for sid in metrics.scene_id.unique()},
        both_empty_tiles=int(metrics["both_empty"].sum()),
    )
    (out / "prediction_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["overall"], indent=2))
    for sid, s in summary["per_scene"].items():
        print(f"{sid}: pooled IoU {s['uncorrected']['pooled_iou']:.3f} -> {s['shift_corrected']['pooled_iou']:.3f} "
              f"(mean {s['shift_corrected']['mean_iou']:.3f}, range {s['shift_corrected']['min_iou']:.3f}-{s['shift_corrected']['max_iou']:.3f})")

    # ---- figures: 2 random tiles per scene (seeded), never hand-picked ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    rng = np.random.default_rng(cfg.seed)
    picks = [tid for sid in metrics.scene_id.unique()
             for tid in rng.choice(metrics.loc[metrics.scene_id == sid, "tile_id"].to_numpy(), size=2, replace=False)]
    lookup = df.set_index("tile_id"); mlookup = metrics.set_index("tile_id")
    examples = cfg.results_dir / "examples"; examples.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, len(picks) // 2, figsize=(4.2 * len(picks) // 2, 9.8))
    for ax, tid in zip(np.ravel(axes.T), picks):
        rgb = np.asarray(Image.open(processed / lookup.loc[tid, "image_path"]).convert("RGB"))
        ax.imshow(rgb); ax.imshow(error_overlay(read_mask(preds_dir / "masks" / f"{tid}.png"), read_mask(processed / lookup.loc[tid, "gt_mask_path"])))
        ax.set_title(f"{tid}\nIoU {mlookup.loc[tid, 'iou']:.2f} | FN rate {mlookup.loc[tid, 'fn_rate']:.2f}", fontsize=9); ax.axis("off")
    fig.legend(handles=[Patch(color=(40/255, 167/255, 69/255), label="TP: predicted and labelled"),
                        Patch(color=(1, 140/255, 0), label="FP: predicted, not labelled"),
                        Patch(color=(220/255, 20/255, 60/255), label="FN: labelled, not predicted")],
               loc="lower center", ncol=3, fontsize=10)
    fig.suptitle("Google Open Buildings vs Open Cities labels (shift-corrected). 2 random tiles per scene. Real data.", fontsize=12)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95), h_pad=2.5); fig.savefig(examples / "prediction_overlays.png", dpi=120); plt.close(fig)

    # alignment check: GT fill + predicted outline before/after shift, one random tile per scene
    first = picks[::2]
    fig, axes = plt.subplots(2, len(first), figsize=(4.4 * len(first), 9.8))
    for col, tid in enumerate(first):
        rgb = np.asarray(Image.open(processed / lookup.loc[tid, "image_path"]).convert("RGB"))
        gt = read_mask(processed / lookup.loc[tid, "gt_mask_path"])
        for row, folder in enumerate(("masks_unshifted", "masks")):
            ax = axes[row, col]; ax.imshow(rgb)
            fill = np.zeros((*gt.shape, 4)); fill[gt] = (0, .85, 1, .35); ax.imshow(fill)
            ax.contour(read_mask(preds_dir / folder / f"{tid}.png"), levels=[0.5], colors="yellow", linewidths=0.7)
            iou = mlookup.loc[tid, "unshifted_iou" if row == 0 else "iou"]
            label = "before shift" if row == 0 else f"after shift ({lookup.loc[tid, 'shift_dx_m']:+.2f}, {lookup.loc[tid, 'shift_dy_m']:+.2f}) m"
            ax.set_title(f"{tid}\n{label} | IoU {iou:.2f}", fontsize=9); ax.axis("off")
    fig.suptitle("Alignment check: labels (cyan fill) vs Google predictions (yellow outline). Real data.", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=2.5); fig.savefig(examples / "alignment_check.png", dpi=120); plt.close(fig)
    print(f"Wrote {out / 'tile_metrics.csv'}, {out / 'prediction_summary.json'} and figures in {examples}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
