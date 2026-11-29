"""Ground-truth evaluation: compare a predicted mask with the label mask for one tile.

Conventions (fixed here so every experiment uses the same rules):
- If prediction AND ground truth are both empty, IoU = 1.0 (perfect agreement) and error = 0.
- If only one is empty, IoU = 0.0.
- FN rate is NaN when the ground truth has no buildings; FP share is NaN when nothing was predicted.

How to test: ``pytest tests/test_evaluation.py``
"""

from __future__ import annotations

import math

import numpy as np

from mapgap.data_loader import check_same_shape, validate_mask


def confusion_counts(prediction: np.ndarray, ground_truth: np.ndarray) -> dict[str, int]:
    """Pixel counts of true/false positives/negatives."""
    pred = validate_mask(prediction, "prediction")
    gt = validate_mask(ground_truth, "ground truth")
    check_same_shape(pred, gt)
    return dict(tp=int((pred & gt).sum()), fp=int((pred & ~gt).sum()), fn=int((~pred & gt).sum()), tn=int((~pred & ~gt).sum()))


def tile_iou(prediction: np.ndarray, ground_truth: np.ndarray) -> float:
    """Intersection over union of building pixels, in [0, 1] (both-empty tiles score 1.0)."""
    c = confusion_counts(prediction, ground_truth)
    union = c["tp"] + c["fp"] + c["fn"]
    return 1.0 if union == 0 else c["tp"] / union


def tile_metrics(prediction: np.ndarray, ground_truth: np.ndarray) -> dict[str, float]:
    """All tile-level metrics: IoU, error severity (1 - IoU), FN rate, FP share, pixel counts."""
    c = confusion_counts(prediction, ground_truth)
    union = c["tp"] + c["fp"] + c["fn"]
    iou = 1.0 if union == 0 else c["tp"] / union
    gt_pixels, pred_pixels = c["tp"] + c["fn"], c["tp"] + c["fp"]
    return dict(
        iou=iou,
        error_severity=1.0 - iou,
        fn_rate=c["fn"] / gt_pixels if gt_pixels else math.nan,
        fp_share=c["fp"] / pred_pixels if pred_pixels else math.nan,
        gt_coverage=gt_pixels / prediction.size,
        **{k: float(v) for k, v in c.items()},
    )


def error_overlay(prediction: np.ndarray, ground_truth: np.ndarray) -> np.ndarray:
    """RGBA overlay: TP green, FP orange, FN red, background transparent (for the app)."""
    pred = validate_mask(prediction, "prediction")
    gt = validate_mask(ground_truth, "ground truth")
    check_same_shape(pred, gt)
    rgba = np.zeros((*pred.shape, 4), dtype=np.uint8)
    rgba[pred & gt] = (40, 167, 69, 150)
    rgba[pred & ~gt] = (255, 140, 0, 160)
    rgba[~pred & gt] = (220, 20, 60, 160)
    return rgba
