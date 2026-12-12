"""Evaluation metrics matching the Kaggle competition (Median Jaccard / IoU)."""

from __future__ import annotations

from typing import Any

import numpy as np


def jaccard_index(pred: np.ndarray, target: np.ndarray) -> float:
    """Compute binary Jaccard index (IoU) between two masks."""
    pred_b = np.asarray(pred, dtype=bool)
    target_b = np.asarray(target, dtype=bool)
    intersection = np.logical_and(pred_b, target_b).sum()
    union = np.logical_or(pred_b, target_b).sum()
    if union == 0:
        return 1.0
    return float(intersection / union)


def evaluate_predictions(
    preds_by_name: dict[str, np.ndarray],
    items: list[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate predicted 3D masks `(H, W, T)` against labeled frames in `items`.

    Returns:
        Dict containing:
          - `median_iou`: Competition metric (median across all labeled frames).
          - `mean_iou`: Mean across all labeled frames.
          - `per_frame`: List of `(name, frame_idx, dataset, iou)` tuples.
    """
    per_frame: list[tuple[str, int, str, float]] = []
    for item in items:
        name = item["name"]
        if name not in preds_by_name:
            raise KeyError(f"Missing prediction for video '{name}'")
        pred_vol = preds_by_name[name]
        label_vol = item["label"]
        for frame_idx in item["frames"]:
            score = jaccard_index(pred_vol[:, :, frame_idx], label_vol[:, :, frame_idx])
            per_frame.append((name, int(frame_idx), item["dataset"], score))

    scores = np.array([row[3] for row in per_frame], dtype=np.float64)
    return {
        "median_iou": float(np.median(scores)) if scores.size else float("nan"),
        "mean_iou": float(np.mean(scores)) if scores.size else float("nan"),
        "per_frame": per_frame,
    }
