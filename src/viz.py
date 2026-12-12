"""Visualization helpers for echocardiography frames, ROI boxes, and masks."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle


def _box_coords(box: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(box)
    if ys.size == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max() - xs.min()), int(ys.max() - ys.min())


def plot_frame(
    image: np.ndarray,
    mask: np.ndarray | None = None,
    box: np.ndarray | None = None,
    pred: np.ndarray | None = None,
    ax: plt.Axes | None = None,
    title: str | None = None,
) -> plt.Axes:
    """Plot a single grayscale echo frame with optional mask, prediction, and ROI box."""
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))

    ax.imshow(image, cmap="gray")

    if mask is not None and np.any(mask):
        overlay = np.zeros((*mask.shape, 4), dtype=np.float32)
        overlay[mask.astype(bool)] = [0.0, 1.0, 0.3, 0.45]  # green = ground truth
        ax.imshow(overlay)

    if pred is not None and np.any(pred):
        overlay = np.zeros((*pred.shape, 4), dtype=np.float32)
        overlay[pred.astype(bool)] = [1.0, 0.2, 0.2, 0.45]  # red = prediction
        ax.imshow(overlay)

    if box is not None:
        coords = _box_coords(box)
        if coords is not None:
            x, y, w, h = coords
            ax.add_patch(
                Rectangle((x, y), w, h, linewidth=1.5, edgecolor="cyan", facecolor="none")
            )

    if title:
        ax.set_title(title)
    ax.axis("off")
    return ax


def plot_labeled_frames(
    item: dict[str, Any],
    pred_vol: np.ndarray | None = None,
    figsize: tuple[float, float] = (14, 4.5),
) -> plt.Figure:
    """Plot all labeled frames for a single training video item."""
    frames = item["frames"]
    fig, axes = plt.subplots(1, len(frames), figsize=figsize)
    if len(frames) == 1:
        axes = [axes]

    for ax, f_idx in zip(axes, frames):
        img = item["video"][:, :, f_idx]
        gt = item["label"][:, :, f_idx]
        pred = pred_vol[:, :, f_idx] if pred_vol is not None else None
        plot_frame(
            img,
            mask=gt,
            box=item.get("box"),
            pred=pred,
            ax=ax,
            title=f"{item['name']} ({item['dataset']}) — frame {f_idx}",
        )

    fig.tight_layout()
    return fig
