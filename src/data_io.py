"""Data loading and Kaggle submission utilities for Mitral Valve Segmentation."""

from __future__ import annotations

import gzip
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
SUBMISSIONS_DIR = PROJECT_ROOT / "submissions"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def load_zipped_pickle(filename: str | Path) -> Any:
    """Load a gzip-compressed pickle file."""
    with gzip.open(filename, "rb") as f:
        return pickle.load(f)


def save_zipped_pickle(obj: Any, filename: str | Path) -> None:
    """Save an object as a gzip-compressed pickle file."""
    with gzip.open(filename, "wb") as f:
        pickle.dump(obj, f, protocol=2)


def load_train_data(data_dir: str | Path = DATA_DIR) -> list[dict[str, Any]]:
    """Load `train.pkl` (list of dicts with name, video, box, label, frames, dataset)."""
    return load_zipped_pickle(Path(data_dir) / "train.pkl")


def load_test_data(data_dir: str | Path = DATA_DIR) -> list[dict[str, Any]]:
    """Load `test.pkl` (list of dicts with name, video)."""
    return load_zipped_pickle(Path(data_dir) / "test.pkl")


def extract_labeled_frames(
    train_data: list[dict[str, Any]],
    dataset: str | None = None,
) -> list[dict[str, Any]]:
    """Extract only the annotated frames from `train_data`.

    Args:
        train_data: Output of `load_train_data()`.
        dataset: Optional filter, e.g. `"expert"` or `"amateur"`.

    Returns:
        List of dicts with keys: `name`, `dataset`, `frame_idx`, `image`, `mask`, `box`.
    """
    samples: list[dict[str, Any]] = []
    for item in train_data:
        if dataset is not None and item["dataset"] != dataset:
            continue
        video = item["video"]
        label = item["label"]
        box = item["box"]
        for frame_idx in item["frames"]:
            samples.append(
                {
                    "name": item["name"],
                    "dataset": item["dataset"],
                    "frame_idx": int(frame_idx),
                    "image": video[:, :, frame_idx],
                    "mask": label[:, :, frame_idx].astype(bool),
                    "box": box.astype(bool),
                }
            )
    return samples


def get_sequences(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized run-length encoding of a 1D binary array.

    Matches the reference `get_sequences` from `task3.ipynb` while running in
    milliseconds on full `(H, W, T)` videos.

    Returns:
        Tuple `(first_indices, lengths)` of 1D integer arrays where each run covers
        `arr[start : start + length] == 1`.
    """
    flat = np.asarray(arr, dtype=np.bool_).ravel()
    if flat.size == 0 or not flat.any():
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    padded = np.empty(flat.size + 2, dtype=np.int8)
    padded[0] = 0
    padded[1:-1] = flat
    padded[-1] = 0
    diff = np.diff(padded)

    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)
    lengths = ends - starts
    return starts, lengths


def rle_decode(
    starts: np.ndarray | list[int],
    lengths: np.ndarray | list[int],
    shape: tuple[int, ...],
) -> np.ndarray:
    """Decode run-length encoded `(starts, lengths)` back into a boolean mask."""
    flat = np.zeros(int(np.prod(shape)), dtype=bool)
    for start, length in zip(starts, lengths):
        flat[int(start) : int(start) + int(length)] = True
    return flat.reshape(shape)


def create_submission(
    predictions: dict[str, np.ndarray],
    output_path: str | Path,
    test_data: list[dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Write a Kaggle submission CSV in the exact format of `sample.csv`.

    Args:
        predictions: Mapping `{video_name: mask}` where `mask` is a binary/boolean
            array of shape `(H, W, T)` matching `item["video"].shape`.
        output_path: Destination CSV path (e.g. `SUBMISSIONS_DIR / "baseline.csv"`).
        test_data: Optional output of `load_test_data()` to validate names & shapes.

    Returns:
        The submission DataFrame (`id`, `value`).
    """
    if test_data is not None:
        expected = {item["name"]: item["video"].shape for item in test_data}
        missing = set(expected) - set(predictions)
        if missing:
            raise ValueError(f"Missing predictions for test videos: {sorted(missing)}")
        for name, exp_shape in expected.items():
            got_shape = tuple(np.asarray(predictions[name]).shape)
            if got_shape != exp_shape:
                raise ValueError(
                    f"Shape mismatch for {name}: expected {exp_shape}, got {got_shape}"
                )
        ordered_names = [item["name"] for item in test_data]
    else:
        ordered_names = list(predictions.keys())

    ids: list[str] = []
    values: list[list[int]] = []

    for name in ordered_names:
        mask = np.asarray(predictions[name], dtype=bool)
        starts, lengths = get_sequences(mask.ravel(order="C"))
        for i, (start, length) in enumerate(zip(starts.tolist(), lengths.tolist())):
            ids.append(f"{name}_{i}")
            values.append([int(start), int(length)])

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({"id": ids, "value": values})
    df.to_csv(output_path, index=False)
    return df
