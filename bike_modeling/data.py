"""Prepared-data loading, target transforms, and baseline metrics."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from IPython.display import display
from sklearn.metrics import mean_absolute_error, mean_squared_error


@dataclass
class ModelingData:
    arrays: dict[str, np.ndarray]
    preprocessing: dict[str, Any]

    def __getitem__(self, key: str) -> np.ndarray:
        return self.arrays[key]


def load_prepared_data(path: str | Path = "modeling_data.npz") -> ModelingData:
    """Load arrays exported by the final cell of data_preparation.ipynb."""
    data_path = Path(path)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Prepared-data handoff not found: {data_path.resolve()}. "
            "Run data_preparation.ipynb through its final export cell first."
        )

    with np.load(data_path, allow_pickle=False) as archive:
        arrays = {key: archive[key].copy() for key in archive.files}
    preprocessing = json.loads(str(arrays.pop("preprocessing_json").item()))

    required = {
        "X_train", "X_val", "X_test", "y_train", "y_val", "y_test",
        "y_train_raw", "y_val_raw", "y_test_raw", "train_hr",
        "train_workingday", "val_hr", "val_workingday", "val_weathersit",
        "test_date", "test_hr", "test_weekday", "test_holiday",
        "test_workingday", "test_weathersit",
    }
    missing = required.difference(arrays)
    if missing:
        raise ValueError(f"Prepared-data handoff is missing arrays: {sorted(missing)}")

    for split in ("train", "val", "test"):
        x = arrays[f"X_{split}"]
        y = arrays[f"y_{split}"]
        y_raw = arrays[f"y_{split}_raw"]
        if x.ndim != 2 or y.ndim != 1 or y_raw.ndim != 1:
            raise ValueError(f"Unexpected {split} shapes: X={x.shape}, y={y.shape}, raw={y_raw.shape}")
        if not (len(x) == len(y) == len(y_raw)):
            raise ValueError(f"Row count mismatch in {split} arrays.")
        if x.shape[1] != len(preprocessing["feature_names"]):
            raise ValueError(f"{split} feature width does not match preprocessing metadata.")

    print(
        "Prepared arrays:",
        f"train={arrays['X_train'].shape}",
        f"validation={arrays['X_val'].shape}",
        f"test={arrays['X_test'].shape}",
        f"target_transform={preprocessing['target_transform']}",
    )
    return ModelingData(arrays=arrays, preprocessing=preprocessing)


def _from_target(y: np.ndarray, transform: str) -> np.ndarray:
    values = np.asarray(y, dtype=np.float32).reshape(-1)
    if transform == "log1p_expm1":
        return np.maximum(np.expm1(np.maximum(values, 0.0)), 0.0)
    if transform == "identity":
        return np.maximum(values, 0.0)
    raise ValueError(f"Unsupported target transform: {transform}")


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }


def _baseline_predictions(data: ModelingData, split: str) -> np.ndarray:
    train_keys = pd.MultiIndex.from_arrays(
        [data["train_hr"], data["train_workingday"]], names=["hr", "workingday"]
    )
    train_target = pd.Series(data["y_train_raw"], index=train_keys)
    grouped = train_target.groupby(level=["hr", "workingday"]).mean()
    global_mean = float(data["y_train_raw"].mean())
    query = pd.MultiIndex.from_arrays(
        [data[f"{split}_hr"], data[f"{split}_workingday"]], names=["hr", "workingday"]
    )
    return np.asarray(
        [grouped.get(key, global_mean) for key in query], dtype=np.float32
    )


def naive_baseline(data: ModelingData) -> dict[str, pd.DataFrame]:
    """Evaluate the fixed training-only hour/workingday baseline."""
    rows = []
    predictions: dict[str, pd.DataFrame] = {}
    for split in ("val", "test"):
        y_true = data[f"y_{split}_raw"]
        y_pred = _baseline_predictions(data, split)
        predictions[split] = pd.DataFrame({"actual": y_true, "baseline": y_pred})
        rows.append({"split": split, **_metrics(y_true, y_pred)})

    result = pd.DataFrame(rows).set_index("split")
    print("Naive baseline — metrics in rental counts:")
    display(result.round(3))
    return {"metrics": result, "predictions": predictions}
