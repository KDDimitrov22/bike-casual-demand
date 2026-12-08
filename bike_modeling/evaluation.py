"""Held-out evaluation, error analysis, and feature-ablation experiments."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import keras
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from sklearn.metrics import mean_absolute_error

from .architectures import build_model_a
from .config import ARTIFACT_DIR, SEED
from .data import _baseline_predictions, _from_target, _metrics
from .training import ExperimentState


def evaluate_final_model(state: ExperimentState) -> dict[str, Any]:
    """Evaluate the fixed final model once against the held-out test period."""
    if state.final_model is None:
        raise RuntimeError("Fit the final model before running the test evaluation.")
    data = state.data
    predictions = _from_target(
        state.final_model.predict(data["X_test"], verbose=0).reshape(-1),
        data.preprocessing["target_transform"],
    )
    baseline_test = _baseline_predictions(data, "test")
    metrics = pd.DataFrame(
        [
            {"model": "Training baseline", **_metrics(data["y_test_raw"], baseline_test)},
            {"model": state.selected_name, **_metrics(data["y_test_raw"], predictions)},
        ]
    ).set_index("model")
    baseline_mae = float(metrics.loc["Training baseline", "MAE"])
    model_mae = float(metrics.loc[state.selected_name, "MAE"])
    success = model_mae <= baseline_mae / 2.0
    print("Held-out test metrics (rental counts; final model evaluated once):")
    display(metrics.round(3))
    print(
        f"Client success criterion (model MAE <= baseline MAE / 2): "
        f"{'MET' if success else 'NOT MET'}"
    )

    test_frame = pd.DataFrame(
        {
            "date": pd.to_datetime(data["test_date"]),
            "hour": data["test_hr"],
            "weekday": data["test_weekday"],
            "holiday": data["test_holiday"],
            "workingday": data["test_workingday"],
            "weathersit": data["test_weathersit"],
            "actual": data["y_test_raw"],
            "predicted": predictions,
            "baseline": baseline_test,
        }
    )
    test_frame["absolute_error"] = np.abs(test_frame["actual"] - test_frame["predicted"])
    state.evaluation.update(
        {
            "metrics": metrics,
            "success_criterion_met": success,
            "test_frame": test_frame,
            "predictions": predictions,
        }
    )
    return state.evaluation


def plot_two_test_weeks(evaluation: dict[str, Any]) -> Path:
    frame = evaluation["test_frame"].sort_values(["date", "hour"]).copy()
    start = frame["date"].min()
    selected = frame[frame["date"] < start + pd.Timedelta(days=14)]
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(selected["date"] + pd.to_timedelta(selected["hour"], unit="h"),
            selected["actual"], label="Actual", linewidth=1.5)
    ax.plot(selected["date"] + pd.to_timedelta(selected["hour"], unit="h"),
            selected["predicted"], label="MLP prediction", linewidth=1.4)
    ax.plot(selected["date"] + pd.to_timedelta(selected["hour"], unit="h"),
            selected["baseline"], label="Training baseline", alpha=0.7, linewidth=1)
    ax.set_title("Actual and predicted casual rentals — first two test weeks")
    ax.set_ylabel("Rentals per hour")
    ax.legend()
    fig.tight_layout()
    path = ARTIFACT_DIR / "two_test_weeks.png"
    fig.savefig(path, dpi=150)
    plt.show()
    plt.close(fig)
    return path


def plot_error_slices(evaluation: dict[str, Any]) -> pd.DataFrame:
    frame = evaluation["test_frame"]
    by_hour = frame.groupby("hour").apply(
        lambda group: mean_absolute_error(group["actual"], group["predicted"]),
        include_groups=False,
    ).rename("MAE")
    by_weather = frame.groupby("weathersit").apply(
        lambda group: mean_absolute_error(group["actual"], group["predicted"]),
        include_groups=False,
    ).rename("MAE")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    by_hour.plot(kind="bar", ax=axes[0], color="#2874a6")
    axes[0].set_title("Test MAE by hour")
    axes[0].set_xlabel("Hour")
    axes[0].set_ylabel("MAE (rentals)")
    by_weather.plot(kind="bar", ax=axes[1], color="#d68910")
    axes[1].set_title("Test MAE by weather category")
    axes[1].set_xlabel("Weather situation code")
    axes[1].set_ylabel("MAE (rentals)")
    fig.tight_layout()
    path = ARTIFACT_DIR / "test_mae_slices.png"
    fig.savefig(path, dpi=150)
    plt.show()
    plt.close(fig)
    print("Test MAE by hour:")
    display(by_hour.round(2).to_frame())
    print("Test MAE by weather situation:")
    display(by_weather.round(2).to_frame())
    return pd.concat({"by_hour": by_hour, "by_weather": by_weather}, axis=1)


def show_largest_errors(evaluation: dict[str, Any], count: int = 15) -> pd.DataFrame:
    columns = [
        "date", "hour", "weekday", "holiday", "workingday",
        "weathersit", "actual", "predicted", "absolute_error",
    ]
    largest = evaluation["test_frame"].nlargest(count, "absolute_error")[columns]
    rounded = largest.copy()
    numeric_columns = rounded.select_dtypes(include="number").columns
    rounded[numeric_columns] = rounded[numeric_columns].round(2)
    display(rounded)
    print(
        "Interpretation: these are associations in the held-out sample, not causal findings. "
        "Unobserved events and the use of measured rather than forecast weather may contribute."
    )
    return largest


def run_calendar_hypothesis(state: ExperimentState) -> dict[str, float]:
    """Validation-only ablation: does removing weather harm a fixed shallow MLP?"""
    feature_names = state.data.preprocessing["feature_names"]
    weather_features = {"weathersit", "temp", "hum", "windspeed", "temp_x_leisure_day"}
    indices = [i for i, name in enumerate(feature_names) if name not in weather_features]
    if not indices:
        raise ValueError("No calendar-only columns remain for the ablation.")
    x_train = state.data["X_train"][:, indices]
    x_val = state.data["X_val"][:, indices]
    keras.utils.set_random_seed(SEED + 99)
    model = build_model_a(len(indices))
    history = model.fit(
        x_train,
        state.data["y_train"],
        validation_data=(x_val, state.data["y_val"]),
        epochs=160,
        batch_size=128,
        verbose=0,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=14, min_delta=1e-4,
                restore_best_weights=True,
            )
        ],
    )
    calendar_prediction = _from_target(
        model.predict(x_val, verbose=0).reshape(-1),
        state.data.preprocessing["target_transform"],
    )
    full_prediction = state.validation_predictions[state.selected_name]
    result = {
        "calendar_only_validation_MAE": _metrics(
            state.data["y_val_raw"], calendar_prediction
        )["MAE"],
        "selected_full_model_validation_MAE": _metrics(
            state.data["y_val_raw"], full_prediction
        )["MAE"],
        "calendar_only_features": len(indices),
        "full_feature_count": len(feature_names),
        "epochs": len(history.history["loss"]),
    }
    print("Research question: do weather inputs improve validation accuracy beyond calendar features?")
    display(pd.Series(result, name="result").to_frame())
    print("This ablation uses validation only and does not change the already-selected final architecture.")
    return result
