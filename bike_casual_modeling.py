"""Modeling and evaluation helpers for the bike casual demand case study."""

from __future__ import annotations

import json
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import keras
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from keras import layers
from sklearn.metrics import mean_absolute_error, mean_squared_error


SEED = 42
ARTIFACT_DIR = Path("modeling_artifacts")
MODEL_DIR = Path("models")


@dataclass
class ModelingData:
    arrays: dict[str, np.ndarray]
    preprocessing: dict[str, Any]

    def __getitem__(self, key: str) -> np.ndarray:
        return self.arrays[key]


@dataclass
class ExperimentState:
    data: ModelingData
    results: pd.DataFrame
    models: dict[str, keras.Model] = field(default_factory=dict)
    histories: dict[str, keras.callbacks.History] = field(default_factory=dict)
    validation_predictions: dict[str, np.ndarray] = field(default_factory=dict)
    baseline: dict[str, pd.DataFrame] = field(default_factory=dict)
    selected_name: str | None = None
    final_model: keras.Model | None = None
    validation_error_q90: float | None = None
    evaluation: dict[str, Any] = field(default_factory=dict)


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


def _compile(model: keras.Model) -> keras.Model:
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="mae",
        metrics=[keras.metrics.MeanAbsoluteError(name="mae")],
    )
    return model


def build_model_a(input_dim: int) -> keras.Model:
    """Shallow/wide MLP; expected to capture smooth feature interactions compactly."""
    model = keras.Sequential(
        [
            keras.Input(shape=(input_dim,), name="features"),
            layers.Dense(128, activation="relu", name="wide_128"),
            layers.Dense(64, activation="relu", name="wide_64"),
            layers.Dense(1, activation="softplus", name="count_output"),
        ],
        name="shallow_wide",
    )
    return _compile(model)


def build_model_b(input_dim: int) -> keras.Model:
    """Deeper regularized MLP; expected to model more complex patterns with controlled overfit."""
    model = keras.Sequential(
        [
            keras.Input(shape=(input_dim,), name="features"),
            layers.Dense(64, activation="relu", name="deep_64_a"),
            layers.BatchNormalization(name="batch_norm_a"),
            layers.Dropout(0.20, name="dropout_a"),
            layers.Dense(48, activation="relu", name="deep_48"),
            layers.BatchNormalization(name="batch_norm_b"),
            layers.Dropout(0.15, name="dropout_b"),
            layers.Dense(24, activation="relu", name="deep_24"),
            layers.Dense(1, activation="softplus", name="count_output"),
        ],
        name="deep_regularized",
    )
    return _compile(model)


def build_model_c(input_dim: int) -> keras.Model:
    """Residual MLP; a skip path may preserve useful first-layer calendar/weather signals."""
    inputs = keras.Input(shape=(input_dim,), name="features")
    stem = layers.Dense(64, activation="relu", name="residual_stem")(inputs)
    residual = layers.Dense(64, activation="relu", name="residual_transform")(stem)
    residual = layers.Dense(64, activation="linear", name="residual_projection")(residual)
    merged = layers.Add(name="residual_add")([stem, residual])
    merged = layers.Activation("relu", name="residual_relu")(merged)
    merged = layers.Dense(32, activation="relu", name="residual_head")(merged)
    outputs = layers.Dense(1, activation="softplus", name="count_output")(merged)
    return _compile(keras.Model(inputs, outputs, name="residual_mlp"))


MODEL_BUILDERS = {
    "A — shallow/wide": build_model_a,
    "B — deep/regularized": build_model_b,
    "C — residual": build_model_c,
}


def make_model_diagram(model: keras.Model, filename: str | Path, title: str) -> Path:
    """Save a compact layer/shape/parameter diagram based on the real Keras model."""
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    output = Path(filename)
    if not output.is_absolute():
        output = ARTIFACT_DIR / output

    if model.name == "residual_mlp":
        nodes = [
            ("features", (0.50, 0.94)),
            ("residual_stem", (0.50, 0.79)),
            ("residual_transform", (0.50, 0.64)),
            ("residual_projection", (0.50, 0.49)),
            ("residual_add", (0.50, 0.34)),
            ("residual_relu", (0.50, 0.19)),
            ("residual_head", (0.50, 0.04)),
        ]
        edges = [
            ("features", "residual_stem"),
            ("residual_stem", "residual_transform"),
            ("residual_transform", "residual_projection"),
            ("residual_projection", "residual_add"),
            ("residual_stem", "residual_add"),
            ("residual_add", "residual_relu"),
            ("residual_relu", "residual_head"),
        ]
        output_node_y = -0.11
    else:
        nodes = [("features", (0.5, 0.94))]
        hidden_layers = [
            layer for layer in model.layers
            if layer.name not in {"features", "count_output"}
        ]
        current_y = 0.76
        for layer in hidden_layers:
            nodes.append((layer.name, (0.5, current_y)))
            current_y -= 0.16
        edges = list(zip([name for name, _ in nodes[:-1]], [name for name, _ in nodes[1:]]))
        output_node_y = current_y

    nodes.append(("count_output", (0.5, output_node_y)))
    last_existing = [name for name, _ in nodes[:-1]][-1]
    edges.append((last_existing, "count_output"))
    positions = dict(nodes)

    fig, ax = plt.subplots(figsize=(8, max(5, len(nodes) * 0.9)))
    ax.set_xlim(0, 1)
    ax.set_ylim(min(position[1] for _, position in nodes) - 0.08, 1.02)
    ax.axis("off")
    for source, target in edges:
        x0, y0 = positions[source]
        x1, y1 = positions[target]
        ax.annotate(
            "",
            xy=(x1, y1 + 0.045),
            xytext=(x0, y0 - 0.045),
            arrowprops={"arrowstyle": "->", "lw": 1.2, "color": "#566573"},
        )

    for name, (x, y) in nodes:
        if name == "features":
            label = f"Input: {model.input_shape[-1]} features"
            params = 0
        else:
            layer = model.get_layer(name)
            label = f"{name}\n{type(layer).__name__} | output {tuple(layer.output.shape)[1:]}"
            params = layer.count_params()
            if isinstance(layer, layers.Dense):
                cfg = layer.get_config()
                label += f"\nunits={cfg['units']} | activation={cfg['activation']}"
            elif isinstance(layer, layers.Dropout):
                label += f"\nrate={layer.rate}"
            label += f"\nparameters={params:,}"
        ax.text(
            x, y, label, ha="center", va="center", fontsize=9,
            bbox={"boxstyle": "round,pad=0.45", "fc": "#eaf2f8", "ec": "#2874a6"},
        )
    ax.set_title(f"{title}\nTotal parameters: {model.count_params():,}")
    fig.tight_layout()
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    return output


def _model_size_kb(model: keras.Model) -> float:
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / "model.keras"
        model.save(path)
        return round(path.stat().st_size / 1024, 1)


def _latency_ms(model: keras.Model, sample: np.ndarray, repeats: int = 20) -> float:
    model.predict(sample[:1], verbose=0)
    start = time.perf_counter()
    for _ in range(repeats):
        model.predict(sample[:1], verbose=0)
    return round((time.perf_counter() - start) * 1000 / repeats, 2)


def train_experiments(
    data: ModelingData,
    log_experiment_fn: Any = None,
    models: dict[str, keras.Model] | None = None,
    max_epochs: int = 160,
) -> ExperimentState:
    """Train three architectures and select only by validation count-scale MAE."""
    keras.utils.set_random_seed(SEED)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    data_arrays = data.arrays
    input_dim = data_arrays["X_train"].shape[1]
    models = models or {
        name: builder(input_dim) for name, builder in MODEL_BUILDERS.items()
    }
    state = ExperimentState(data=data, results=pd.DataFrame())
    result_rows = []

    for index, (name, model) in enumerate(models.items()):
        keras.utils.set_random_seed(SEED + index)
        started = time.perf_counter()
        history = model.fit(
            data_arrays["X_train"],
            data_arrays["y_train"],
            validation_data=(data_arrays["X_val"], data_arrays["y_val"]),
            epochs=max_epochs,
            batch_size=128,
            shuffle=True,
            verbose=0,
            callbacks=[
                keras.callbacks.EarlyStopping(
                    monitor="val_loss", patience=14, min_delta=1e-4,
                    restore_best_weights=True,
                ),
                keras.callbacks.ReduceLROnPlateau(
                    monitor="val_loss", factor=0.5, patience=6,
                    min_lr=1e-5, verbose=0,
                ),
            ],
        )
        train_seconds = time.perf_counter() - started
        raw_predictions = _from_target(
            model.predict(data_arrays["X_val"], verbose=0).reshape(-1),
            data.preprocessing["target_transform"],
        )
        validation_metrics = _metrics(data_arrays["y_val_raw"], raw_predictions)
        validation_error = np.abs(data_arrays["y_val_raw"] - raw_predictions)
        latency = _latency_ms(model, data_arrays["X_val"])
        size_kb = _model_size_kb(model)
        row = {
            "experiment": name,
            "очакване": {
                "A — shallow/wide": "Очаквам силен нелинеен ориентир с умерен размер.",
                "B — deep/regularized": "Очаквам по-добро обобщаване при сложни взаимодействия, но по-бавно обучение.",
                "C — residual": "Очаквам skip връзката да запази полезните входни сигнали при по-дълбока трансформация.",
            }[name],
            "val_count_MAE": validation_metrics["MAE"],
            "val_count_RMSE": validation_metrics["RMSE"],
            "параметри": model.count_params(),
            "размер_KB": size_kb,
            "епохи": len(history.history["loss"]),
            "време_s": round(train_seconds, 1),
            "предсказание_ms": latency,
            "val_error_q90": float(np.quantile(validation_error, 0.90)),
        }
        result_rows.append(row)
        state.models[name] = model
        state.histories[name] = history
        state.validation_predictions[name] = raw_predictions

        if log_experiment_fn is not None:
            log_experiment_fn(
                name,
                name,
                row["очакване"],
                model,
                history,
                train_seconds,
                val_count_mae=round(validation_metrics["MAE"], 4),
                val_count_rmse=round(validation_metrics["RMSE"], 4),
                prediction_latency_ms=latency,
            )

        history_fig, history_ax = plt.subplots(figsize=(7, 4))
        history_ax.plot(history.history["loss"], label="train MAE (log target)")
        history_ax.plot(history.history["val_loss"], label="validation MAE (log target)")
        history_ax.set_title(f"Training history — {name}")
        history_ax.set_xlabel("Epoch")
        history_ax.set_ylabel("MAE on transformed target")
        history_ax.legend()
        history_fig.tight_layout()
        history_fig.savefig(ARTIFACT_DIR / f"history_{index + 1}.png", dpi=150)
        plt.show()
        plt.close(history_fig)
        make_model_diagram(model, f"architecture_{index + 1}.png", name)

    state.results = pd.DataFrame(result_rows).sort_values("val_count_MAE").reset_index(drop=True)
    state.selected_name = str(state.results.iloc[0]["experiment"])
    selected_errors = np.abs(
        data_arrays["y_val_raw"] - state.validation_predictions[state.selected_name]
    )
    state.validation_error_q90 = float(np.quantile(selected_errors, 0.90))
    print("Architecture comparison — validation metrics are in original rental counts:")
    display(state.results.drop(columns=["val_error_q90"]).round(3))
    print(f"Selected using validation MAE only: {state.selected_name}")
    return state


def plot_comparison(state: ExperimentState) -> Path:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    scatter = ax.scatter(
        state.results["параметри"],
        state.results["val_count_MAE"],
        c=state.results["предсказание_ms"],
        s=np.maximum(state.results["размер_KB"] * 4, 70),
        cmap="viridis",
        alpha=0.85,
        edgecolors="black",
    )
    for _, row in state.results.iterrows():
        ax.annotate(
            row["experiment"],
            (row["параметри"], row["val_count_MAE"]),
            xytext=(5, 5),
            textcoords="offset points",
        )
    ax.set_xlabel("Trainable parameters")
    ax.set_ylabel("Validation MAE (rental counts)")
    ax.set_title("Validation quality vs. model size (color = latency)")
    fig.colorbar(scatter, ax=ax, label="Prediction latency (ms)")
    fig.tight_layout()
    path = ARTIFACT_DIR / "architecture_comparison.png"
    fig.savefig(path, dpi=150)
    plt.show()
    plt.close(fig)
    return path


def refit_selected_model(state: ExperimentState) -> keras.Model:
    """Refit the validation-selected architecture on train+validation for its chosen epoch count."""
    if state.selected_name is None:
        raise RuntimeError("Run train_experiments before fitting the final model.")
    builder = MODEL_BUILDERS[state.selected_name]
    selected_history = state.histories[state.selected_name]
    best_epoch = int(np.argmin(selected_history.history["val_loss"]) + 1)
    model = builder(state.data["X_train"].shape[1])
    x_all = np.concatenate([state.data["X_train"], state.data["X_val"]], axis=0)
    y_all = np.concatenate([state.data["y_train"], state.data["y_val"]], axis=0)
    keras.utils.set_random_seed(SEED)
    model.fit(
        x_all,
        y_all,
        epochs=best_epoch,
        batch_size=128,
        shuffle=True,
        verbose=0,
    )
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_DIR / "casual_mlp.keras")
    state.final_model = model
    state.evaluation["final_fit_epochs"] = best_epoch
    state.data.preprocessing["model"] = {
        "architecture": state.selected_name,
        "parameter_count": int(model.count_params()),
        "fit_epochs": best_epoch,
    }
    state.data.preprocessing["uncertainty"] = {
        "method": "symmetric global 90th percentile absolute validation residual",
        "margin_rentals": state.validation_error_q90,
        "warning": "Empirical marginal validation error envelope; not a calibrated conditional prediction interval.",
    }
    print(f"Final architecture: {state.selected_name} | refit epochs: {best_epoch}")
    model.summary()
    return model


def save_final_diagrams(state: ExperimentState) -> tuple[Path, Path]:
    if state.final_model is None:
        raise RuntimeError("Fit the final model before generating final diagrams.")
    architecture_path = make_model_diagram(
        state.final_model, "final_architecture.png", "Selected final model"
    )
    data_flow_path = ARTIFACT_DIR / "data_flow.png"
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.axis("off")
    boxes = [
        (0.02, "Raw user input\n(date, hour, weather)"),
        (0.27, "preprocessing.json\nfeatures + train scaler"),
        (0.52, f"Selected MLP\n{state.final_model.count_params():,} parameters"),
        (0.77, "Expected casual rentals\n+ validation error guidance"),
    ]
    for x, label in boxes:
        ax.text(
            x, 0.5, label, ha="left", va="center", fontsize=10,
            bbox={"boxstyle": "round,pad=0.6", "fc": "#eaf2f8", "ec": "#2874a6"},
        )
    for start_x, end_x in ((0.19, 0.26), (0.44, 0.51), (0.68, 0.76)):
        ax.annotate("", xy=(end_x, 0.5), xytext=(start_x, 0.5),
                    arrowprops={"arrowstyle": "->", "lw": 1.5})
    ax.set_title("Product data path (preprocessing is applied outside the model)")
    fig.tight_layout()
    fig.savefig(data_flow_path, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    return architecture_path, data_flow_path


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


CUSTOM_SCENARIOS = [
    {
        "scenario": "Clear weekday lunch",
        "date": "2012-06-12", "hour": 13, "workingday": 1, "holiday": 0,
        "weathersit": 1, "temp": 0.68, "hum": 0.50, "windspeed": 0.12,
        "expected_before_prediction": 70,
    },
    {
        "scenario": "Warm clear Saturday afternoon",
        "date": "2012-07-14", "hour": 14, "workingday": 0, "holiday": 0,
        "weathersit": 1, "temp": 0.82, "hum": 0.48, "windspeed": 0.10,
        "expected_before_prediction": 120,
    },
    {
        "scenario": "Cool weekday commute hour",
        "date": "2012-10-16", "hour": 8, "workingday": 1, "holiday": 0,
        "weathersit": 2, "temp": 0.42, "hum": 0.62, "windspeed": 0.16,
        "expected_before_prediction": 25,
    },
    {
        "scenario": "Rainy weekend midday",
        "date": "2012-09-22", "hour": 12, "workingday": 0, "holiday": 0,
        "weathersit": 3, "temp": 0.58, "hum": 0.88, "windspeed": 0.24,
        "expected_before_prediction": 35,
    },
    {
        "scenario": "Cold wet late evening",
        "date": "2012-12-08", "hour": 21, "workingday": 0, "holiday": 0,
        "weathersit": 3, "temp": 0.20, "hum": 0.82, "windspeed": 0.20,
        "expected_before_prediction": 3,
    },
]


def _scenario_features(scenario: dict[str, Any], preprocessing: dict[str, Any]) -> np.ndarray:
    date = pd.Timestamp(scenario["date"])
    weekday = (date.dayofweek + 1) % 7
    hour = int(scenario["hour"])
    workingday = int(scenario["workingday"])
    temp = float(scenario["temp"])
    features = {
        "hr_sin": np.sin(2 * np.pi * hour / 24),
        "hr_cos": np.cos(2 * np.pi * hour / 24),
        "weekday_sin": np.sin(2 * np.pi * weekday / 7),
        "weekday_cos": np.cos(2 * np.pi * weekday / 7),
        "mnth_sin": np.sin(2 * np.pi * date.month / 12),
        "mnth_cos": np.cos(2 * np.pi * date.month / 12),
        "yr": float(date.year - 2011),
        "holiday": float(scenario["holiday"]),
        "workingday": float(workingday),
        "weathersit": float(scenario["weathersit"]),
        "temp": temp,
        "hum": float(scenario["hum"]),
        "windspeed": float(scenario["windspeed"]),
        "workingday_x_hr_sin": workingday * np.sin(2 * np.pi * hour / 24),
        "workingday_x_hr_cos": workingday * np.cos(2 * np.pi * hour / 24),
        "is_daylight_hr": float(7 <= hour <= 19),
        "is_afternoon_peak": float(12 <= hour <= 17),
        "temp_x_leisure_day": temp * (1.0 - workingday),
    }
    names = preprocessing["feature_names"]
    means = preprocessing["scaler"]["mean"]
    stds = preprocessing["scaler"]["std"]
    return np.asarray(
        [[(features[name] - means[name]) / stds[name] for name in names]],
        dtype=np.float32,
    )


def predict_with_validation_guidance(
    model: keras.Model, prepared_features: np.ndarray, preprocessing: dict[str, Any]
) -> dict[str, float]:
    """Model-side prediction contract; input features must already be prepared and scaled."""
    target_prediction = model.predict(
        np.asarray(prepared_features, dtype=np.float32), verbose=0
    ).reshape(-1)
    prediction = float(
        _from_target(target_prediction, preprocessing["target_transform"])[0]
    )
    margin = float(preprocessing["uncertainty"]["margin_rentals"])
    return {
        "predicted_casual_rentals": prediction,
        "validation_error_guidance_low": max(0.0, prediction - margin),
        "validation_error_guidance_high": prediction + margin,
    }


def predict_raw_input(
    raw_input: dict[str, Any],
    model: keras.Model,
    preprocessing: dict[str, Any],
) -> dict[str, Any]:
    """Prepare a user-facing input with exported metadata and return a count prediction."""
    required = {
        "date", "hour", "holiday", "workingday", "weathersit",
        "temp_c", "hum_pct", "windspeed_kmh",
    }
    missing = required.difference(raw_input)
    if missing:
        raise ValueError(f"Missing raw input fields: {sorted(missing)}")

    date = pd.to_datetime(raw_input["date"], errors="raise")
    if pd.isna(date):
        raise ValueError("date must be a valid calendar date.")

    def finite_number(field: str) -> float:
        try:
            value = float(raw_input[field])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{field} must be a finite number.") from exc
        if not np.isfinite(value):
            raise ValueError(f"{field} must be a finite number.")
        return value

    def bounded_integer(field: str, minimum: int, maximum: int) -> int:
        value = finite_number(field)
        if not value.is_integer() or not minimum <= value <= maximum:
            raise ValueError(f"{field} must be an integer from {minimum} to {maximum}.")
        return int(value)

    hour = bounded_integer("hour", 0, 23)
    holiday = bounded_integer("holiday", 0, 1)
    workingday = bounded_integer("workingday", 0, 1)
    weathersit = bounded_integer("weathersit", 1, 4)
    temp_c = finite_number("temp_c")
    hum_pct = finite_number("hum_pct")
    windspeed_kmh = finite_number("windspeed_kmh")
    if not 0 <= hum_pct <= 100:
        raise ValueError("hum_pct must be between 0 and 100.")
    if windspeed_kmh < 0:
        raise ValueError("windspeed_kmh must be non-negative.")

    formulas = preprocessing["weather_norm_formulas"]

    def weather_value(name: str, value: float) -> float:
        formula = formulas[name]
        scale = float(formula["scale"])
        if scale == 0:
            raise ValueError(f"Invalid zero weather scaling factor for {name}.")
        return (value - float(formula["offset"])) / scale

    periods = preprocessing["cyclical_periods"]
    weekday = (date.dayofweek + 1) % 7
    year_base = (
        pd.Timestamp(preprocessing["split_boundaries"]["train_end"]).year
        - int(preprocessing["train_raw_ranges"]["yr"]["max"])
    )
    temp = weather_value("temp", temp_c)
    humidity = weather_value("hum", hum_pct)
    windspeed = weather_value("windspeed", windspeed_kmh)
    hr_sin = float(np.sin(2 * np.pi * hour / float(periods["hr"])))
    hr_cos = float(np.cos(2 * np.pi * hour / float(periods["hr"])))
    feature_values = {
        "hr_sin": hr_sin,
        "hr_cos": hr_cos,
        "weekday_sin": float(np.sin(2 * np.pi * weekday / float(periods["weekday"]))),
        "weekday_cos": float(np.cos(2 * np.pi * weekday / float(periods["weekday"]))),
        "mnth_sin": float(np.sin(2 * np.pi * date.month / float(periods["mnth"]))),
        "mnth_cos": float(np.cos(2 * np.pi * date.month / float(periods["mnth"]))),
        "yr": float(date.year - year_base),
        "holiday": float(holiday),
        "workingday": float(workingday),
        "weathersit": float(weathersit),
        "temp": temp,
        "hum": humidity,
        "windspeed": windspeed,
        "workingday_x_hr_sin": workingday * hr_sin,
        "workingday_x_hr_cos": workingday * hr_cos,
        "is_daylight_hr": float(7 <= hour <= 19),
        "is_afternoon_peak": float(12 <= hour <= 17),
        "temp_x_leisure_day": temp * (1.0 - workingday),
    }

    feature_names = preprocessing["feature_names"]
    unavailable = set(feature_names).difference(feature_values)
    if unavailable:
        raise ValueError(f"Unsupported features in preprocessing metadata: {sorted(unavailable)}")
    means = preprocessing["scaler"]["mean"]
    stds = preprocessing["scaler"]["std"]
    scaled = []
    for name in feature_names:
        mean = float(means[name])
        std = float(stds[name])
        if not np.isfinite(mean) or not np.isfinite(std) or std <= 0:
            raise ValueError(f"Invalid scaler parameters for feature {name}.")
        scaled.append((feature_values[name] - mean) / std)

    target_value = float(model.predict(np.asarray([scaled], dtype=np.float32), verbose=0)[0, 0])
    prediction = float(_from_target(np.asarray([target_value]), preprocessing["target_transform"])[0])
    raw_values = {
        "yr": float(date.year - year_base),
        "mnth": float(date.month),
        "hr": float(hour),
        "weekday": float(weekday),
        "holiday": float(holiday),
        "workingday": float(workingday),
        "weathersit": float(weathersit),
        "temp": temp,
        "hum": humidity,
        "windspeed": windspeed,
    }
    warnings = []
    for name, value in raw_values.items():
        bounds = preprocessing["train_raw_ranges"][name]
        if value < float(bounds["min"]) or value > float(bounds["max"]):
            warnings.append(f"{name} is outside the training range; this prediction extrapolates.")

    result: dict[str, Any] = {
        "predicted_casual_rentals": prediction,
        "warnings": warnings,
    }
    uncertainty = preprocessing.get("uncertainty")
    if uncertainty is not None:
        margin = float(uncertainty["margin_rentals"])
        if not np.isfinite(margin) or margin < 0:
            raise ValueError("Invalid validation uncertainty margin in preprocessing metadata.")
        result.update(
            {
                "validation_error_guidance_low": max(0.0, prediction - margin),
                "validation_error_guidance_high": prediction + margin,
                "uncertainty_warning": uncertainty["warning"],
            }
        )
    return result


def show_custom_scenarios(state: ExperimentState) -> pd.DataFrame:
    if state.final_model is None:
        raise RuntimeError("Fit the final model before scoring custom scenarios.")
    rows = []
    for scenario in CUSTOM_SCENARIOS:
        # The team's rough expectation is recorded before the model prediction is computed.
        expected = int(scenario["expected_before_prediction"])
        model_input = _scenario_features(scenario, state.data.preprocessing)
        prediction = predict_with_validation_guidance(
            state.final_model, model_input, state.data.preprocessing
        )
        rows.append(
            {
                "scenario": scenario["scenario"],
                "team_expectation_before_prediction": expected,
                **prediction,
            }
        )
    result = pd.DataFrame(rows)
    display(result.round(1))
    print(
        "Scenario expectations are illustrative team estimates, not ground-truth labels. "
        "The validation-derived global error envelope is not a calibrated scenario-specific interval."
    )
    return result


def print_modeling_notes(state: ExperimentState) -> None:
    print(
        "Architecture comparison: selection is by validation MAE in rental counts; "
        "size and latency are practical tie-breakers."
    )
    print(
        "Research reference: Fanaee-T, H. & Gama, J. (2014), "
        "“Event labeling combining ensemble detectors and background knowledge,” "
        "Progress in Artificial Intelligence, 2(2–3), 113–127. "
        "That work concerns event labeling/detection; it is not a direct benchmark "
        "for this casual-rental regression target."
    )
    print(
        "Limitations: only two years of one city's data; predictions use measured "
        "weather in the dataset rather than potentially erroneous future forecasts; "
        "the validation residual envelope is global and not conditionally calibrated."
    )
