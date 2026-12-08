"""Architecture experiments, selection, refitting, and model diagrams."""
from __future__ import annotations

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

from .architectures import MODEL_BUILDERS, make_model_diagram
from .config import ARTIFACT_DIR, MODEL_DIR, SEED
from .data import ModelingData, _from_target, _metrics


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
