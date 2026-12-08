"""Keras model architectures and architecture diagrams."""
from __future__ import annotations

from pathlib import Path

import keras
import matplotlib.pyplot as plt
import numpy as np
from keras import layers

from .config import ARTIFACT_DIR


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
