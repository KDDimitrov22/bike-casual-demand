"""Bike casual demand modeling, evaluation, and inference."""

from .architectures import (
    MODEL_BUILDERS,
    build_model_a,
    build_model_b,
    build_model_c,
    make_model_diagram,
)
from .config import ARTIFACT_DIR, MODEL_DIR, SEED
from .data import ModelingData, load_prepared_data, naive_baseline
from .evaluation import (
    evaluate_final_model, plot_error_slices, plot_two_test_weeks,
    run_calendar_hypothesis, show_largest_errors,
)
from .inference import (
    CUSTOM_SCENARIOS, predict_raw_input, predict_with_validation_guidance,
    print_modeling_notes, show_custom_scenarios,
)
from .training import (
    ExperimentState, plot_comparison, refit_selected_model,
    save_final_diagrams, train_experiments,
)

__all__ = [
    "ARTIFACT_DIR",
    "MODEL_DIR",
    "SEED",
    "ModelingData",
    "ExperimentState",
    "load_prepared_data",
    "naive_baseline",
    "MODEL_BUILDERS",
    "build_model_a",
    "build_model_b",
    "build_model_c",
    "make_model_diagram",
    "train_experiments",
    "plot_comparison",
    "refit_selected_model",
    "save_final_diagrams",
    "evaluate_final_model",
    "plot_two_test_weeks",
    "plot_error_slices",
    "show_largest_errors",
    "run_calendar_hypothesis",
    "CUSTOM_SCENARIOS",
    "predict_with_validation_guidance",
    "predict_raw_input",
    "show_custom_scenarios",
    "print_modeling_notes",
]
