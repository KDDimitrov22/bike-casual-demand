"""Compatibility exports for the modeling notebook.

Implementation is split across the ``bike_modeling`` package.
"""

from bike_modeling import (
    ARTIFACT_DIR, CUSTOM_SCENARIOS, MODEL_BUILDERS, MODEL_DIR, SEED,
    ExperimentState, ModelingData, build_model_a, build_model_b, build_model_c,
    evaluate_final_model, load_prepared_data, make_model_diagram, naive_baseline,
    plot_comparison, plot_error_slices, plot_two_test_weeks,
    predict_raw_input, predict_with_validation_guidance, print_modeling_notes,
    refit_selected_model, run_calendar_hypothesis, save_final_diagrams,
    show_custom_scenarios, show_largest_errors, train_experiments,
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
