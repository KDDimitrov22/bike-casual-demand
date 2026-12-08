"""Scenario construction and user-facing model inference helpers."""
from __future__ import annotations

from typing import Any

import keras
import numpy as np
import pandas as pd
from IPython.display import display

from .data import _from_target
from .training import ExperimentState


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
