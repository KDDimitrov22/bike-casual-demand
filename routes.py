import datetime as dt
import json
import math
import os
import time
import numpy as np
from flask import Blueprint, jsonify, render_template, request

os.environ.setdefault("KERAS_BACKEND", "tensorflow")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

try:
    import keras
except Exception:
    keras = None

main_bp = Blueprint("main", __name__)
api_bp = Blueprint("api", __name__)

_ARTIFACTS = {
    "model": None,
    "prep": None,
    "model_loaded": False,
}

US_FIXED_HOLIDAYS = {(1, 1), (7, 4), (11, 11), (12, 25)}

DEFAULT_FEATURE_NAMES = [
    "hr_sin", "hr_cos",
    "weekday_sin", "weekday_cos",
    "mnth_sin", "mnth_cos",
    "yr", "holiday", "workingday",
    "weathersit", "temp", "hum", "windspeed",
    "workingday_x_hr_sin", "workingday_x_hr_cos",
    "is_daylight_hr", "is_afternoon_peak", "temp_x_leisure_day",
]


def _load_prep(prep_path):
    if not prep_path or not os.path.exists(prep_path):
        return None
    if prep_path.endswith(".npz"):
        with np.load(prep_path, allow_pickle=False) as archive:
            if "preprocessing_json" in archive.files:
                return json.loads(str(archive["preprocessing_json"].item()))
        return None
    with open(prep_path, "r", encoding="utf-8") as f:
        return json.load(f)


def init_artifacts(model_path="models/casual_mlp.keras", prep_path="preprocessing.json"):
    _ARTIFACTS["prep"] = _load_prep(prep_path)
    if keras is not None and model_path and os.path.exists(model_path):
        _ARTIFACTS["model"] = keras.models.load_model(model_path, compile=False)
        _ARTIFACTS["model_loaded"] = True
    else:
        _ARTIFACTS["model"] = None
        _ARTIFACTS["model_loaded"] = False


def _parse_calendar(date_str, holiday_flag=None, workingday_flag=None):
    parsed = dt.date.fromisoformat(date_str)
    uci_weekday = (parsed.weekday() + 1) % 7
    mnth = parsed.month
    yr = float(parsed.year - 2011)
    if holiday_flag is None:
        holiday = 1.0 if (mnth, parsed.day) in US_FIXED_HOLIDAYS else 0.0
    else:
        holiday = 1.0 if bool(holiday_flag) else 0.0
    if workingday_flag is None:
        is_weekend = parsed.weekday() >= 5
        workingday = 0.0 if (is_weekend or holiday == 1.0) else 1.0
    else:
        workingday = 1.0 if bool(workingday_flag) else 0.0
    return {
        "yr": yr,
        "mnth": mnth,
        "weekday": uci_weekday,
        "holiday": holiday,
        "workingday": workingday,
    }


def _validate_and_normalize(temp_c, hum_pct, wind_kmh, weathersit, prep):
    if not (0.0 <= hum_pct <= 100.0):
        raise ValueError("Влажността трябва да е между 0% и 100%.")
    if not (-40.0 <= temp_c <= 55.0):
        raise ValueError("Температурата е извън физически допустимия диапазон (-40°C до 55°C).")
    if not (0.0 <= wind_kmh <= 150.0):
        raise ValueError("Скоростта на вятъра трябва да е между 0 и 150 km/h.")
    if weathersit not in (1, 2, 3, 4):
        raise ValueError("Типът време (weathersit) трябва да е цяло число от 1 до 4.")

    warnings = []
    if temp_c < -8.0 or temp_c > 39.0:
        warnings.append("Температурата е извън историческия обучаващ обхват (-8°C до 39°C).")
    if wind_kmh > 67.0:
        warnings.append("Скоростта на вятъра надвишава максимума в обучаващите данни (67 km/h).")

    formulas = (prep or {}).get("weather_norm_formulas", {})
    t_cfg = formulas.get("temp", {"offset": -8.0, "scale": 47.0})
    h_cfg = formulas.get("hum", {"offset": 0.0, "scale": 100.0})
    w_cfg = formulas.get("windspeed", {"offset": 0.0, "scale": 67.0})

    temp_norm = (temp_c - float(t_cfg["offset"])) / float(t_cfg["scale"])
    hum_norm = (hum_pct - float(h_cfg["offset"])) / float(h_cfg["scale"])
    wind_norm = (wind_kmh - float(w_cfg["offset"])) / float(w_cfg["scale"])

    return temp_norm, hum_norm, wind_norm, warnings


def _build_batch_matrix(cal, temp_norm, hum_norm, wind_norm, weathersit, prep):
    feature_names = (prep or {}).get("feature_names", DEFAULT_FEATURE_NAMES)
    periods = (prep or {}).get("cyclical_periods", {"hr": 24, "weekday": 7, "mnth": 12})
    scaler = (prep or {}).get("scaler", {})
    means = scaler.get("mean", {})
    stds = scaler.get("std", {})

    wd_angle = 2.0 * math.pi * cal["weekday"] / float(periods.get("weekday", 7))
    mn_angle = 2.0 * math.pi * cal["mnth"] / float(periods.get("mnth", 12))
    wd_sin, wd_cos = math.sin(wd_angle), math.cos(wd_angle)
    mn_sin, mn_cos = math.sin(mn_angle), math.cos(mn_angle)

    rows = []
    for hr in range(24):
        hr_angle = 2.0 * math.pi * hr / float(periods.get("hr", 24))
        hr_sin, hr_cos = math.sin(hr_angle), math.cos(hr_angle)
        wday = cal["workingday"]

        feat_map = {
            "hr_sin": hr_sin,
            "hr_cos": hr_cos,
            "weekday_sin": wd_sin,
            "weekday_cos": wd_cos,
            "mnth_sin": mn_sin,
            "mnth_cos": mn_cos,
            "yr": cal["yr"],
            "holiday": cal["holiday"],
            "workingday": wday,
            "weathersit": float(weathersit),
            "temp": temp_norm,
            "hum": hum_norm,
            "windspeed": wind_norm,
            "workingday_x_hr_sin": wday * hr_sin,
            "workingday_x_hr_cos": wday * hr_cos,
            "is_daylight_hr": 1.0 if 7 <= hr <= 19 else 0.0,
            "is_afternoon_peak": 1.0 if 12 <= hr <= 17 else 0.0,
            "temp_x_leisure_day": temp_norm * (1.0 - wday),
        }

        row = []
        for col in feature_names:
            val = float(feat_map.get(col, 0.0))
            if col in means and col in stds and float(stds[col]) != 0.0:
                val = (val - float(means[col])) / float(stds[col])
            row.append(val)
        rows.append(row)

    return np.asarray(rows, dtype=np.float32)


def _heuristic_hourly(cal, temp_c, hum_pct, wind_kmh, weathersit):
    is_leisure = cal["workingday"] == 0.0
    wx_mult = {1: 1.0, 2: 0.75, 3: 0.3, 4: 0.1}[weathersit]
    out = []
    for hr in range(24):
        profile = (
            math.exp(-((hr - 14) ** 2) / 22.0)
            if is_leisure
            else 0.45 * math.exp(-((hr - 17) ** 2) / 10.0) + 0.2 * math.exp(-((hr - 12) ** 2) / 8.0)
        )
        base = 95.0 if is_leisure else 55.0
        temp_factor = max(0.0, 1.0 - ((temp_c - 24.0) / 20.0) ** 2)
        val = profile * base * temp_factor * wx_mult * (1.0 - hum_pct / 260.0) * (1.0 - wind_kmh / 120.0)
        out.append(max(0, int(round(val))))
    return out


@main_bp.route("/")
def index():
    return render_template("index.html")


@api_bp.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "model_loaded": _ARTIFACTS["model_loaded"],
        "preprocessing_loaded": _ARTIFACTS["prep"] is not None,
    })


@api_bp.route("/predict", methods=["POST"])
def predict():
    t0 = time.perf_counter()
    payload = request.get_json(silent=True) or {}

    try:
        date_str = str(payload.get("date", "2012-11-10"))
        temp_c = float(payload.get("temp", 18.0))
        hum_pct = float(payload.get("hum", 55.0))
        wind_kmh = float(payload.get("windspeed", payload.get("wind", 10.0)))
        weathersit = int(payload.get("weathersit", 1))
        holiday_flag = payload.get("holiday", None)
        workingday_flag = payload.get("workingday", None)

        cal = _parse_calendar(date_str, holiday_flag=holiday_flag, workingday_flag=workingday_flag)
        prep = _ARTIFACTS["prep"]
        temp_norm, hum_norm, wind_norm, warnings = _validate_and_normalize(
            temp_c, hum_pct, wind_kmh, weathersit, prep
        )
    except (ValueError, TypeError) as exc:
        return jsonify({"error": str(exc)}), 400

    model = _ARTIFACTS["model"]
    if _ARTIFACTS["model_loaded"] and model is not None:
        x_batch = _build_batch_matrix(cal, temp_norm, hum_norm, wind_norm, weathersit, prep)
        raw_preds = model.predict(x_batch, verbose=0).reshape(-1)
        use_log = (prep or {}).get("target_transform", "log1p_expm1") == "log1p_expm1"
        if use_log:
            values = np.maximum(0.0, np.expm1(np.maximum(raw_preds, 0.0)))
        else:
            values = np.maximum(0.0, raw_preds)
        hourly = [int(round(float(v))) for v in values]
        source = "mlp_model"
    else:
        hourly = _heuristic_hourly(cal, temp_c, hum_pct, wind_kmh, weathersit)
        source = "fallback_heuristic"

    margin = float((((prep or {}).get("uncertainty") or {}).get("margin_rentals")) or 0.0)
    confidence = max(
        30,
        int(round(90 - abs(temp_c - 18.0) * 0.9 - (weathersit - 1) * 6 - (25 if warnings else 0))),
    )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return jsonify({
        "date": date_str,
        "workingday": int(cal["workingday"]),
        "holiday": int(cal["holiday"]),
        "hourly": hourly,
        "total": int(sum(hourly)),
        "peak_hour": int(np.argmax(hourly)),
        "peak_value": int(max(hourly)),
        "margin_rentals": margin,
        "confidence": confidence,
        "warnings": warnings,
        "source": source,
        "latency_ms": latency_ms,
    })