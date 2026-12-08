# Casual Bike Demand Forecasting

An end-to-end machine learning project that forecasts the number of casual bike-share rentals for each hour of the day. A Flask application turns a date and weather conditions into an hourly demand curve and a suggested four-hour promotion window for a marketing team.

The model uses the [UCI Bike Sharing Dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset), based on Washington, D.C.'s Capital Bikeshare system. The target is **casual rentals**, rather than total rentals.

## What the application does

- Predicts casual rentals for each of 24 hours, along with a daily total and peak hour.
- Suggests the four consecutive hours with the highest predicted demand.
- Accepts a date, holiday status, temperature, humidity, wind speed and weather category.
- Displays warnings and a validation-derived error guide alongside the forecast.
- Reports when the trained model or its preprocessing is unavailable; the interface does not present the API's heuristic fallback as a model prediction.

The interface is in Bulgarian. Predictions use one set of weather conditions for the whole day, so the hourly curve reflects changes in calendar and hour features rather than an hourly weather forecast.

## Results

The saved evaluation uses the held-out November–December 2012 test period. Errors are in **rentals per hour**, after converting predictions back to the original count scale.

| Method | Test MAE | Test RMSE |
| --- | ---: | ---: |
| Training mean for the same hour and working-day status | 18.59 | 30.50 |
| Selected shallow/wide MLP | 8.43 | 16.94 |

The recorded test MAE is approximately **2.21 times lower** than the baseline, meeting the project's criterion of at least a twofold reduction for this held-out period. These figures describe the saved experiment, not a guarantee of future performance. See [test metrics](modeling_artifacts/test_metrics.csv) and the [architecture comparison](modeling_artifacts/architecture_results.csv) for the recorded results.

## How it works

```text
Date + holiday + weather
        ↓
Calendar and weather features → training-fitted standardization
        ↓
18-feature Keras MLP → inverse log1p transform → hourly rental counts
        ↓
Flask API → daily chart, summary and promotion window
```

The preparation pipeline builds cyclical calendar features, weather features and interactions. The target is transformed with `log1p`; predictions are inverted with `expm1` and constrained to non-negative counts. Three MLP architectures were compared using validation data. The selected shallow/wide network has Dense layers of 128 and 64 units and 10,753 parameters. The selected architecture was then refit as described in the modeling notebook.

The evaluation uses chronological splits: training through August 2012, validation in September–October 2012, and testing in November–December 2012. The baseline uses training-set means grouped by hour and working-day status.

![Comparison of model architectures](modeling_artifacts/architecture_comparison.png)

## Getting started

### Requirements

- Python 3.12 and pip.
- The saved model and matching preprocessing metadata included in the repository.
- A platform on which the TensorFlow version listed in `requirements.txt` is available.

From the project directory, create an environment and install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS or Linux, activate the environment with `source .venv/bin/activate` instead. Start the application:

```bash
python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000). To check the artifacts, visit [http://127.0.0.1:5000/api/health](http://127.0.0.1:5000/api/health); both `model_loaded` and `preprocessing_loaded` should be `true`.

By default, the application looks for `models/casual_mlp.keras` and `bike_casual_demand/web/preprocessing.json`. `MODEL_PATH` and `PREPROCESSING_PATH` can point to alternative matching artifacts. The app validates the expected feature order, scaler values and model input/output shapes. Keep a model and its corresponding preprocessing metadata together.

The built-in Flask server is intended for local development. For a temporary public demonstration, an authenticated ngrok installation can forward the local port with `ngrok http 5000`; keep the app and tunnel running. Use a production WSGI server and appropriate hosting controls for a persistent deployment.

## API

### `GET /api/health`

Returns model and preprocessing load status and any artifact-loading error.

### `POST /api/predict`

Send JSON with a date, temperature in °C, humidity in percent, wind speed in km/h, weather category from **1 to 4**, and a Boolean `holiday`. The user must determine holiday status for the applicable Washington, D.C. calendar; the app derives working-day status from the date and holiday flag unless a Boolean `workingday` is explicitly supplied.

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"date":"2012-11-10","temp":18,"hum":55,"windspeed":10,"weathersit":2,"holiday":false}'
```

The response includes `hourly`, `total`, `peak_hour`, `peak_value`, `warnings`, `margin_rentals`, `source` and `latency_ms`. Check `source`: `mlp_model` identifies a model prediction; `fallback_heuristic` identifies a fallback estimate. The response's `confidence` field is a heuristic score, **not statistical confidence**. The UI does not use it as model confidence.

## Notebooks and project structure

| Path | Purpose |
| --- | --- |
| `data_preparation.ipynb` | Data exploration, chronological split, feature preparation and prepared-data export. |
| `kazus_3_bike_casual_demand.ipynb` | Modeling experiments, selection and evaluation. |
| `bike_modeling/` | Focused modules for prepared data, architectures, training, evaluation and inference. |
| `bike_casual_modeling.py` | Compatibility exports used by the modeling notebook. |
| `app.py`, `routes.py` | Flask application, artifact loading, preprocessing and API endpoints. |
| `templates/`, `static/` | Web interface and client-side behavior. |
| `models/`, `bike_casual_demand/` | Keras model and exported model/preprocessing artifacts. |
| `modeling_artifacts/` | Saved experiment tables, evaluation plots and architecture diagrams. |
| `tests/` | API and interface-connection checks. |
| `docs/` | Project documentation and presentation. |

To reproduce the notebook workflow, run `data_preparation.ipynb` through its export cell first, then run the modeling notebook in order. The generated `modeling_data.npz` handoff is ignored by Git. Retraining can produce different metrics and artifacts.

## Tests

With the dependencies installed, run:

```bash
python -m unittest discover -s tests -v
```

The tests cover model and preprocessing availability, API input handling, fallback identification, the UI connection contract, and comparison of API output with direct model inference.

## Limitations

- The historical dataset covers 2011–2012 in Washington, D.C.; other places, years, events and changes in ridership may behave differently.
- Training weather values are observations, while real-world use depends on weather forecasts, which can introduce additional error.
- Holiday status is supplied by the user. An incorrect flag changes the model inputs.
- `margin_rentals` is the global 90th percentile of absolute validation residuals. It is an empirical guide, not a calibrated prediction interval for a specific hour or scenario.
- The recommendation ranks predicted demand; it does not estimate promotion costs, incremental impact or profit.

## License and data

Project code is available under the [MIT License](LICENSE). The Bike Sharing Dataset is distributed separately by [UCI](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset); consult its dataset page for attribution and licensing details.
