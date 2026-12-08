import os
from pathlib import Path
from flask import Flask
from routes import main_bp, api_bp, init_artifacts

BASE_DIR = Path(__file__).resolve().parent


def create_app():
    app = Flask(
        __name__,
        template_folder=str(BASE_DIR / "templates"),
        static_folder=str(BASE_DIR / "static"),
    )
    app.config["JSON_AS_ASCII"] = False

    model_candidates = [
        os.getenv("MODEL_PATH", ""),
        str(BASE_DIR / "models" / "casual_mlp.keras"),
        str(BASE_DIR / "bike_casual_demand" / "model.keras"),
        str(BASE_DIR / "model.keras"),
    ]
    prep_candidates = [
        os.getenv("PREPROCESSING_PATH", ""),
        str(BASE_DIR / "bike_casual_demand" / "web" / "preprocessing.json"),
        str(BASE_DIR / "preprocessing.json"),
        str(BASE_DIR / "modeling_data.npz"),
    ]

    model_path = next((p for p in model_candidates if p and os.path.exists(p)), model_candidates[1])
    prep_path = next((p for p in prep_candidates if p and os.path.exists(p)), prep_candidates[1])

    init_artifacts(model_path=model_path, prep_path=prep_path)

    app.register_blueprint(main_bp)
    app.register_blueprint(api_bp, url_prefix="/api")
    return app


app = create_app()

if __name__ == "__main__":
    app.run( debug=True)