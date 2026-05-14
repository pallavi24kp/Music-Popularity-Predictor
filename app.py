# app.py
# Flask REST API for the Music Popularity Predictor.
# Loads trained models, serves the frontend, and handles prediction requests.

import os
import pickle
import numpy as np
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# ── Load saved model artifacts ────────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))

def _load(name):
    """Load a .pkl file from the project directory."""
    path = os.path.join(BASE, name)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Required artifact '{name}' not found. "
            "Run `python train_model.py` first."
        )
    with open(path, "rb") as f:
        return pickle.load(f)

try:
    dt_model        = _load("dt_model.pkl")
    gb_model        = _load("gb_model.pkl")
    xgb_model       = _load("xgb_model.pkl")
    meta_model      = _load("meta_model.pkl")
    scaler          = _load("scaler.pkl")
    label_encoders  = _load("label_encoders.pkl")
    feature_columns = _load("feature_columns.pkl")
    model_metrics   = _load("model_metrics.pkl")
    genre_means     = _load("genre_means.pkl")
    global_mean     = _load("global_mean.pkl")
    print("[API] All artifacts loaded successfully.")
except FileNotFoundError as e:
    print(f"[API] WARNING: {e}")
    dt_model = gb_model = xgb_model = meta_model = scaler = None
    label_encoders = {}
    feature_columns = []
    model_metrics = {}
    genre_means = {}
    global_mean = 50.0


# Default feature order (used as fallback if feature_columns.pkl is missing)
DEFAULT_COLUMNS = [
    "genre", "acousticness", "danceability", "duration_ms",
    "energy", "instrumentalness", "key", "liveness",
    "loudness", "mode", "speechiness", "tempo",
    "time_signature", "valence"
]

# Mappings from human-readable strings to the integer codes used during training
KEY_MAP = {
    "C": 0, "C#": 1, "D": 2, "D#": 3,
    "E": 4, "F": 5, "F#": 6, "G": 7,
    "G#": 8, "A": 9, "A#": 10, "B": 11
}
MODE_MAP = {"Minor": 0, "Major": 1}
TIME_SIG_MAP = {"0/4": 0, "1/4": 1, "3/4": 3, "4/4": 4, "5/4": 5}


# ── Helper functions ──────────────────────────────────────────────────────────

def build_feature_vector(data: dict) -> np.ndarray:
    """
    Convert raw input features into a scaled numpy array ready for prediction.
    Applies the same feature engineering used during training.
    """
    processed = dict(data)

    # Convert string values to integers
    if isinstance(processed.get("key"), str):
        processed["key"] = KEY_MAP.get(processed["key"], 0)
    if isinstance(processed.get("mode"), str):
        processed["mode"] = MODE_MAP.get(processed["mode"], 1)
    if isinstance(processed.get("time_signature"), str):
        processed["time_signature"] = TIME_SIG_MAP.get(processed["time_signature"], 4)

    # Replace genre string with its target-encoded popularity value
    genre_str = processed.get("genre", "")
    processed["genre"] = genre_means.get(genre_str, global_mean)

    # Compute interaction features (must match preprocessing.py exactly)
    energy       = float(processed.get("energy",        0))
    danceability = float(processed.get("danceability",  0))
    valence      = float(processed.get("valence",       0))
    acousticness = float(processed.get("acousticness",  0))
    speechiness  = float(processed.get("speechiness",   0))
    liveness     = float(processed.get("liveness",      0))
    loudness     = float(processed.get("loudness",      -60))
    duration_ms  = float(processed.get("duration_ms",   210000))
    tempo        = float(processed.get("tempo",         120))

    processed["energy_dance"]    = energy * danceability
    processed["energy_valence"]  = energy * valence
    processed["dance_valence"]   = danceability * valence
    processed["acoustic_energy"] = acousticness * energy
    processed["speech_live"]     = speechiness * liveness
    processed["tempo_energy"]    = tempo * energy
    processed["tempo_dance"]     = tempo * danceability
    processed["log_duration"]    = np.log1p(duration_ms)
    processed["loudness_norm"]   = (loudness - (-60)) / (3.855 - (-60))

    # Build the feature row in the correct column order
    cols = feature_columns if feature_columns else DEFAULT_COLUMNS
    row = []
    for col in cols:
        val = processed.get(col, 0)
        if col in label_encoders and isinstance(val, str):
            le = label_encoders[col]
            try:
                val = int(le.transform([val])[0])
            except ValueError:
                val = 0
        row.append(float(val))

    vec = np.array(row).reshape(1, -1)
    return scaler.transform(vec)


def clamp_score(val: float) -> float:
    """Round and clamp a popularity score to the range [0, 100]."""
    return round(float(np.clip(val, 0, 100)), 2)


# ── API Routes ────────────────────────────────────────────────────────────────

@app.route("/api/health", methods=["GET"])
def health():
    """Check if the API is running and models are loaded."""
    return jsonify({"status": "ok", "models_loaded": dt_model is not None})


@app.route("/api/metrics", methods=["GET"])
def metrics():
    """Return R², MAE, and RMSE for all trained models."""
    if not model_metrics:
        return jsonify({"error": "Models not trained yet. Run train_model.py."}), 503
    return jsonify(model_metrics)


@app.route("/api/predict", methods=["POST"])
def predict():
    """
    Predict song popularity from audio features.

    Expected JSON body (all fields optional):
    {
        "genre": "Pop",           # string
        "acousticness": 0.1,
        "danceability": 0.75,
        "duration_ms": 210000,
        "energy": 0.68,
        "instrumentalness": 0.05,
        "key": "C#",              # string
        "liveness": 0.22,
        "loudness": -6.5,
        "mode": "Major",          # string
        "speechiness": 0.08,
        "tempo": 120.0,
        "time_signature": "4/4",  # string
        "valence": 0.45
    }
    """
    if dt_model is None:
        return jsonify({"error": "Models not loaded. Run train_model.py first."}), 503

    data = request.get_json(force=True, silent=True)
    if not data:
        return jsonify({"error": "Invalid JSON body."}), 400

    try:
        X = build_feature_vector(data)
    except Exception as e:
        return jsonify({"error": f"Feature extraction failed: {e}"}), 422

    dt_score  = clamp_score(dt_model.predict(X)[0])
    gb_score  = clamp_score(gb_model.predict(X)[0])
    xgb_score = clamp_score(xgb_model.predict(X)[0])

    # Combine base model scores using the stacking meta-learner
    meta_input = np.array([[dt_score, gb_score, xgb_score]])
    ensemble   = clamp_score(meta_model.predict(meta_input)[0])

    return jsonify({
        "predictions": {
            "Decision Tree":     dt_score,
            "Gradient Boosting": gb_score,
            "XGBoost":           xgb_score,
            "Ensemble Average":  ensemble,
        },
        "input_features": data,
    })


# ── Serve the frontend ───────────────────────────────────────────────────────
FRONTEND_DIR = os.path.join(BASE, "frontend")

@app.route("/")
def index():
    """Serve the main frontend page."""
    return send_from_directory(FRONTEND_DIR, "index.html")


# ── Run the server ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=5000)
