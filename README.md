# 🎵 AudioPredict – Music Popularity Predictor

A full-stack machine learning web app that predicts the **Spotify popularity score (0–100)** of a song based on its audio features. It uses a stacking ensemble of three ML models trained on 232,000+ Spotify tracks.

---

## 📥 Inputs

These are the audio features you provide to get a prediction:

| Feature | Type | Range | Description |
|---|---|---|---|
| **Genre** | Dropdown | 20 genres | e.g. Pop, Rock, Hip-Hop, Jazz |
| **Key** | Dropdown | C, C#, D … B | Musical key of the track |
| **Mode** | Dropdown | Major / Minor | Tonality of the track |
| **Time Signature** | Dropdown | 3/4, 4/4, 5/4… | Beats per bar |
| **Danceability** | Slider | 0.0 – 1.0 | How suitable for dancing |
| **Energy** | Slider | 0.0 – 1.0 | Intensity and activity level |
| **Valence** | Slider | 0.0 – 1.0 | Musical positivity (happy/sad) |
| **Acousticness** | Slider | 0.0 – 1.0 | Probability of being acoustic |
| **Instrumentalness** | Slider | 0.0 – 1.0 | Probability of no vocals |
| **Speechiness** | Slider | 0.0 – 1.0 | Presence of spoken words |
| **Liveness** | Slider | 0.0 – 1.0 | Probability of live audience |
| **Loudness** | Slider | -60 – 0 dB | Overall loudness |
| **Tempo** | Slider | 40 – 240 BPM | Speed of the track |
| **Duration** | Slider | 30,000 – 600,000 ms | Length of the track |

---

## 📤 Output

The app returns a **popularity score (0–100)** — the same scale Spotify uses:

| Score | Label | Meaning |
|---|---|---|
| 65 – 100 | 🔥 High Popularity | Likely to be a hit |
| 40 – 64 | 📈 Moderate Popularity | Average audience appeal |
| 0 – 39 | 📉 Low Popularity | Niche or unknown track |

**Four scores are shown:**
- **Decision Tree** — fast, interpretable baseline
- **Gradient Boosting** — strong boosting model
- **XGBoost** — best individual model (~72% R²)
- **Ensemble Average** — stacking meta-learner combining all three (**best accuracy**)

---

## 🤖 Model Accuracy (on 20% test set)

| Model | R² Score | Accuracy % | MAE | RMSE |
|---|---|---|---|---|
| Decision Tree | 0.6955 | 69.55% | 6.88 | 8.82 |
| Gradient Boosting | 0.7137 | 71.37% | 6.70 | 8.55 |
| XGBoost | 0.7198 | 71.98% | 6.62 | 8.46 |
| **Stacking Ensemble** | **0.7205** | **72.05%** | **6.61** | **8.45** |

> **Note:** ~72% R² is near the practical ceiling for audio-feature-only models. The remaining variance is due to factors not in the dataset (artist fame, marketing, playlist placement).

---

## 🗂️ Project Structure

```
Music Popularity Predictor/
├── app.py                  # Flask API + serves frontend
├── train_model.py          # Trains and saves all ML models
├── preprocessing.py        # Loads, cleans, and engineers features
├── requirements.txt        # Python dependencies
├── SpotifyFeatures.csv     # Training dataset (232,725 tracks)
├── frontend/
│   └── index.html          # Web UI (light-themed SPA)
└── *.pkl                   # Saved model artifacts
    ├── dt_model.pkl
    ├── gb_model.pkl
    ├── xgb_model.pkl
    ├── meta_model.pkl
    ├── scaler.pkl
    ├── label_encoders.pkl
    ├── feature_columns.pkl
    ├── genre_means.pkl
    ├── global_mean.pkl
    └── model_metrics.pkl
```

---

## 🚀 How to Run

### Step 1 — Install dependencies
```bash
pip install -r requirements.txt
```

Or if using the virtual environment:
```bash
.\venv\Scripts\pip install -r requirements.txt
```

### Step 2 — Train the models (only needed once)
```bash
python train_model.py
```
This reads `SpotifyFeatures.csv`, trains all models, and saves `.pkl` files. Takes **5–15 minutes**.

### Step 3 — Start the backend server
```bash
python app.py
```
Flask starts at **http://127.0.0.1:5000**

### Step 4 — Open the app
Open your browser and go to:
```
http://127.0.0.1:5000
```

---

## 🔌 API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `GET /` | GET | Serves the frontend UI |
| `GET /api/health` | GET | Check if models are loaded |
| `GET /api/metrics` | GET | Returns R², MAE, RMSE for all models |
| `POST /api/predict` | POST | Returns popularity predictions |

### Example prediction request
```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"genre":"Pop","key":"C#","mode":"Major","time_signature":"4/4","danceability":0.75,"energy":0.68,"valence":0.45,"acousticness":0.12,"instrumentalness":0.05,"speechiness":0.08,"liveness":0.22,"loudness":-6.5,"tempo":120,"duration_ms":210000}'
```

### Example response
```json
{
  "predictions": {
    "Decision Tree": 58.0,
    "Gradient Boosting": 61.3,
    "XGBoost": 62.7,
    "Ensemble Average": 61.9
  },
  "input_features": { ... }
}
```

---

## 🧠 How It Works

1. **preprocessing.py** — Loads the CSV, removes outliers, target-encodes genre, creates 9 interaction features, scales all features, and saves artifacts.
2. **train_model.py** — Trains Decision Tree, Gradient Boosting, and XGBoost at full strength. Then uses 5-fold cross-validation to build out-of-fold predictions, which are used to train a Ridge meta-learner (stacking ensemble).
3. **app.py** — Flask API that loads all `.pkl` files and exposes `/api/predict`. Applies the same feature engineering at inference time.
4. **frontend/index.html** — Single-page app with three tabs: Predict, Model Accuracy, History.
