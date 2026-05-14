# test_samples.py
# Tests the Music Popularity Predictor API with 4 sample songs.
# Make sure app.py is running before executing this script.
#
# Run with:  python test_samples.py

import sys
import requests

# Force UTF-8 output so the terminal doesn't crash on special characters
sys.stdout.reconfigure(encoding='utf-8')

API_URL = "http://127.0.0.1:5000/api/predict"

# 4 sample songs with different genres and audio profiles
SAMPLES = [
    {
        "name": "Upbeat Pop Hit",
        "input": {
            "genre": "Pop", "key": "C#", "mode": "Major",
            "time_signature": "4/4",
            "danceability": 0.85, "energy": 0.78, "valence": 0.72,
            "acousticness": 0.05, "instrumentalness": 0.00,
            "speechiness": 0.06, "liveness": 0.12,
            "loudness": -4.5, "tempo": 128, "duration_ms": 198000
        }
    },
    {
        "name": "Classic Rock Track",
        "input": {
            "genre": "Rock", "key": "G", "mode": "Minor",
            "time_signature": "4/4",
            "danceability": 0.52, "energy": 0.80, "valence": 0.38,
            "acousticness": 0.08, "instrumentalness": 0.02,
            "speechiness": 0.05, "liveness": 0.25,
            "loudness": -6.0, "tempo": 142, "duration_ms": 240000
        }
    },
    {
        "name": "Classical Instrumental",
        "input": {
            "genre": "Classical", "key": "D", "mode": "Major",
            "time_signature": "3/4",
            "danceability": 0.22, "energy": 0.18, "valence": 0.35,
            "acousticness": 0.95, "instrumentalness": 0.92,
            "speechiness": 0.03, "liveness": 0.10,
            "loudness": -22.0, "tempo": 72, "duration_ms": 320000
        }
    },
    {
        "name": "Hip-Hop Banger",
        "input": {
            "genre": "Hip-Hop", "key": "A#", "mode": "Minor",
            "time_signature": "4/4",
            "danceability": 0.78, "energy": 0.62, "valence": 0.42,
            "acousticness": 0.10, "instrumentalness": 0.00,
            "speechiness": 0.28, "liveness": 0.18,
            "loudness": -7.5, "tempo": 95, "duration_ms": 215000
        }
    },
]


def label(score):
    """Return a popularity label based on the score."""
    if score >= 65:
        return "[HIGH POPULARITY]"
    elif score >= 40:
        return "[MODERATE POPULARITY]"
    else:
        return "[LOW POPULARITY]"


def run_tests():
    print("=" * 60)
    print("  Music Popularity Predictor - Sample Tests")
    print("=" * 60)

    # Check if the server is reachable
    try:
        health = requests.get("http://127.0.0.1:5000/api/health", timeout=3)
        if health.json().get("models_loaded"):
            print("[OK] Backend is running and models are loaded.\n")
        else:
            print("[WARN] Backend is running but models are not loaded.")
            print("       Run `python train_model.py` first.\n")
            return
    except requests.exceptions.ConnectionError:
        print("[ERROR] Cannot connect to backend.")
        print("        Start the server first with: python app.py\n")
        return

    # Run each sample
    for i, sample in enumerate(SAMPLES, 1):
        print(f"Sample {i}: {sample['name']}")
        print(f"  Genre   : {sample['input']['genre']}")
        print(f"  Tempo   : {sample['input']['tempo']} BPM")
        print(f"  Energy  : {sample['input']['energy']}")

        try:
            response = requests.post(API_URL, json=sample["input"], timeout=10)
            response.raise_for_status()
            preds = response.json()["predictions"]

            ensemble = preds["Ensemble Average"]
            print(f"  Results :")
            print(f"    Decision Tree     -> {preds['Decision Tree']}")
            print(f"    Gradient Boosting -> {preds['Gradient Boosting']}")
            print(f"    XGBoost           -> {preds['XGBoost']}")
            print(f"    Ensemble Average  -> {ensemble}  {label(ensemble)}")

        except requests.exceptions.RequestException as e:
            print(f"  [ERROR] Request failed: {e}")

        print("-" * 60)

    print("All tests complete.")
    print("=" * 60)


if __name__ == "__main__":
    run_tests()
