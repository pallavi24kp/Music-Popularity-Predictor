# preprocessing.py
# Loads the dataset, cleans it, engineers features, and saves the preprocessed artifacts.

import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

# Load dataset
df = pd.read_csv("SpotifyFeatures.csv")
print(f"[INFO] Dataset loaded: {df.shape}")

# Drop columns that aren't useful for prediction
df.drop(['artist_name', 'track_name', 'track_id'], axis=1, inplace=True)
df.dropna(inplace=True)

# Encode categorical columns (key, mode, time_signature) as numbers
label_encoders = {}
for col in ['key', 'mode', 'time_signature']:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le
print("[INFO] key / mode / time_signature label-encoded.")

# Remove extreme outlier songs (bottom 5% and top 1% popularity)
q_low  = df['popularity'].quantile(0.05)
q_high = df['popularity'].quantile(0.99)
df = df[(df['popularity'] >= q_low) & (df['popularity'] <= q_high)]
print(f"[INFO] After outlier removal: {df.shape}")

# Target-encode genre: replace each genre name with its smoothed average popularity.
# Smoothing prevents rare genres from skewing predictions.
global_mean = df['popularity'].mean()
k = 10  # smoothing strength
genre_stats = df.groupby('genre')['popularity'].agg(['mean', 'count'])
genre_stats['smoothed'] = (
    (genre_stats['mean'] * genre_stats['count'] + global_mean * k)
    / (genre_stats['count'] + k)
)
genre_means = genre_stats['smoothed'].to_dict()
df['genre'] = df['genre'].map(genre_means)
print(f"[INFO] Genre target-encoded. Global mean popularity: {global_mean:.2f}")

# Create interaction features that capture relationships between audio attributes
df['energy_dance']    = df['energy']       * df['danceability']
df['energy_valence']  = df['energy']       * df['valence']
df['dance_valence']   = df['danceability'] * df['valence']
df['acoustic_energy'] = df['acousticness'] * df['energy']
df['speech_live']     = df['speechiness']  * df['liveness']
df['tempo_energy']    = df['tempo']        * df['energy']
df['tempo_dance']     = df['tempo']        * df['danceability']
df['log_duration']    = np.log1p(df['duration_ms'])                    # log-scale duration
df['loudness_norm']   = (df['loudness'] - df['loudness'].min()) / \
                        (df['loudness'].max() - df['loudness'].min())   # normalize loudness to [0, 1]

print(f"[INFO] Feature engineering done. Total features: {df.shape[1] - 1}")

# Separate features (X) and target (y)
X = df.drop('popularity', axis=1)
y = df['popularity']

# Scale all features to have mean=0 and std=1
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("[INFO] Features scaled.")

# Split into training and test sets (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)
print(f"[INFO] Train: {X_train.shape}  |  Test: {X_test.shape}")

# Save all artifacts needed by the API and training script
pickle.dump(scaler,          open('scaler.pkl',          'wb'))
pickle.dump(label_encoders,  open('label_encoders.pkl',  'wb'))
pickle.dump(list(X.columns), open('feature_columns.pkl', 'wb'))
pickle.dump(genre_means,     open('genre_means.pkl',     'wb'))
pickle.dump(global_mean,     open('global_mean.pkl',     'wb'))

print("[INFO] Artifacts saved.")
print("[INFO] Feature columns:", list(X.columns))