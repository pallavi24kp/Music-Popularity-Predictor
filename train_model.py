from preprocessing import X_train, X_test, y_train, y_test
import pickle
import numpy as np
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import GradientBoostingRegressor
import xgboost as xgb

y_train_arr = np.array(y_train)
y_test_arr  = np.array(y_test)

# ── Step 1: Train full base models ────────────────────────────────────────────
print("\n[PHASE 1] Training full base models...")

dt_model = DecisionTreeRegressor(
    max_depth=12, min_samples_split=20, min_samples_leaf=10, random_state=42
)
dt_model.fit(X_train, y_train)
print("  [OK] Decision Tree done.")

gb_model = GradientBoostingRegressor(
    n_estimators=300, learning_rate=0.05, max_depth=5,
    min_samples_leaf=10, subsample=0.8, random_state=42
)
gb_model.fit(X_train, y_train)
print("  [OK] Gradient Boosting done.")

xgb_model = xgb.XGBRegressor(
    n_estimators=800, learning_rate=0.03, max_depth=6,
    min_child_weight=3, gamma=0.1, subsample=0.8,
    colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.5,
    n_jobs=-1, random_state=42, verbosity=0
)
xgb_model.fit(X_train, y_train, eval_set=[(X_test, y_test_arr)], verbose=False)
print("  [OK] XGBoost done.")

# ── Step 2: Build OOF predictions using lighter (faster) model variants ───────
# These OOF predictions are used to train the meta-learner.
print("\n[PHASE 2] Building stacking meta-learner (5-fold OOF, light models)...")

kf = KFold(n_splits=5, shuffle=True, random_state=42)
oof = np.zeros((X_train.shape[0], 3))  # columns: DT, GB, XGB predictions

for fold, (tr_idx, val_idx) in enumerate(kf.split(X_train)):
    X_tr, X_val = X_train[tr_idx], X_train[val_idx]
    y_tr        = y_train_arr[tr_idx]

    # Light Decision Tree (same params, already fast)
    _dt = DecisionTreeRegressor(
        max_depth=12, min_samples_split=20, min_samples_leaf=10, random_state=42
    )
    _dt.fit(X_tr, y_tr)
    oof[val_idx, 0] = _dt.predict(X_val)

    # Light Gradient Boosting (100 trees instead of 300 for speed)
    _gb = GradientBoostingRegressor(
        n_estimators=100, learning_rate=0.05, max_depth=5,
        min_samples_leaf=10, subsample=0.8, random_state=42
    )
    _gb.fit(X_tr, y_tr)
    oof[val_idx, 1] = _gb.predict(X_val)

    # Light XGBoost (200 trees instead of 800 for speed)
    _xgb = xgb.XGBRegressor(
        n_estimators=200, learning_rate=0.05, max_depth=6,
        subsample=0.8, colsample_bytree=0.8,
        n_jobs=-1, random_state=42, verbosity=0
    )
    _xgb.fit(X_tr, y_tr, verbose=False)
    oof[val_idx, 2] = _xgb.predict(X_val)

    print(f"  Fold {fold+1}/5 done.")

# Train Ridge meta-learner on the OOF predictions from all 3 base models
meta_model = Ridge(alpha=1.0)
meta_model.fit(oof, y_train_arr)
print("  [OK] Meta-learner trained.")

# ── Step 3: Evaluate all models on the test set ───────────────────────────────
print("\n=== Model Evaluation ===")
metrics = {}

base = {
    "Decision Tree":     dt_model.predict(X_test),
    "Gradient Boosting": gb_model.predict(X_test),
    "XGBoost":           xgb_model.predict(X_test),
}

for name, pred in base.items():
    p = np.clip(pred, 0, 100)
    r2   = r2_score(y_test_arr, p)
    mae  = mean_absolute_error(y_test_arr, p)
    rmse = mean_squared_error(y_test_arr, p) ** 0.5
    print(f"{name:25s}  R²={r2:.4f}  MAE={mae:.4f}  RMSE={rmse:.4f}")
    metrics[name] = {"r2": round(r2,4), "mae": round(mae,4), "rmse": round(rmse,4)}

# Evaluate the stacking ensemble
meta_input = np.column_stack(list(base.values()))
stack_pred = np.clip(meta_model.predict(meta_input), 0, 100)
ens_r2   = r2_score(y_test_arr, stack_pred)
ens_mae  = mean_absolute_error(y_test_arr, stack_pred)
ens_rmse = mean_squared_error(y_test_arr, stack_pred) ** 0.5
print(f"{'Stacking Ensemble':25s}  R²={ens_r2:.4f}  MAE={ens_mae:.4f}  RMSE={ens_rmse:.4f}")
metrics["Ensemble Average"] = {
    "r2":   round(ens_r2,   4),
    "mae":  round(ens_mae,  4),
    "rmse": round(ens_rmse, 4),
}

# ── Step 4: Save all model artifacts ─────────────────────────────────────────
pickle.dump(metrics,    open('model_metrics.pkl', 'wb'))
pickle.dump(dt_model,   open('dt_model.pkl',      'wb'))
pickle.dump(gb_model,   open('gb_model.pkl',      'wb'))
pickle.dump(xgb_model,  open('xgb_model.pkl',     'wb'))
pickle.dump(meta_model, open('meta_model.pkl',    'wb'))

print("\n[INFO] All artifacts saved successfully.")