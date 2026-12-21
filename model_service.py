

import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from functools import lru_cache

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"


# Load saved models
@lru_cache(maxsize=None)
def load_model(model_name):
    model_path = MODEL_DIR / model_name

    if not model_path.exists():
        return None

    try:
        return joblib.load(model_path)
    except Exception:
        return None


# 1. Monthly expense forecasting
def predict_next_month(monthly_expenses):
    model = load_model("monthly_forecast_model.pkl")

    if model is None:
        return None

    try:
        values = np.asarray(monthly_expenses, dtype=float)
    except (TypeError, ValueError):
        return None

    if values.ndim != 1 or len(values) < 3:
        return None

    if not np.isfinite(values).all():
        return None

    features = pd.DataFrame([{
        "lag_1": values[-1],
        "lag_2": values[-2],
        "lag_3": values[-3],
        "rolling_mean": np.mean(values[-3:])
    }])

    try:
        prediction = model.predict(features)[0]
        return max(0.0, float(prediction))
    except Exception:
        return None


# 2. Unusual transaction detection
def detect_unusual_transaction(amount):
    model = load_model("anomaly_detection_model.pkl")

    if model is None:
        return None

    try:
        amount = float(amount)
    except (TypeError, ValueError):
        return None

    if not np.isfinite(amount):
        return None

    if amount <= 0:
        return False

    features = pd.DataFrame({
        "log_amount": [np.log1p(amount)]
    })

    try:
        result = model.predict(features)
        return bool(result[0] == -1)
    except Exception:
        return None
