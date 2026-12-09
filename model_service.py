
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

    return joblib.load(model_path)


# 1. Monthly expense forecasting
def predict_next_month(monthly_expenses):
    model = load_model("monthly_forecast_model.pkl")

    if model is None or len(monthly_expenses) < 3:
        return None

    values = np.array(monthly_expenses, dtype=float)

    features = pd.DataFrame([{
        "lag_1": values[-1],
        "lag_2": values[-2],
        "lag_3": values[-3],
        "rolling_mean": np.mean(values[-3:])
    }])

    prediction = model.predict(features)[0]

    return max(0.0, float(prediction))


# 2. Unusual transaction detection
def detect_unusual_transaction(amount):
    model = load_model("anomaly_detection_model.pkl")

    if model is None:
        return None

    amount = float(amount)

    if amount <= 0:
        return False

    log_amount = np.log1p(amount)

    result = model.predict([[log_amount]])

    return bool(result[0] == -1)

from functools import lru_cache