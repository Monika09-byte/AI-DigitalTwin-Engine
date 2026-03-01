import joblib
import numpy as np

model = joblib.load("models/risk_model.pkl")
scaler = joblib.load("models/scaler.pkl")

def predict_risk(user_data):
    user_array = np.array(user_data).reshape(1, -1)
    user_scaled = scaler.transform(user_array)

    risk_prob = model.predict_proba(user_scaled)[0][1]
    return risk_prob