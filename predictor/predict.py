import os
import joblib
import numpy as np

MODEL_DIR = os.path.join(os.path.dirname(__file__), 'saved_models')

# Load models
rf_model = joblib.load(os.path.join(MODEL_DIR, 'rf_model.pkl'))
svm_model = joblib.load(os.path.join(MODEL_DIR, 'svm_model.pkl'))
xgb_model = joblib.load(os.path.join(MODEL_DIR, 'xgb_model.pkl'))
scaler = joblib.load(os.path.join(MODEL_DIR, 'scaler.pkl'))
label_encoder = joblib.load(os.path.join(MODEL_DIR, 'encoder.pkl'))

def predict_usage(input_data):
    """
    input_data = [pH, Turbidity, Chlorine, Lead, Nitrate, Hardness]
    """
    data_scaled = scaler.transform([input_data])

    rf_pred = rf_model.predict(data_scaled)[0]
    svm_pred = svm_model.predict(data_scaled)[0]
    xgb_pred = xgb_model.predict(data_scaled)[0]

    predictions = [rf_pred, svm_pred, xgb_pred]
    final = max(set(predictions), key=predictions.count)

    return label_encoder.inverse_transform([final])[0]
