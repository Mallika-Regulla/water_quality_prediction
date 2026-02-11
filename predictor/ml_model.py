import joblib
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, 'saved_models')

# Load models
rf_model = joblib.load(os.path.join(MODEL_DIR, 'rf_model.pkl'))
svm_model = joblib.load(os.path.join(MODEL_DIR, 'svm_model.pkl'))
xgb_model = joblib.load(os.path.join(MODEL_DIR, 'xgb_model.pkl'))

# Class mapping
LABELS = {
    0: "Drinking",
    1: "Irrigation",
    2: "Industrial"
}

def predict_quality(data):
    # Predict using all models
    rf_pred = rf_model.predict([data])[0]
    svm_pred = svm_model.predict([data])[0]
    xgb_pred = xgb_model.predict([data])[0]

    # Majority voting
    votes = [rf_pred, svm_pred, xgb_pred]
    final_vote = max(set(votes), key=votes.count)
    final_prediction = LABELS[final_vote]

    return {
        "final_prediction": final_prediction,
        "rf_prediction": LABELS[rf_pred],
        "svm_prediction": LABELS[svm_pred],
        "xgb_prediction": LABELS[xgb_pred],
        "reasoning_text": f"Random Forest predicted {LABELS[rf_pred]}, "
                          f"SVM predicted {LABELS[svm_pred]}, "
                          f"XGBoost predicted {LABELS[xgb_pred]}"
    }
