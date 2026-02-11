import os
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder

print("✅ Starting model training...")

# File and directory setup
CSV_PATH = "water_quality.csv"
if not os.path.exists(CSV_PATH):
    print("ℹ️ Generating synthetic dataset...")
    data = {
        'pH': np.random.uniform(6.0, 8.5, 100),
        'Turbidity': np.random.uniform(0.1, 5.0, 100),
        'Chlorine': np.random.uniform(0.2, 4.0, 100),
        'Lead': np.random.uniform(0, 0.015, 100),
        'Nitrate': np.random.uniform(0, 10, 100),
        'Hardness': np.random.uniform(50, 300, 100),
        'Usage': np.random.choice(['Drinking', 'Irrigation', 'Industrial'], 100)
    }
    df = pd.DataFrame(data)
    df.to_csv(CSV_PATH, index=False)
    print("✅ Synthetic dataset created.")
else:
    print("📄 Dataset found.")

# Load and process data
df = pd.read_csv(CSV_PATH)
X = df.drop(columns=['Usage'])
y = df['Usage']

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_encoded, test_size=0.2, random_state=42)
print("✅ Data preprocessing done.")

# Model training
rf_model = RandomForestClassifier().fit(X_train, y_train)
svm_model = SVC(probability=True).fit(X_train, y_train)
xgb_model = XGBClassifier().fit(X_train, y_train)
print("✅ Models trained.")

# Save models
MODEL_DIR = os.path.join(os.path.dirname(__file__), '../saved_models')
os.makedirs(MODEL_DIR, exist_ok=True)

joblib.dump(rf_model, os.path.join(MODEL_DIR, "rf_model.pkl"))
joblib.dump(svm_model, os.path.join(MODEL_DIR, "svm_model.pkl"))
joblib.dump(xgb_model, os.path.join(MODEL_DIR, "xgb_model.pkl"))
joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
joblib.dump(label_encoder, os.path.join(MODEL_DIR, "encoder.pkl"))

print("✅ All models saved successfully in:", os.path.abspath(MODEL_DIR))
