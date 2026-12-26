# ==========================================
# WIND TURBINE PREDICTIVE MAINTENANCE SYSTEM
# Stage 5: Integrated Assessment
# ==========================================

import pandas as pd
import joblib
import numpy as np

from sklearn.ensemble import IsolationForest

# 1. Load the trained Random Forest model
fault_model = joblib.load(
    "predictive_maintenance/wind_turbine_model.pkl"
)

print("Random Forest model loaded successfully!")

# 2. Recreate normal operating data for Isolation Forest
np.random.seed(42)

normal_data = pd.DataFrame({
    "temperature": np.random.normal(52, 5, 1000),
    "vibration": np.random.normal(2, 0.5, 1000),
    "current": np.random.normal(9, 0.5, 1000)
})

# 3. Train Isolation Forest
anomaly_model = IsolationForest(
    n_estimators=100,
    contamination=0.05,
    random_state=42
)

anomaly_model.fit(normal_data)

print("Isolation Forest model trained successfully!")

# 4. Enter new sensor readings
new_readings = pd.DataFrame({
    "temperature": [82],
    "vibration": [6.5],
    "current": [5.8]
})

# 5. Predict equipment condition
fault_prediction = fault_model.predict(new_readings)[0]

fault_probabilities = fault_model.predict_proba(new_readings)[0]

confidence = max(fault_probabilities) * 100

# 6. Detect anomalies
anomaly_prediction = anomaly_model.predict(new_readings)[0]

# 7. Generate equipment assessment
print("\n===================================")
print(" WIND TURBINE HEALTH ASSESSMENT")
print("===================================")

print("\nSENSOR READINGS")
print("------------------------------")
print("Temperature:", new_readings.iloc[0]["temperature"], "°C")
print("Vibration:", new_readings.iloc[0]["vibration"], "mm/s")
print("Current:", new_readings.iloc[0]["current"], "A")

print("\nMACHINE LEARNING RESULTS")
print("------------------------------")
print("Predicted condition:", fault_prediction)
print(f"Model confidence: {confidence:.2f}%")

if anomaly_prediction == -1:
    print("Anomaly status: ANOMALY DETECTED")
else:
    print("Anomaly status: NORMAL")

print("\nFINAL EQUIPMENT ASSESSMENT")
print("------------------------------")

if fault_prediction == "Normal" and anomaly_prediction == 1:
    print("Equipment condition: NORMAL")

elif fault_prediction != "Normal" and anomaly_prediction == -1:
    print("Equipment condition: CRITICAL - FAULT AND ANOMALY DETECTED")

elif fault_prediction != "Normal":
    print("Equipment condition: POSSIBLE FAULT DETECTED")

else:
    print("Equipment condition: UNUSUAL SENSOR PATTERN - INVESTIGATION REQUIRED")

print("\nAssessment completed!")