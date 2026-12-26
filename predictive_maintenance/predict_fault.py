# ==========================================
# STAGE 3: EQUIPMENT CONDITION PREDICTION
# ==========================================

import pandas as pd
import joblib

# Load the trained model
model = joblib.load(
    "predictive_maintenance/wind_turbine_model.pkl"
)

print("Wind turbine model loaded successfully!")


# New sensor measurements
new_reading = pd.DataFrame({
    "temperature": [82],
    "vibration": [6.5],
    "current": [5.8]
})


# Predict equipment condition
prediction = model.predict(new_reading)

# Calculate prediction probabilities
probabilities = model.predict_proba(new_reading)


# Display results
print("\nWIND TURBINE HEALTH ASSESSMENT")

print("--------------------------------")

print("Temperature:", new_reading["temperature"].iloc[0], "°C")

print("Vibration:", new_reading["vibration"].iloc[0], "mm/s")

print("Current:", new_reading["current"].iloc[0], "A")

print("--------------------------------")

print("Predicted Condition:", prediction[0])

print("\nPrediction Probabilities:")

for condition, probability in zip(
    model.classes_,
    probabilities[0]
):
    print(f"{condition}: {probability * 100:.2f}%")