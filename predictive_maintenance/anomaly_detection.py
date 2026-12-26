# ==========================================
# WIND TURBINE PREDICTIVE MAINTENANCE
# Stage 4: ANOMALY DETECTION
# ==========================================

import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest


# 1. Generate normal operating measurements

np.random.seed(42)

samples = 1000

normal_data = pd.DataFrame({

    "temperature": np.random.normal(52, 5, samples),

    "vibration": np.random.normal(2, 0.5, samples),

    "current": np.random.normal(9, 0.5, samples)

})


print("Normal operating dataset generated!")


# 2. Create Isolation Forest model

model = IsolationForest(
    n_estimators=100,
    contamination=0.05,
    random_state=42
)


# 3. Train using normal measurements

model.fit(normal_data)

print("Isolation Forest training completed!")


# 4. Create new sensor readings

new_readings = pd.DataFrame({

    "temperature": [52, 90, 55, 85, 35],

    "vibration": [2.0, 8.0, 2.3, 7.5, 0.5],

    "current": [9.0, 5.0, 8.8, 5.5, 12.0]

})


# 5. Detect anomalies

predictions = model.predict(new_readings)


# 6. Display results

print("\nWIND TURBINE ANOMALY DETECTION")

print("--------------------------------")

for i in range(len(new_readings)):

    temperature = new_readings.iloc[i]["temperature"]

    vibration = new_readings.iloc[i]["vibration"]

    current = new_readings.iloc[i]["current"]

    if predictions[i] == 1:

        status = "NORMAL"

    else:

        status = "ANOMALY DETECTED"

    print(f"\nReading {i + 1}")

    print("Temperature:", temperature, "°C")

    print("Vibration:", vibration, "mm/s")

    print("Current:", current, "A")

    print("Equipment Status:", status)


print("\nAnomaly detection completed!")