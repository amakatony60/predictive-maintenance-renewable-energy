# ==========================================
# WIND TURBINE PREDICTIVE MAINTENANCE
# Stage 9: FEATURE IMPORTANCE ANALYSIS
# ==========================================

import joblib
import pandas as pd
import matplotlib.pyplot as plt

# 1. Load trained model
model = joblib.load(
    "predictive_maintenance/wind_turbine_model.pkl"
)

# 2. Get feature importance values
importance = model.feature_importances_

# 3. Create feature importance table
features = [
    "wind_speed",
    "rotor_speed",
    "power_output",
    "temperature",
    "vibration",
    "current"
]

importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": importance
})

# 4. Sort features by importance
importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nFEATURE IMPORTANCE RANKING")
print("------------------------------")
print(importance_df.to_string(index=False))

# 5. Visualise feature importance
plt.figure(figsize=(9, 6))

plt.barh(
    importance_df["Feature"],
    importance_df["Importance"]
)

plt.xlabel("Importance Score")
plt.ylabel("Sensor Variables")
plt.title("Wind Turbine Fault Prediction - Feature Importance")

plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

print("\nFeature importance analysis completed!")