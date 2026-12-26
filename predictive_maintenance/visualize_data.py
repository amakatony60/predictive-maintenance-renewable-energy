# ==========================================
# WIND TURBINE PREDICTIVE MAINTENANCE
# Stage 6: Data Visualisation
# ==========================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load the generated dataset
data = pd.read_csv(
    "predictive_maintenance/wind_turbine_dataset.csv"
)

print("Dataset loaded successfully!")

# 2. Display basic dataset information
print("\nDATASET OVERVIEW")
print("------------------------------")
print(data.head())
print("\nDataset shape:", data.shape)

# 3. Set visualisation style
sns.set_theme(style="whitegrid")

# 4. Temperature distribution
plt.figure(figsize=(9, 5))

sns.boxplot(
    data=data,
    x="condition",
    y="temperature"
)

plt.title("Temperature Distribution Across Turbine Conditions")
plt.xlabel("Equipment Condition")
plt.ylabel("Temperature (°C)")
plt.tight_layout()
plt.show()

# 5. Vibration distribution
plt.figure(figsize=(9, 5))

sns.boxplot(
    data=data,
    x="condition",
    y="vibration"
)

plt.title("Vibration Distribution Across Turbine Conditions")
plt.xlabel("Equipment Condition")
plt.ylabel("Vibration (mm/s)")
plt.tight_layout()
plt.show()

# 6. Current distribution
plt.figure(figsize=(9, 5))

sns.boxplot(
    data=data,
    x="condition",
    y="current"
)

plt.title("Current Distribution Across Turbine Conditions")
plt.xlabel("Equipment Condition")
plt.ylabel("Current (A)")
plt.tight_layout()
plt.show()

# 7. Relationship between temperature and vibration
plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=data,
    x="temperature",
    y="vibration",
    hue="condition",
    alpha=0.6
)

plt.title("Relationship Between Temperature and Vibration")
plt.xlabel("Temperature (°C)")
plt.ylabel("Vibration (mm/s)")
plt.tight_layout()
plt.show()

# 8. Correlation heatmap
plt.figure(figsize=(7, 5))

correlation = data[
    ["temperature", "vibration", "current"]
].corr()

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Sensor Parameter Correlation")
plt.tight_layout()
plt.show()

print("\nAll visualisations completed successfully!")