import numpy as np
import pandas as pd

np.random.seed(42)

samples = 1000

# Generate wind speed for each operating condition
wind_normal = np.random.uniform(4, 18, samples)
wind_bearing = np.random.uniform(4, 18, samples)
wind_gearbox = np.random.uniform(4, 18, samples)

# NORMAL OPERATING CONDITION
normal = pd.DataFrame({
    "wind_speed": wind_normal,
    "rotor_speed": 1.5 * wind_normal + np.random.normal(0, 2, samples),
    "power_output": 1500 * np.minimum((wind_normal / 12) ** 3, 1)
                    + np.random.normal(0, 120, samples),
    "temperature": np.random.normal(55, 9, samples),
    "vibration": np.random.normal(2.5, 1.0, samples),
    "current": np.random.normal(9, 1.0, samples),
    "condition": "Normal"
})

# BEARING FAULT CONDITION
bearing = pd.DataFrame({
    "wind_speed": wind_bearing,
    "rotor_speed": 1.5 * wind_bearing + np.random.normal(-1, 2.5, samples),
    "power_output": 1500 * np.minimum((wind_bearing / 12) ** 3, 1)
                    * 0.88 + np.random.normal(0, 150, samples),
    "temperature": np.random.normal(68, 12, samples),
    "vibration": np.random.normal(4.5, 1.5, samples),
    "current": np.random.normal(8, 1.2, samples),
    "condition": "Bearing Fault"
})

# GEARBOX FAULT CONDITION
gearbox = pd.DataFrame({
    "wind_speed": wind_gearbox,
    "rotor_speed": 1.5 * wind_gearbox + np.random.normal(-2, 3, samples),
    "power_output": 1500 * np.minimum((wind_gearbox / 12) ** 3, 1)
                    * 0.80 + np.random.normal(0, 160, samples),
    "temperature": np.random.normal(65, 11, samples),
    "vibration": np.random.normal(4.0, 1.4, samples),
    "current": np.random.normal(8.2, 1.3, samples),
    "condition": "Gearbox Fault"
})

# Combine all operating conditions
dataset = pd.concat(
    [normal, bearing, gearbox],
    ignore_index=True
)

# Shuffle the dataset
dataset = dataset.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

# Save dataset
dataset.to_csv(
    "wind_turbine_dataset.csv",
    index=False
)

print("Updated dataset generated successfully!")
print("Dataset shape:", dataset.shape)
print("\nCondition distribution:")
print(dataset["condition"].value_counts())

print("\nDataset preview:")
print(dataset.head())