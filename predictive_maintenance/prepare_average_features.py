import pandas as pd
from pathlib import Path

# Load cleaned datasets
train = pd.read_csv("model_data/training_data_clean.csv")
prediction = pd.read_csv("model_data/prediction_data_clean.csv")

# Retain average measurements and energy measurements
energy_features = [
    "sensor_44",
    "sensor_45",
    "sensor_47",
    "sensor_48",
    "sensor_50",
    "sensor_51"
]

average_features = [
    col for col in train.columns
    if col.endswith("_avg")
]

selected_features = average_features + energy_features

# Add target column
selected_features.append("target")

# Prepare datasets
train_selected = train[selected_features]
prediction_selected = prediction[selected_features]

# Save baseline datasets
output_folder = Path("model_data")

train_selected.to_csv(
    output_folder / "training_data_average.csv",
    index=False
)

prediction_selected.to_csv(
    output_folder / "prediction_data_average.csv",
    index=False
)

print("AVERAGE-FEATURE DATASETS CREATED")
print("-" * 40)
print("Selected sensor features:", len(selected_features) - 1)
print("Training observations:", len(train_selected))
print("Prediction observations:", len(prediction_selected))
print("Training columns:", train_selected.shape[1])
print("Prediction columns:", prediction_selected.shape[1])