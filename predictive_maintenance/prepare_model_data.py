
import pandas as pd
from pathlib import Path

# 1. Load the corrected SCADA dataset
data_path = Path("scada_data/labelled_scada_dataset_v2.csv")
data = pd.read_csv(data_path)

print("Original dataset shape:", data.shape)

# 2. Keep only labelled observations
data = data[data["event_label"].isin(["normal", "anomaly"])].copy()

print("Labelled dataset shape:", data.shape)

# 3. Convert labels into numerical values
# Normal = 0, Anomaly = 1
data["target"] = data["event_label"].map({
    "normal": 0,
    "anomaly": 1
})

# 4. Separate training and prediction observations
train_data = data[data["train_test"] == "train"].copy()
prediction_data = data[data["train_test"] == "prediction"].copy()

# 5. Select sensor features
# Exclude identifiers, timestamps and existing labels
excluded_columns = [
    "time_stamp",
    "asset_id",
    "id",
    "train_test",
    "status_type_id",
    "event_label",
    "fault_type",
    "target"
]

feature_columns = [
    column for column in data.columns
    if column not in excluded_columns
]

# Keep only numerical sensor features
feature_columns = [
    column for column in feature_columns
    if pd.api.types.is_numeric_dtype(data[column])
]

# 6. Extract features and target
X_train = train_data[feature_columns]
y_train = train_data["target"]

X_prediction = prediction_data[feature_columns]
y_prediction = prediction_data["target"]

# 7. Save prepared datasets
output_folder = Path("model_data")
output_folder.mkdir(exist_ok=True)

X_train.assign(target=y_train).to_csv(
    output_folder / "training_data.csv", index=False
)

X_prediction.assign(target=y_prediction).to_csv(
    output_folder / "prediction_data.csv", index=False
)

# 8. Display preparation results
print("\nMODEL DATA PREPARATION COMPLETE")
print("-" * 45)

print("Number of sensor features:", len(feature_columns))
print("Training observations:", len(X_train))
print("Prediction observations:", len(X_prediction))

print("\nTraining class distribution:")
print(y_train.value_counts().rename(index={
    0: "Normal",
    1: "Anomaly"
}))

print("\nPrediction class distribution:")
print(y_prediction.value_counts().rename(index={
    0: "Normal",
    1: "Anomaly"
}))

print("\nSensor features selected:")
print(feature_columns)

print("\nFiles saved in:", output_folder)
