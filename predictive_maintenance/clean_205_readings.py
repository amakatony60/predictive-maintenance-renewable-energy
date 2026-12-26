
import pandas as pd
from pathlib import Path
from sklearn.impute import SimpleImputer

# Load the original labelled dataset
data = pd.read_csv("scada_data/labelled_scada_dataset_v2.csv")

print("Original dataset loaded:", data.shape)

# Work on a separate copy
cleaned = data.copy()

# Features requiring investigation
suspicious_sensors = [
    "sensor_13_avg",
    "sensor_14_avg"
]

# Count exact 205 readings before replacement
print("\n205°C readings before cleaning:")

for sensor in suspicious_sensors:
    count = (cleaned[sensor] == 205).sum()
    print(f"{sensor}: {count}")

# Replace exact 205 values with missing values
for sensor in suspicious_sensors:
    cleaned.loc[cleaned[sensor] == 205, sensor] = float("nan")

# Keep only labelled observations
labelled = cleaned[
    cleaned["event_label"].isin(["normal", "anomaly"])
].copy()

# Create binary target
labelled["target"] = labelled["event_label"].map({
    "normal": 0,
    "anomaly": 1
})

# Separate training and prediction periods
train = labelled[labelled["train_test"] == "train"].copy()
prediction = labelled[labelled["train_test"] == "prediction"].copy()

# Identify sensor features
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

features = [
    col for col in train.select_dtypes(include="number").columns
    if col not in excluded_columns
]

X_train = train[features].copy()
X_prediction = prediction[features].copy()

y_train = train["target"]
y_prediction = prediction["target"]

# Fit imputer using training data only
imputer = SimpleImputer(strategy="median")

X_train_clean = imputer.fit_transform(X_train)
X_prediction_clean = imputer.transform(X_prediction)

# Reconstruct dataframes
X_train_clean = pd.DataFrame(
    X_train_clean,
    columns=features,
    index=X_train.index
)

X_prediction_clean = pd.DataFrame(
    X_prediction_clean,
    columns=features,
    index=X_prediction.index
)

# Add targets
X_train_clean["target"] = y_train
X_prediction_clean["target"] = y_prediction

# Save separate experimental datasets
output_dir = Path("model_data")
output_dir.mkdir(exist_ok=True)

X_train_clean.to_csv(
    output_dir / "training_data_205clean.csv",
    index=False
)

X_prediction_clean.to_csv(
    output_dir / "prediction_data_205clean.csv",
    index=False
)

print("\nCLEANING COMPLETE")
print("Training observations:", len(X_train_clean))
print("Prediction observations:", len(X_prediction_clean))
print("Features:", len(features))

print("\nRemaining missing values:")
print("Training:", X_train_clean.isna().sum().sum())
print("Prediction:", X_prediction_clean.isna().sum().sum())

print("\nSaved files:")
print("training_data_205clean.csv")
print("prediction_data_205clean.csv")
