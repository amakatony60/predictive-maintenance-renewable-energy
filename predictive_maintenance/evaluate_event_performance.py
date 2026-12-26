
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# Load model and validation data
model = joblib.load("wind_turbine_event_validation_model.pkl")

validation = pd.read_csv("model_data/event_validation_data.csv")

X_val = validation.drop(columns=["target"])
y_val = validation["target"].to_numpy()

# Load original labelled data and event records
df = pd.read_csv("scada_data/labelled_scada_dataset_v2.csv")
df["time_stamp"] = pd.to_datetime(df["time_stamp"])

events = pd.read_csv("scada_data/event_info.csv", sep=";")

selected_events = {(0, 24), (0, 73), (10, 42)}

metadata_parts = []

for _, event in events.iterrows():

    event_key = (event["asset"], event["event_id"])

    if event_key not in selected_events:
        continue

    matching = df[
        (df["asset_id"] == event["asset"]) &
        (df["time_stamp"] >= pd.to_datetime(event["event_start"])) &
        (df["time_stamp"] <= pd.to_datetime(event["event_end"]))
    ].copy()

    matching["event_id"] = event["event_id"]
    metadata_parts.append(matching)

# Restore the same chronological row order used during preparation
metadata = pd.concat(metadata_parts, ignore_index=True)
metadata = metadata.sort_values(
    ["asset_id", "time_stamp"]
).reset_index(drop=True)

# Verify that metadata labels match the validation dataset
metadata["actual"] = metadata["event_label"].map({
    "normal": 0,
    "anomaly": 1
})

assert len(metadata) == len(X_val), "Row count mismatch!"

assert (
    metadata["actual"].to_numpy() == y_val
).all(), "Row alignment or label mismatch detected!"

print("ROW ALIGNMENT VERIFIED")
print("Validation observations:", len(metadata))

# Predict
metadata["predicted"] = model.predict(X_val)

print("\nPER-EVENT VALIDATION PERFORMANCE")
print("=" * 60)

for (asset, event_id, label, fault), group in metadata.groupby(
    ["asset_id", "event_id", "event_label", "fault_type"],
    sort=False
):

    print(f"\nAsset: {asset}")
    print(f"Event ID: {event_id}")
    print(f"Event: {fault}")
    print(f"Label: {label}")
    print("Observations:", len(group))

    print("Accuracy:", round(
        accuracy_score(group["actual"], group["predicted"]), 4
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(
        group["actual"],
        group["predicted"],
        labels=[0, 1]
    ))

    print("Classification Report:")
    print(classification_report(
        group["actual"],
        group["predicted"],
        labels=[0, 1],
        target_names=["Normal", "Anomaly"],
        zero_division=0
    ))
