
import pandas as pd

# Load corrected labelled data
df = pd.read_csv("scada_data/labelled_scada_dataset_v2.csv")
df["time_stamp"] = pd.to_datetime(df["time_stamp"])

# Define the event-based split
training_events = {
    (0, 71),
    (10, 40)
}

validation_events = {
    (0, 24),
    (0, 73),
    (10, 42)
}

events = pd.read_csv("scada_data/event_info.csv", sep=";")

# Assign event IDs by matching timestamps
df["event_id"] = -1

for _, event in events.iterrows():
    mask = (
        (df["asset_id"] == event["asset"]) &
        (df["time_stamp"] >= pd.to_datetime(event["event_start"])) &
        (df["time_stamp"] <= pd.to_datetime(event["event_end"]))
    )

    df.loc[mask, "event_id"] = event["event_id"]

# Select only the chosen events
df["split"] = None

for asset, event_id in training_events:
    df.loc[
        (df["asset_id"] == asset) &
        (df["event_id"] == event_id),
        "split"
    ] = "train"

for asset, event_id in validation_events:
    df.loc[
        (df["asset_id"] == asset) &
        (df["event_id"] == event_id),
        "split"
    ] = "validation"

selected = df[df["split"].notna()].copy()

# Convert labels
selected["target"] = selected["event_label"].map({
    "normal": 0,
    "anomaly": 1
})

# Select numeric sensor features
excluded = [
    "time_stamp", "asset_id", "id", "event_id",
    "train_test", "status_type_id", "event_label",
    "fault_type", "target", "split"
]

features = [
    col for col in selected.select_dtypes(include="number").columns
    if col not in excluded
]

X_train = selected[selected["split"] == "train"][features]
y_train = selected[selected["split"] == "train"]["target"]

X_val = selected[selected["split"] == "validation"][features]
y_val = selected[selected["split"] == "validation"]["target"]

# Save the datasets
X_train.assign(target=y_train).to_csv(
    "model_data/event_training_data.csv", index=False
)

X_val.assign(target=y_val).to_csv(
    "model_data/event_validation_data.csv", index=False
)

print("\nEVENT VALIDATION DATA PREPARED")
print("=" * 50)

print("Training observations:", len(X_train))
print("Validation observations:", len(X_val))
print("Number of features:", len(features))

print("\nTraining labels:")
print(y_train.value_counts().rename(index={
    0: "Normal", 1: "Anomaly"
}))

print("\nValidation labels:")
print(y_val.value_counts().rename(index={
    0: "Normal", 1: "Anomaly"
}))

print("\nSelected event counts:")
print(selected.groupby(
    ["split", "asset_id", "event_id", "event_label"]
).size())

print("\nFiles saved successfully.")
