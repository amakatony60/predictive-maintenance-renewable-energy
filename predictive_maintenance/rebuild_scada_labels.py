
import pandas as pd
from pathlib import Path

# 1. Load the four original SCADA files
data_folder = Path("scada_data")

scada_files = ["0.csv", "10.csv", "13.csv", "14.csv"]

frames = []

for filename in scada_files:
    file_path = data_folder / filename

    df = pd.read_csv(file_path, sep=";")
    df["time_stamp"] = pd.to_datetime(df["time_stamp"])

    frames.append(df)

data = pd.concat(frames, ignore_index=True)

# 2. Load event information
events = pd.read_csv(data_folder / "event_info.csv", sep=";")

events["event_start"] = pd.to_datetime(events["event_start"])
events["event_end"] = pd.to_datetime(events["event_end"])

# 3. Initialise labels
data["event_label"] = "unlabelled"
data["fault_type"] = "unknown"

# Track observations assigned to event windows
label_count = pd.Series(0, index=data.index)

# 4. Match SCADA observations to event windows
for _, event in events.iterrows():

    asset = event["asset"]
    start = event["event_start"]
    end = event["event_end"]
    label = event["event_label"]

    if label == "normal":
        fault = "normal"
    else:
        fault = event["event_description"]

        if pd.isna(fault):
            fault = "unknown_anomaly"

    mask = (
        (data["asset_id"] == asset) &
        (data["time_stamp"] >= start) &
        (data["time_stamp"] <= end)
    )

    label_count.loc[mask] += 1

    data.loc[mask, "event_label"] = label
    data.loc[mask, "fault_type"] = fault

# 5. Identify possible conflicting event assignments
conflicts = label_count > 1

data.loc[conflicts, "event_label"] = "conflict"
data.loc[conflicts, "fault_type"] = "conflict"

# 6. Print results
print("CORRECTED SCADA DATASET")
print("-" * 45)

print("Dataset shape:", data.shape)

print("\nEvent label distribution:")
print(data["event_label"].value_counts())

print("\nFault type distribution:")
print(data["fault_type"].value_counts())

print("\nTraining/prediction breakdown:")
print(pd.crosstab(data["event_label"], data["train_test"]))

print("\nNumber of conflicting observations:", conflicts.sum())

# 7. Save corrected dataset
output_path = data_folder / "labelled_scada_dataset_v2.csv"

data.to_csv(output_path, index=False)

print("\nCorrected dataset saved to:", output_path)
