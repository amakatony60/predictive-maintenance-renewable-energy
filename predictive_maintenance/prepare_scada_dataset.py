import pandas as pd
from pathlib import Path

# ==========================================
# 1. DEFINE DATA DIRECTORY
# ==========================================

DATA_DIR = Path("scada_data")

# ==========================================
# 2. LOAD SCADA DATA
# ==========================================

files = ["0.csv", "10.csv", "13.csv", "14.csv"]

scada_data = []

for filename in files:

    df = pd.read_csv(DATA_DIR / filename, sep=";")

    scada_data.append(df)

    print(f"Loaded {filename}: {len(df)} observations")

# Combine all turbine datasets
combined_df = pd.concat(scada_data, ignore_index=True)

print("\nTotal SCADA observations:", len(combined_df))

# ==========================================
# 3. LOAD EVENT INFORMATION
# ==========================================

event_info = pd.read_csv(
    DATA_DIR / "event_info.csv",
    sep=";"
)

# ==========================================
# 4. CREATE EVENT LABEL COLUMNS
# ==========================================

combined_df["event_label"] = "unlabelled"
combined_df["fault_type"] = "unknown"

# ==========================================
# 5. ASSIGN EVENT LABELS USING OBSERVATION IDs
# ==========================================

for _, event in event_info.iterrows():

    asset = event["asset"]

    start_id = event["event_start_id"]
    end_id = event["event_end_id"]

    event_label = event["event_label"]
    description = event["event_description"]

    # Select observations belonging to this asset and event ID range
    mask = (
        (combined_df["asset_id"] == asset) &
        (combined_df["id"] >= start_id) &
        (combined_df["id"] <= end_id)
    )

    if event_label == "normal":

        combined_df.loc[mask, "event_label"] = "normal"
        combined_df.loc[mask, "fault_type"] = "normal"

    elif event_label == "anomaly":

        combined_df.loc[mask, "event_label"] = "anomaly"
        combined_df.loc[mask, "fault_type"] = description

# ==========================================
# 6. EXAMINE LABEL DISTRIBUTION
# ==========================================

print("\nEvent label distribution:")
print(combined_df["event_label"].value_counts())

print("\nFault type distribution:")
print(combined_df["fault_type"].value_counts())

# ==========================================
# 7. SAVE LABELLED DATASET
# ==========================================

output_file = DATA_DIR / "labelled_scada_dataset.csv"

combined_df.to_csv(output_file, index=False)

print("\nLabelled dataset saved successfully!")
print("Saved to:", output_file)
# ==========================================
# 8. INVESTIGATE OVERLAPPING EVENT RANGES
# ==========================================

print("\n" + "=" * 60)
print("EVENT OVERLAP INVESTIGATION")
print("=" * 60)

from itertools import combinations

for asset in event_info["asset"].unique():

    asset_events = event_info[
        event_info["asset"] == asset
    ].reset_index(drop=True)

    print(f"\nASSET ID: {asset}")

    for (_, event1), (_, event2) in combinations(
        asset_events.iterrows(), 2
    ):

        overlap_start = max(
            event1["event_start_id"],
            event2["event_start_id"]
        )

        overlap_end = min(
            event1["event_end_id"],
            event2["event_end_id"]
        )

        if overlap_start <= overlap_end:

            overlap_count = overlap_end - overlap_start + 1

            print("\nOVERLAP FOUND")

            print(
                "Event 1:",
                event1["event_label"],
                "-",
                event1["event_description"]
            )

            print(
                "Event 2:",
                event2["event_label"],
                "-",
                event2["event_description"]
            )

            print("Overlapping observation IDs:", overlap_count)
            print("Overlap starts at:", overlap_start)
            print("Overlap ends at:", overlap_end)
            # ==========================================
# 9. INVESTIGATE CONFLICTING EVENT LABELS
# ==========================================

print("\n" + "=" * 60)
print("SCADA LABEL CONFLICT REPORT")
print("=" * 60)

for asset in event_info["asset"].unique():

    asset_events = event_info[
        event_info["asset"] == asset
    ]

    asset_data = combined_df[
        combined_df["asset_id"] == asset
    ]

    conflicting_ids = []

    for observation_id in asset_data["id"]:

        matching_events = asset_events[
            (asset_events["event_start_id"] <= observation_id) &
            (asset_events["event_end_id"] >= observation_id)
        ]

        if len(matching_events) > 1:

            conflicting_ids.append(observation_id)

    print(f"\nAsset ID: {asset}")
    print("Total observations:", len(asset_data))
    print("Observations with multiple event records:",
          len(conflicting_ids))

    if conflicting_ids:

        sample_id = conflicting_ids[0]

        print("Example conflicting observation ID:", sample_id)

        print("\nEvents associated with this observation:")

        matching_events = asset_events[
            (asset_events["event_start_id"] <= sample_id) &
            (asset_events["event_end_id"] >= sample_id)
        ]

        print(
            matching_events[
                ["event_label", "event_description",
                 "event_start_id", "event_end_id"]
            ].to_string(index=False)
        )
import pandas as pd

df = pd.read_csv("scada_data/0.csv", sep=";")

df["timestamp"] = pd.to_datetime(df["timestamp"])

print("\nChecking asset 0 event alignment")

events = pd.read_csv("scada_data/event_info.csv", sep=";")

asset_events = events[events["asset"] == 0]

for _, event in asset_events.iterrows():

    start_time = pd.to_datetime(event["event_start"])
    end_time = pd.to_datetime(event["event_end"])

    timestamp_rows = df[
        (df["timestamp"] >= start_time) &
        (df["timestamp"] <= end_time)
    ]

    start_id = event["event_start_id"]
    end_id = event["event_end_id"]

    id_rows = df[
        (df["id"] >= start_id) &
        (df["id"] <= end_id)
    ]

    print("\nEvent:", event["event_description"])
    print("Label:", event["event_label"])

    print("Timestamp-based first and last IDs:")
    if not timestamp_rows.empty:
        print(
            timestamp_rows["id"].iloc[0],
            "to",
            timestamp_rows["id"].iloc[-1]
        )
    else:
        print("No matching timestamps")

    print("Event table ID range:", start_id, "to", end_id)

    print("Timestamp-based observations:", len(timestamp_rows))
    print("ID-based observations:", len(id_rows)) 
import pandas as pd

df = pd.read_csv("scada_data/0.csv", sep=";")

print("\nCOLUMN NAMES IN 0.csv:")
print(df.columns.tolist())

print("\nFIRST FIVE ROWS:")
print(df.head())         
import pandas as pd

df = pd.read_csv("scada_data/0.csv", sep=";")

print("\nCOLUMN NAMES IN 0.csv:")
print(df.columns.tolist())

print("\nFIRST FIVE ROWS:")
print(df.head())  