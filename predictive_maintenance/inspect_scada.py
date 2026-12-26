import pandas as pd
from pathlib import Path

# Locate the folder containing this Python script
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "scada_data"

# List of SCADA files
files = ["0.csv", "10.csv", "13.csv", "14.csv"]

# Load each turbine's dataset
datasets = []

for file in files:
    file_path = DATA_DIR / file

    df = pd.read_csv(file_path, sep=";")

    datasets.append(df)

    print("\n" + "=" * 50)
    print(f"FILE: {file}")
    print("=" * 50)

    print("Dataset shape:", df.shape)

    print("\nStatus categories:")
    print(df["status_type_id"].value_counts(dropna=False))

    print("\nTraining and prediction periods:")
    print(df["train_test"].value_counts(dropna=False))

# Combine the four datasets
scada = pd.concat(datasets, ignore_index=True)

print("\n" + "=" * 50)
print("COMBINED DATASET")
print("=" * 50)

print("Total observations:", len(scada))

print("\nOverall status categories:")
print(scada["status_type_id"].value_counts(dropna=False))

print("\nOverall training/prediction distribution:")
print(scada["train_test"].value_counts(dropna=False))

# Load event information
event_info = pd.read_csv(DATA_DIR / "event_info.csv", sep=";")

print("\n" + "=" * 50)
print("EVENT INFORMATION")
print("=" * 50)

print("Event dataset shape:", event_info.shape)

print("\nEvent labels:")
print(event_info["event_label"].value_counts(dropna=False))

print("\nEvent information columns:")
print(event_info.columns.tolist())

print("\nFirst five event records:")
print(event_info.head())
# Investigate status categories

print("\n" + "=" * 50)
print("STATUS CATEGORY INVESTIGATION")
print("=" * 50)

print("\nStatus categories by turbine:")

for file, df in zip(files, datasets):

    print(f"\nTurbine file: {file}")

    print(
        df.groupby("status_type_id")["train_test"]
        .value_counts()
        .unstack(fill_value=0)
    )

# Examine unique status values
print("\nUnique status IDs:")

print(sorted(scada["status_type_id"].dropna().unique()))

# Examine event descriptions
print("\nRecorded event descriptions:")

print(
    event_info[
        ["asset", "event_label", "event_description"]
    ].to_string(index=False)
)
# Inspect sensor measurements

print("\n" + "=" * 50)
print("SENSOR FEATURE INVESTIGATION")
print("=" * 50)

# Display all available columns
print("\nAll dataset columns:")

for column in scada.columns:
    print(column)

# Display numerical statistics
print("\nNumerical feature statistics:")

print(scada.describe().T)

# Check missing values
print("\nMissing values per column:")

missing_values = scada.isnull().sum()

print(
    missing_values[missing_values > 0]
    .sort_values(ascending=False)
)
# Examine sensor descriptions

print("\n" + "=" * 50)
print("SENSOR DESCRIPTION REFERENCE")
print("=" * 50)

feature_info = pd.read_csv(
    DATA_DIR / "feature_description.csv",
    sep=";"
)

print("\nFeature description shape:")
print(feature_info.shape)

print("\nFeature description columns:")
print(feature_info.columns.tolist())

print("\nComplete feature descriptions:")
print(feature_info.to_string(index=False))
# ==========================================
# TURBINE AND EVENT MAPPING
# ==========================================

print("\n" + "=" * 50)
print("TURBINE AND TIMESTAMP INVESTIGATION")
print("=" * 50)

for i, df in enumerate(datasets):

    print(f"\nDATASET {i + 1}")

    print("Asset IDs:")
    print(df["asset_id"].unique())

    print("First timestamp:")
    print(df["time_stamp"].min())

    print("Last timestamp:")
    print(df["time_stamp"].max())


# ==========================================
# EVENT TIMELINE
# ==========================================

print("\n" + "=" * 50)
print("COMPLETE EVENT INFORMATION")
print("=" * 50)

event_info = pd.read_csv(
    DATA_DIR / "event_info.csv",
    sep=";"
)

print(event_info.to_string(index=False))
# ==========================================
# MATCH EVENTS WITH SCADA DATA
# ==========================================

print("\n" + "=" * 60)
print("EVENT AND SCADA DATA MATCHING")
print("=" * 60)

event_info = pd.read_csv(
    DATA_DIR / "event_info.csv",
    sep=";"
)

for filename, asset_id in [
    ("0.csv", 0),
    ("10.csv", 10),
    ("13.csv", 21),
    ("14.csv", 13)
]:

    df = pd.read_csv(
        DATA_DIR / filename,
        sep=";"
    )

    df["time_stamp"] = pd.to_datetime(df["time_stamp"])

    print(f"\nTURBINE FILE: {filename}")
    print(f"ASSET ID: {asset_id}")

    asset_events = event_info[
        event_info["asset"] == asset_id
    ]

    for _, event in asset_events.iterrows():

        start = pd.to_datetime(event["event_start"])
        end = pd.to_datetime(event["event_end"])

        event_data = df[
            (df["time_stamp"] >= start) &
            (df["time_stamp"] <= end)
        ]

        print("\nEvent:", event["event_label"])
        print("Description:", event["event_description"])
        print("Start:", start)
        print("End:", end)
        print("Matching observations:", len(event_data))
        # ==========================================
# EVENT ID INVESTIGATION
# ==========================================

print("\n" + "=" * 60)
print("EVENT ID AND SCADA DATA INVESTIGATION")
print("=" * 60)

event_info = pd.read_csv(
    DATA_DIR / "event_info.csv",
    sep=";"
)

for filename in ["0.csv", "10.csv", "13.csv", "14.csv"]:

    df = pd.read_csv(
        DATA_DIR / filename,
        sep=";"
    )

    asset_id = df["asset_id"].iloc[0]

    print(f"\nFILE: {filename}")
    print(f"ASSET ID: {asset_id}")

    print("Minimum observation ID:", df["id"].min())
    print("Maximum observation ID:", df["id"].max())

    asset_events = event_info[
        event_info["asset"] == asset_id
    ]

    for _, event in asset_events.iterrows():

        print("\nEvent:", event["event_description"])
        print("Event label:", event["event_label"])

        print(
            "Event start ID:",
            event["event_start_id"]
        )

        print(
            "Event end ID:",
            event["event_end_id"]
        )

        matching_ids = df[
            (df["id"] >= event["event_start_id"]) &
            (df["id"] <= event["event_end_id"])
        ]

        print(
            "Matching observations by ID:",
            len(matching_ids)
        )
        # ==========================================
# CHECK EVENT ID UNIQUENESS AND ALIGNMENT
# ==========================================

print("\n" + "=" * 60)
print("EVENT ID ALIGNMENT CHECK")
print("=" * 60)

for filename in ["0.csv", "10.csv", "13.csv", "14.csv"]:

    df = pd.read_csv(DATA_DIR / filename, sep=";")

    print(f"\nFILE: {filename}")

    print("Total observations:", len(df))

    print("Unique observation IDs:", df["id"].nunique())

    print("Duplicate observation IDs:",
          df["id"].duplicated().sum())

    print("First five IDs:")
    print(df["id"].head().tolist())

    print("Last five IDs:")
    print(df["id"].tail().tolist())

    print("Are IDs in ascending order?",
          df["id"].is_monotonic_increasing)