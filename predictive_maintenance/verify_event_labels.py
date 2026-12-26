import pandas as pd

df = pd.read_csv(
    "scada_data/labelled_scada_dataset_v2.csv"
)

events = pd.read_csv(
    "scada_data/event_info.csv",
    sep=";"
)

selected_events = [
    (0, 73),
    (10, 42),
    (0, 24)
]

df["time_stamp"] = pd.to_datetime(df["time_stamp"])

events["event_start"] = pd.to_datetime(
    events["event_start"]
)

events["event_end"] = pd.to_datetime(
    events["event_end"]
)

print("\nDIRECT EVENT LABEL VERIFICATION")
print("=" * 65)

for asset, event_id in selected_events:

    event = events[
        (events["asset"] == asset) &
        (events["event_id"] == event_id)
    ].iloc[0]

    start = event["event_start"]
    end = event["event_end"]

    matched = df[
        (df["asset_id"] == asset) &
        (df["time_stamp"] >= start) &
        (df["time_stamp"] <= end)
    ]

    print(f"\nAsset: {asset}")
    print(f"Event ID: {event_id}")
    print(f"Recorded label: {event['event_label']}")
    print(f"Description: {event['event_description']}")
    print(f"Observations: {len(matched)}")

    print("\nActual labels in dataset:")

    print(
        matched["event_label"]
        .value_counts()
        .to_string()
    )

    print("\nTarget labels:")

    print(
        matched["target"].value_counts().to_string()
        if "target" in matched.columns
        else "No target column"
    )