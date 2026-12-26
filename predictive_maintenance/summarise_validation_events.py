
import pandas as pd

df = pd.read_csv("scada_data/labelled_scada_dataset_v2.csv")
df["time_stamp"] = pd.to_datetime(df["time_stamp"])

events = pd.read_csv("scada_data/event_info.csv", sep=";")
events = events[events["asset"].isin([0, 10])].copy()

events["event_start"] = pd.to_datetime(events["event_start"])
events["event_end"] = pd.to_datetime(events["event_end"])

print("\nEVENT-LEVEL DATA AVAILABILITY")
print("=" * 100)

for _, event in events.sort_values(
    ["asset", "event_start"]
).iterrows():

    matching = df[
        (df["asset_id"] == event["asset"]) &
        (df["time_stamp"] >= event["event_start"]) &
        (df["time_stamp"] <= event["event_end"])
    ]

    print(
        f"\nAsset: {event['asset']} | "
        f"Event ID: {event['event_id']} | "
        f"{event['event_description'] if pd.notna(event['event_description']) else 'Normal'}"
    )

    print("Event type:", event["event_label"])
    print("Observations:", len(matching))

    if len(matching) > 0:
        print("Training/prediction distribution:")
        print(matching["train_test"].value_counts().to_dict())

        print("First reading:", matching["time_stamp"].min())
        print("Last reading:", matching["time_stamp"].max())
