
import pandas as pd

# Read the file using its actual separator
events = pd.read_csv("scada_data/event_info.csv", sep=";")

# Keep only Assets 0 and 10
events = events[events["asset"].isin([0, 10])].copy()

# Convert event dates
events["event_start"] = pd.to_datetime(events["event_start"])
events["event_end"] = pd.to_datetime(events["event_end"])

# Sort chronologically
events = events.sort_values(["asset", "event_start"])

print("\nORIGINAL EVENT RECORDS — ASSETS 0 AND 10")
print("=" * 100)

print(
    events[
        [
            "asset",
            "event_id",
            "event_label",
            "event_description",
            "event_start",
            "event_end"
        ]
    ].to_string(index=False)
)
