
import pandas as pd

data = pd.read_csv(
    "scada_data/labelled_scada_dataset_v2.csv"
)

# Keep only labelled observations
data = data[
    data["event_label"].isin(["normal", "anomaly"])
]

print("LABEL DISTRIBUTION BY ASSET AND DATA SPLIT")
print("=" * 65)

result = pd.crosstab(
    [data["asset_id"], data["train_test"]],
    data["event_label"]
)

print(result.to_string())

print("\nTOTAL OBSERVATIONS PER ASSET")
print("=" * 65)

print(
    data.groupby("asset_id")["event_label"]
    .value_counts()
    .to_string()
)
