
import pandas as pd

data = pd.read_csv(
    "scada_data/labelled_scada_dataset_v2.csv"
)

data = data[
    (data["asset_id"].isin([0, 10])) &
    (data["event_label"].isin(["normal", "anomaly"]))
].copy()

data["time_stamp"] = pd.to_datetime(data["time_stamp"])

for asset in [0, 10]:
    print(f"\nASSET {asset}")
    print("=" * 55)

    group = data[data["asset_id"] == asset]

    print("First timestamp:", group["time_stamp"].min())
    print("Last timestamp:", group["time_stamp"].max())

    print("\nLabel distribution by month:")

    group["month"] = group["time_stamp"].dt.to_period("M")

    print(
        pd.crosstab(
            group["month"],
            group["event_label"]
        ).to_string()
    )
