import pandas as pd

data = pd.read_csv("scada_data/labelled_scada_dataset_v2.csv")

data["time_stamp"] = pd.to_datetime(data["time_stamp"])

sensors = ["sensor_13_avg", "sensor_14_avg"]

for sensor in sensors:

    print(f"\n{'=' * 60}")
    print(f"CONTINUOUS 205°C BLOCKS: {sensor}")
    print("=" * 60)

    for asset in [10, 21]:

        subset = data[
            (data["asset_id"] == asset) &
            (data[sensor] == 205)
        ].sort_values("time_stamp").copy()

        if subset.empty:
            continue

        # A new block begins when consecutive readings
        # are more than 10 minutes apart.
        subset["time_gap"] = subset["time_stamp"].diff()

        subset["block"] = (
            subset["time_gap"] > pd.Timedelta(minutes=10)
        ).cumsum()

        blocks = subset.groupby("block").agg(
            start=("time_stamp", "min"),
            end=("time_stamp", "max"),
            readings=("time_stamp", "count")
        )

        print(f"\nAsset {asset}")
        print(blocks.to_string(index=False))