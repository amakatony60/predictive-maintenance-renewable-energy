import pandas as pd

df = pd.read_csv(
    "scada_data/labelled_scada_dataset_v2.csv"
)

df["time_stamp"] = pd.to_datetime(df["time_stamp"])

features = [
    "sensor_41_avg",
    "sensor_38_avg",
    "sensor_39_avg",
    "sensor_40_avg",
    "sensor_13_avg",
    "sensor_14_avg",
    "sensor_12_avg"
]

events = {
    "Asset 0 Normal": {
        "asset": 0,
        "start": "2023-04-27 00:00:00",
        "end": "2023-05-11 23:59:59"
    },
    "Asset 0 Hydraulic": {
        "asset": 0,
        "start": "2023-06-10 11:40:00",
        "end": "2023-06-17 11:40:00"
    },
    "Asset 10 Normal": {
        "asset": 10,
        "start": "2023-04-27 00:00:00",
        "end": "2023-05-18 23:59:59"
    },
    "Asset 10 Hydraulic": {
        "asset": 10,
        "start": "2023-09-09 00:00:00",
        "end": "2023-09-16 00:00:00"
    }
}

for name, details in events.items():

    data = df[
        (df["asset_id"] == details["asset"]) &
        (df["time_stamp"] >= details["start"]) &
        (df["time_stamp"] <= details["end"])
    ]

    print(f"\n{name}")
    print("=" * 65)
    print("Observations:", len(data))

    print(
        data[features]
        .mean()
        .round(2)
        .to_string()
    )