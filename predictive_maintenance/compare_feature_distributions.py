import pandas as pd

df = pd.read_csv("model_data/event_training_data.csv")

features = [
    "sensor_41_avg",
    "sensor_40_avg",
    "sensor_39_avg",
    "sensor_14_avg",
    "sensor_38_avg",
    "sensor_13_avg",
    "sensor_36_avg",
    "sensor_43_avg",
    "wind_speed_3_min",
    "sensor_12_avg"
]

for feature in features:

    print(f"\n{feature}")
    print("=" * 65)

    result = df.groupby("target")[feature].agg(
        ["mean", "median", "std", "min", "max"]
    )

    result.index = ["Normal", "Anomaly"]

    print(result.round(3).to_string())