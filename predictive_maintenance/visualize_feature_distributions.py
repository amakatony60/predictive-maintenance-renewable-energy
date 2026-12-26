import pandas as pd

data = pd.read_csv("scada_data/labelled_scada_dataset_v2.csv")

data["time_stamp"] = pd.to_datetime(data["time_stamp"])

data = data[
    (data["asset_id"] == 10) &
    (data["time_stamp"] >= "2023-01-27 09:30:00") &
    (data["time_stamp"] <= "2023-01-27 14:00:00")
].copy()

columns = [
    "time_stamp",
    "event_label",
    "sensor_13_avg",
    "sensor_14_avg",
    "sensor_11_avg",
    "sensor_12_avg"
]

print("ASSET 10: SENSOR TEMPERATURE TRANSITION")
print(data[columns].to_string(index=False))