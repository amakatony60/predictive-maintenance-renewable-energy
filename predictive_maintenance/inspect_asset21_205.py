import pandas as pd

data = pd.read_csv("scada_data/labelled_scada_dataset_v2.csv")

data["time_stamp"] = pd.to_datetime(data["time_stamp"])

asset21 = data[
    (data["asset_id"] == 21) &
    (
        (data["sensor_13_avg"] == 205) |
        (data["sensor_14_avg"] == 205)
    )
].copy()

columns = [
    "time_stamp",
    "event_label",
    "fault_type",
    "sensor_13_avg",
    "sensor_14_avg",
    "sensor_11_avg",
    "sensor_12_avg"
]

print("ASSET 21: ALL 205°C READINGS")
print("=" * 70)

print(asset21[columns].to_string(index=False))

print("\nTIMESTAMP RANGE")
print("First:", asset21["time_stamp"].min())
print("Last:", asset21["time_stamp"].max())

print("\nREADING COUNTS BY SENSOR")
print("Sensor 13:", (asset21["sensor_13_avg"] == 205).sum())
print("Sensor 14:", (asset21["sensor_14_avg"] == 205).sum())