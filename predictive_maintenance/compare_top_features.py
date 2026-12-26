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

print("\nNORMAL VS ANOMALY FEATURE COMPARISON")
print("=" * 75)

comparison = df.groupby("target")[features].mean().T

comparison.columns = ["Normal", "Anomaly"]

comparison["Difference"] = (
    comparison["Anomaly"] - comparison["Normal"]
)

print(comparison.round(3).to_string())

print("\nTarget mapping: 0 = Normal, 1 = Anomaly")