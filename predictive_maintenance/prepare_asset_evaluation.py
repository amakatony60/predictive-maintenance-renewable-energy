
import pandas as pd

# Load labelled SCADA data
data = pd.read_csv(
    "scada_data/labelled_scada_dataset_v2.csv"
)

# Keep assets 0 and 10
data = data[data["asset_id"].isin([0, 10])].copy()

# Keep only labelled observations
data = data[
    data["event_label"].isin(["normal", "anomaly"])
].copy()

# Separate training and prediction periods
train = data[data["train_test"] == "train"]
prediction = data[data["train_test"] == "prediction"]

print("ASSET-SPECIFIC DATASET SUMMARY")
print("=" * 50)

print("Training observations:", len(train))
print("Prediction observations:", len(prediction))

print("\nTraining label distribution:")
print(train["event_label"].value_counts())

print("\nPrediction label distribution:")
print(prediction["event_label"].value_counts())

print("\nDistribution by asset:")
print(
    pd.crosstab(
        [data["asset_id"], data["train_test"]],
        data["event_label"]
    )
)
