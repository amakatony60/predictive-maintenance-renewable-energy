
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix
)

# Load the original labelled dataset
data = pd.read_csv("scada_data/labelled_scada_dataset_v2.csv")

# Extract prediction-period observations
metadata = data[
    (data["train_test"] == "prediction") &
    (data["event_label"].isin(["normal", "anomaly"]))
].copy()

# Load the prediction dataset
prediction = pd.read_csv("model_data/prediction_data_average.csv")

# Load trained model
model = joblib.load("wind_turbine_scada_model.pkl")

# Confirm that the rows align
print("Metadata rows:", len(metadata))
print("Prediction rows:", len(prediction))

# Make predictions
X = prediction.drop(columns=["target"])
metadata["predicted"] = model.predict(X)

# Display performance by asset
print("\nPERFORMANCE BY ASSET")
print("=" * 55)

for asset in sorted(metadata["asset_id"].unique()):

    group = metadata[metadata["asset_id"] == asset]

    print(f"\nAsset: {asset}")
    print("Observations:", len(group))
    print("Actual labels:")
    print(group["event_label"].value_counts().to_string())

    actual = (group["event_label"] == "anomaly").astype(int)
    predicted = group["predicted"]

    print("\nConfusion matrix:")
    print(confusion_matrix(actual, predicted, labels=[0, 1]))

    print(
        "Accuracy:",
        round(accuracy_score(actual, predicted), 4)
    )

    print(
        "Anomaly precision:",
        round(precision_score(actual, predicted, zero_division=0), 4)
    )

    print(
        "Anomaly recall:",
        round(recall_score(actual, predicted, zero_division=0), 4)
    )

# Display performance by fault type
print("\n\nPERFORMANCE BY FAULT TYPE")
print("=" * 55)

anomalies = metadata[metadata["event_label"] == "anomaly"]

for fault in sorted(anomalies["fault_type"].unique()):

    group = anomalies[anomalies["fault_type"] == fault]

    print(f"\nFault type: {fault}")
    print("Observations:", len(group))
    print("Detected:", (group["predicted"] == 1).sum())
    print(
        "Detection rate:",
        round((group["predicted"] == 1).mean(), 4)
    )
