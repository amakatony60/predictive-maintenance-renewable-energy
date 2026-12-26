
import pandas as pd
import joblib

from sklearn.metrics import confusion_matrix, classification_report

# Load cleaned model and data
model = joblib.load("wind_turbine_scada_model_205clean.pkl")

data = pd.read_csv("scada_data/labelled_scada_dataset_v2.csv")
prediction = pd.read_csv("model_data/prediction_data_205clean.csv")

# Recover prediction rows in their original order
prediction_rows = data[
    (data["event_label"].isin(["normal", "anomaly"])) &
    (data["train_test"] == "prediction")
].copy()

# Confirm row alignment
assert len(prediction_rows) == len(prediction)

# Make predictions
X = prediction.drop(columns=["target"])
prediction_rows["predicted"] = model.predict(X)

print("ASSET-LEVEL EVALUATION: 205°C CLEANED MODEL")
print("=" * 60)

for asset in sorted(prediction_rows["asset_id"].unique()):

    subset = prediction_rows[
        prediction_rows["asset_id"] == asset
    ]

    actual = subset["event_label"].map({
        "normal": 0,
        "anomaly": 1
    })

    predicted = subset["predicted"]

    print(f"\nASSET {asset}")
    print("Observations:", len(subset))
    print("Actual labels:")
    print(subset["event_label"].value_counts().to_string())

    print("\nConfusion matrix:")
    print(confusion_matrix(actual, predicted, labels=[0, 1]))

    print("\nClassification report:")
    print(classification_report(
        actual,
        predicted,
        labels=[0, 1],
        target_names=["Normal", "Anomaly"],
        zero_division=0
    ))
