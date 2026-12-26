
import pandas as pd
import joblib

model = joblib.load("wind_turbine_event_validation_model.pkl")

train = pd.read_csv("model_data/event_training_data.csv")
features = train.drop(columns=["target"]).columns

importance = pd.DataFrame({
    "feature": features,
    "importance": model.feature_importances_
})

importance = importance.sort_values(
    "importance", ascending=False
)

print("\nTOP 15 IMPORTANT FEATURES")
print("=" * 50)

print(importance.head(15).to_string(index=False))

print("\nFEATURE IMPORTANCE TOTAL:",
      round(importance["importance"].sum(), 4))

importance.to_csv(
    "model_data/event_feature_importance.csv",
    index=False
)

print("\nFeature importance saved.")
