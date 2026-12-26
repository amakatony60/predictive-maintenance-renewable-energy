import pandas as pd

importance = pd.read_csv(
    "model_data/event_feature_importance.csv"
)

descriptions = pd.read_csv(
    "scada_data/feature_description.csv",
    sep=";"
)

print("\nTOP 15 FEATURES")
print("=" * 70)

print(importance.head(15).to_string(index=False))

print("\nFEATURE DESCRIPTION FILE COLUMNS")
print("=" * 70)

print(descriptions.columns.tolist())

print("\nFIRST 10 DESCRIPTION ROWS")
print("=" * 70)

print(descriptions.head(10).to_string(index=False))