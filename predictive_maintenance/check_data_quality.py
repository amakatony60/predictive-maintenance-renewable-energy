
import pandas as pd
import numpy as np

# Load prepared datasets
train = pd.read_csv("model_data/training_data.csv")
prediction = pd.read_csv("model_data/prediction_data.csv")

datasets = {
    "Training": train,
    "Prediction": prediction
}

for name, data in datasets.items():

    print("\n" + "=" * 55)
    print(name.upper(), "DATA QUALITY REPORT")
    print("=" * 55)

    features = data.drop(columns=["target"])

    # 1. Missing values
    missing = features.isnull().sum()
    print("\nTotal missing values:", missing.sum())
    print("Features containing missing values:")
    print(missing[missing > 0].sort_values(ascending=False))

    # 2. Infinite values
    numeric = features.select_dtypes(include=np.number)
    infinite = np.isinf(numeric).sum()

    print("\nTotal infinite values:", infinite.sum())

    # 3. Constant features
    constant = numeric.columns[numeric.nunique() <= 1].tolist()

    print("\nConstant features:", constant)
    print("Number of constant features:", len(constant))

    # 4. Statistical summary
    print("\nFeature statistics:")
    print(numeric.describe().T[
        ["mean", "std", "min", "max"]
    ].to_string())

print("\nDATA QUALITY INSPECTION COMPLETE")
