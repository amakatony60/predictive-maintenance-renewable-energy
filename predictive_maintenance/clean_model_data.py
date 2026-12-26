
import pandas as pd
from pathlib import Path
from sklearn.impute import SimpleImputer

# 1. Load training and prediction datasets
train = pd.read_csv("model_data/training_data.csv")
prediction = pd.read_csv("model_data/prediction_data.csv")

# 2. Separate features and targets
X_train = train.drop(columns=["target"])
y_train = train["target"]

X_prediction = prediction.drop(columns=["target"])
y_prediction = prediction["target"]

# 3. Remove constant features
constant_features = [
    "sensor_46",
    "sensor_49"
]

X_train = X_train.drop(columns=constant_features)
X_prediction = X_prediction.drop(columns=constant_features)

# 4. Replace infinite values with missing values
X_train = X_train.replace([float("inf"), float("-inf")], float("nan"))
X_prediction = X_prediction.replace([float("inf"), float("-inf")], float("nan"))

# 5. Impute missing values using training medians
imputer = SimpleImputer(strategy="median")

X_train_clean = pd.DataFrame(
    imputer.fit_transform(X_train),
    columns=X_train.columns
)

X_prediction_clean = pd.DataFrame(
    imputer.transform(X_prediction),
    columns=X_prediction.columns
)

# 6. Save cleaned datasets
output_folder = Path("model_data")
output_folder.mkdir(exist_ok=True)

X_train_clean.assign(target=y_train.reset_index(drop=True)).to_csv(
    output_folder / "training_data_clean.csv",
    index=False
)

X_prediction_clean.assign(target=y_prediction.reset_index(drop=True)).to_csv(
    output_folder / "prediction_data_clean.csv",
    index=False
)

# 7. Display results
print("DATA CLEANING COMPLETE")
print("-" * 40)

print("Original features:", train.shape[1] - 1)
print("Features removed:", len(constant_features))
print("Remaining features:", X_train_clean.shape[1])

print("Training observations:", len(X_train_clean))
print("Prediction observations:", len(X_prediction_clean))

print("\nRemaining missing values:")
print("Training:", X_train_clean.isnull().sum().sum())
print("Prediction:", X_prediction_clean.isnull().sum().sum())

print("\nCleaned datasets saved successfully.")
