
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

# Load cleaned datasets
train = pd.read_csv("model_data/training_data_205clean.csv")
prediction = pd.read_csv("model_data/prediction_data_205clean.csv")

X_train = train.drop(columns=["target"])
y_train = train["target"]

X_prediction = prediction.drop(columns=["target"])
y_prediction = prediction["target"]

# Use the same model configuration as the original baseline
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

# Train
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_prediction)
probabilities = model.predict_proba(X_prediction)[:, 1]

# Evaluate
print("RANDOM FOREST - 205°C CLEANED DATA")
print("=" * 50)

print("\nAccuracy:", round(
    accuracy_score(y_prediction, predictions), 4
))

print("\nClassification Report:")
print(classification_report(
    y_prediction,
    predictions,
    target_names=["Normal", "Anomaly"]
))

print("Confusion Matrix:")
print(confusion_matrix(y_prediction, predictions))

print("\nROC-AUC:", round(
    roc_auc_score(y_prediction, probabilities), 4
))

# Feature importance
importance = pd.Series(
    model.feature_importances_,
    index=X_train.columns
).sort_values(ascending=False)

print("\nTOP 15 IMPORTANT FEATURES")
print(importance.head(15).to_string())

# Save model
import joblib

joblib.dump(
    model,
    "wind_turbine_scada_model_205clean.pkl"
)

print("\nModel saved successfully.")
