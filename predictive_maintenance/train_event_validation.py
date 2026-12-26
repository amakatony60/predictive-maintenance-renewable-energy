
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

# Load prepared datasets
train = pd.read_csv("model_data/event_training_data.csv")
validation = pd.read_csv("model_data/event_validation_data.csv")

X_train = train.drop(columns=["target"])
y_train = train["target"]

X_val = validation.drop(columns=["target"])
y_val = validation["target"]

# Train Random Forest
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

print("Training event-based validation model...")

model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_val)
probabilities = model.predict_proba(X_val)[:, 1]

# Evaluation
print("\nEVENT-BASED VALIDATION RESULTS")
print("=" * 55)

print("\nAccuracy:", round(accuracy_score(y_val, predictions), 4))

print("\nClassification Report:")
print(classification_report(
    y_val,
    predictions,
    target_names=["Normal", "Anomaly"]
))

print("Confusion Matrix:")
print(confusion_matrix(y_val, predictions))

print("\nROC-AUC:", round(
    roc_auc_score(y_val, probabilities), 4
))

# Save model
joblib.dump(model, "wind_turbine_event_validation_model.pkl")

print("\nModel saved successfully.")
