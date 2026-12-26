
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

# Load datasets
train = pd.read_csv("model_data/training_data_average.csv")
prediction = pd.read_csv("model_data/prediction_data_average.csv")

# Separate features and target
X_train = train.drop(columns=["target"])
y_train = train["target"]

X_prediction = prediction.drop(columns=["target"])
y_prediction = prediction["target"]

# Create model
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

# Train model
print("Training Random Forest model...")
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_prediction)
probabilities = model.predict_proba(X_prediction)[:, 1]

# Evaluate model
print("\nMODEL EVALUATION")
print("-" * 45)

print("Accuracy:", round(accuracy_score(y_prediction, predictions), 4))

print("\nClassification Report:")
print(classification_report(
    y_prediction,
    predictions,
    target_names=["Normal", "Anomaly"]
))

print("Confusion Matrix:")
print(confusion_matrix(y_prediction, predictions))

print(
    "\nROC-AUC:",
    round(roc_auc_score(y_prediction, probabilities), 4)
)

# Save model
joblib.dump(model, "wind_turbine_scada_model.pkl")

print("\nModel saved as wind_turbine_scada_model.pkl")

# Display most important features
importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTOP 15 IMPORTANT FEATURES")
print(importance.head(15).to_string(index=False))
