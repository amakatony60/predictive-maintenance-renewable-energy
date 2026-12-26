import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

# Load dataset
data = pd.read_csv("wind_turbine_dataset.csv")

# Select features
features = [
    "wind_speed",
    "rotor_speed",
    "power_output",
    "temperature",
    "vibration",
    "current"
]

X = data[features]
y = data["condition"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Load trained model
model = joblib.load("wind_turbine_model.pkl")

# Make predictions
predictions = model.predict(X_test)

# Generate confusion matrix
cm = confusion_matrix(
    y_test,
    predictions,
    labels=["Bearing Fault", "Gearbox Fault", "Normal"]
)

# Display confusion matrix
plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Bearing Fault", "Gearbox Fault", "Normal"],
    yticklabels=["Bearing Fault", "Gearbox Fault", "Normal"]
)

plt.xlabel("Predicted Condition")
plt.ylabel("Actual Condition")
plt.title("Wind Turbine Fault Classification Confusion Matrix")

plt.tight_layout()
plt.show()

print("Confusion Matrix:")
print(cm)