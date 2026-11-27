import csv
import statistics
from pathlib import Path
import features
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.metrics import confusion_matrix
import joblib

# Dataset containers
X = []
y = []
groups = []

for file in sorted(Path("../data/train").rglob("*.csv")):
    with file.open("r", newline="") as f:
        rows = list(csv.DictReader(f))

        # Load data
        data = []
        for row in rows:
            data.append([
                float(row["acc_x"]),
                float(row["acc_y"]),
                float(row["acc_z"]),
                float(row["gyro_x"]),
                float(row["gyro_y"]),
                float(row["gyro_z"]),
            ])
        data = np.array(data)
        # Extract movement label from folder name
        label = file.parent.name

        # Divide recording into overlapping windows
        windows = features.create_windows(
            data,
            features.WINDOW_SIZE,
            features.STEP_SIZE
        )

        # Extract features from every window
        for window in windows:

            feature_vector = features.extract_all_features(window)

            X.append(feature_vector)
            y.append(label)
            groups.append(file.stem)

        print(
            f"{file.name}: "
            f"{len(windows)} windows, "
            f"label={label}"
        )

# Convert lists into NumPy arrays
X = np.array(X)
y = np.array(y)
groups = np.array(groups)

print("\n----- DATASET SUMMARY -----")

print("X shape:", X.shape)
print("y shape:", y.shape)

print("\nMovement distribution:")

for label in np.unique(y):
    print(f"{label}: {np.sum(y == label)} windows")

# Model training and evaluation
print("\n----- MODEL TRAINING AND EVALUATION -----")
model = RandomForestClassifier(n_estimators=100, random_state=42)

# Use GroupKFold for cross-validation
gkf = GroupKFold(n_splits=5)
scores = cross_val_score(model, X, y, cv=gkf, groups=groups)

print(f"\nCross-validation scores: {scores}")
print(f"Mean CV score: {statistics.mean(scores):.3f} (+/- {statistics.stdev(scores) * 2:.3f})")

# Confusion matrix
confusion_mat = confusion_matrix(y, model.fit(X, y).predict(X))
print("\nConfusion Matrix:")
print(confusion_mat)

# Train the model on the entire dataset
model.fit(X, y)

print("\nModel trained on the entire dataset.")

# Save the trained model
joblib.dump(model, "../models/trained_model.pkl")