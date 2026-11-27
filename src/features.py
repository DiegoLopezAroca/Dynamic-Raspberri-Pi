# src/features.py
import numpy as np

# Configuration constants
CLASSES = ["idle", "translate", "rotate", "raise"]
TARGET_SEQUENCE = ["translate", "rotate", "translate", "raise"]

SAMPLE_RATE_HZ = 50
WINDOW_SIZE = 34       # 1.0 seconds to 50 Hz
STEP_SIZE = 17         # 50% of the window size
MODEL_PATH = "models/classifier.joblib"

# Feature extraction function
def extract_features(window: np.ndarray) -> np.ndarray:
    """
    We receive a window of shape (WINDOW_SIZE, 6) -> [ax, ay, az, gx, gy, gz]
    and return a 1D feature vector.
    """
    # We will implement here mean, std, min, max, RMS, magnitudes, etc.
    features = []
    for i in range(window.shape[1]):
        axis_data = window[:, i]
        features.append(np.mean(axis_data))  # Mean
        features.append(np.std(axis_data))   # Standard Deviation
        features.append(np.min(axis_data))   # Minimum
        features.append(np.max(axis_data))   # Maximum
        features.append(np.sqrt(np.mean(axis_data**2)))  # RMS
    return np.array(features)