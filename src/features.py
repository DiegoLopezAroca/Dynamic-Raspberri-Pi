# src/features.py
import numpy as np

# Configuration constants
CLASSES = ["idle", "translate", "rotate", "raise"]
TARGET_SEQUENCE = ["translate", "rotate", "translate", "raise"]

SAMPLE_RATE_HZ = 25
WINDOW_SIZE = 25       # 1.0 seconds to 50 Hz
STEP_SIZE = 12         # 50% of the window size
MODEL_PATH = "models/classifier.joblib"

# Feature extraction function
def extract_features(window: np.ndarray) -> np.ndarray:
    """
    args:
        window: (1, 6) array of raw accelerometer and gyroscope data.
        A 2D numpy array of shape (WINDOW_SIZE, 6) containing raw accelerometer and gyroscope data.
        The first three columns correspond to accelerometer readings (ax, ay, az),
        and the last three columns correspond to gyroscope readings (gx, gy, gz).
    returns:
        features: (1, n) array of extracted features.
        A 1D numpy array containing the extracted features for the given window.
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