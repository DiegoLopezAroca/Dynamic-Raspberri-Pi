# src/features.py
import numpy as np

# Configuration constants
CLASSES = ["idle", "translate", "rotate", "raise"]
TARGET_SEQUENCE = ["translate", "rotate", "translate", "raise"]

SAMPLE_RATE_HZ = 50
WINDOW_SIZE = 50       # 1.0 seconds to 50 Hz
STEP_SIZE = 25         # 50% of the window size
MODEL_PATH = "models/classifier.joblib"

# Feature extraction function
def extract_features(window: np.ndarray) -> np.ndarray:
    """
    We receive a window of shape (WINDOW_SIZE, 6) -> [ax, ay, az, gx, gy, gz]
    and return a 1D feature vector.
    """
    # We will implement here mean, std, min, max, RMS, magnitudes, etc.
    raise NotImplementedError