# src/features.py
import numpy as np

# Configuration constants
CLASSES = ["idle", "translate", "rotate", "raise"]
TARGET_SEQUENCE = ["translate", "rotate", "translate", "raise"]

SAMPLE_RATE_HZ = 50
WINDOW_SIZE = 50       # 1.0 segundo a 50 Hz
STEP_SIZE = 25         # 50% de solapamiento
MODEL_PATH = "models/classifier.joblib"

# Feature extraction function
def extract_features(window: np.ndarray) -> np.ndarray:
    """
    Recibe una ventana de forma (WINDOW_SIZE, 6) -> [ax, ay, az, gx, gy, gz]
    y devuelve un vector 1D de características.
    """
    # Persona A implementará aquí media, std, min, max, RMS, magnitudes, etc.
    raise NotImplementedError