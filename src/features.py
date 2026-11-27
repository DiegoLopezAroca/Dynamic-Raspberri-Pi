# src/features.py
import numpy as np

# Configuration constants
CLASSES = ["idle", "translate", "rotate", "raise"]
TARGET_SEQUENCE = ["translate", "rotate", "translate", "raise"]

SAMPLE_RATE_HZ = 25
WINDOW_SIZE = 25       # 1.0 seconds to 25 Hz
STEP_SIZE = 12         # 50% of the window size
MODEL_PATH = "models/classifier.joblib"

def create_windows(data: np.ndarray, window_size: int, step_size: int) -> list[np.ndarray]:
    """
    Create overlapping windows from the input data.
    args:
        data: (n_samples, n_features) array of raw accelerometer and gyroscope data.
        window_size: Size of each window (number of samples).
        step_size: Step size for creating overlapping windows (number of samples).
    returns:
        windows: List of (window_size, n_features) arrays representing overlapping windows.
    """
    windows = []
    # Create overlapping windows from the input data
    for start in range(0, len(data) - window_size + 1, step_size):
        end = start + window_size
        windows.append(data[start:end])
    return windows

# Feature extraction function
def extract_features(window: np.ndarray) -> np.ndarray:
    """
    Extract features from a window of raw accelerometer and gyroscope data.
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
        features.append(np.mean(axis_data))             # Mean
        features.append(np.std(axis_data))              # Standard Deviation
        features.append(np.min(axis_data))              # Minimum
        features.append(np.max(axis_data))              # Maximum
        features.append(np.sqrt(np.mean(axis_data**2))) # RMS
        features.append(np.sum(axis_data**2))           # Signal energy
        features.append(np.abs(np.mean(axis_data)))     # Mean absolute value
    return np.array(features)

def compute_magnitude(window: np.ndarray) -> np.ndarray:
    """
    Compute the magnitude of accelerometer and gyroscope data.
    args:
        window: (WINDOW_SIZE, 6) array of raw accelerometer and gyroscope data.
    returns:
        magnitudes: (WINDOW_SIZE, 2) array of magnitudes for accelerometer and gyroscope data.
    """
    acc_magnitude = np.sqrt(np.sum(window[:, :3]**2, axis=1))  # Magnitude of accelerometer data
    gyr_magnitude = np.sqrt(np.sum(window[:, 3:]**2, axis=1))  # Magnitude of gyroscope data
    return np.column_stack((acc_magnitude, gyr_magnitude))

def correlation_coefficient(window: np.ndarray) -> np.ndarray:
    """
    Compute the correlation coefficient between accelerometer and gyroscope data.
    args:
        window: (WINDOW_SIZE, 6) array of raw accelerometer and gyroscope data.
    returns:
        corr_coeff: (1, 1) array containing the correlation coefficient.
    """
    acc_data = window[:, :3]
    gyr_data = window[:, 3:]
    corr_matrix = np.corrcoef(acc_data.T, gyr_data.T)
    corr_coeff = corr_matrix[:3, 3:6].mean()  # Average correlation between accelerometer and gyroscope axes
    # Protect against NaN values in case of constant signals
    if np.isnan(corr_coeff):
        corr_coeff = 0.0
    return np.array([corr_coeff])

def frequency_domain_features(window: np.ndarray) -> np.ndarray:
    """
    Compute frequency domain features using FFT.
    args:
        window: (WINDOW_SIZE, 6) array of raw accelerometer and gyroscope data.
    returns:
        freq_features: (1, n) array of frequency domain features.
    """
    freq_features = []
    for i in range(window.shape[1]):
        axis_data = window[:, i]
        fft_values = np.fft.fft(axis_data)
        fft_magnitude = np.abs(fft_values)
        freq_features.append(np.mean(fft_magnitude))  # Mean of FFT magnitudes
        freq_features.append(np.std(fft_magnitude))   # Std of FFT magnitudes
        freq_features.append(np.max(fft_magnitude))   # Max of FFT magnitudes
    return np.array(freq_features)


def extract_all_features(window: np.ndarray) -> np.ndarray:
    """
    Extract all features from one sensor window.
    """
    # 42 temporal features: 7 statistics x 6 axes
    time_features = extract_features(window)

    # Calculate acceleration and gyroscope magnitudes
    magnitudes = compute_magnitude(window)

    # 14 magnitude features: 7 statistics x 2 magnitudes
    magnitude_features = extract_features(magnitudes)

    # 18 frequency-domain features: 3 x 6 axes
    freq_features = frequency_domain_features(window)

    # 1 correlation feature
    corr_coeff = correlation_coefficient(window)

    # Combine all features into one 1D vector
    all_features = np.concatenate((
        time_features,
        magnitude_features,
        freq_features,
        corr_coeff
    ))

    return all_features