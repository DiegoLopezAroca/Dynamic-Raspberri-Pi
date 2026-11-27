
import time
from collections import deque
from pathlib import Path

import joblib
import numpy as np
from sense_hat import SenseHat

import features


def main():
    # Load the trained model
    model_path = Path("models/trained_model.pkl")

    if not model_path.exists():
        print(f"Error: Model not found at {model_path}")
        print("Run train.py first.")
        return

    model = joblib.load(model_path)

    # Initialize the Sense HAT
    sense = SenseHat()

    # Buffer for the latest sensor readings
    buffer = deque(maxlen=features.WINDOW_SIZE)

    # Sampling configuration
    period = 1.0 / features.SAMPLE_RATE_HZ
    total_samples = 0

    print("\n----- LIVE MOVEMENT DETECTION -----")
    print("Move the Raspberry Pi to detect movements.")
    print("Press Ctrl+C to stop.\n")

    next_tick = time.monotonic()

    try:
        while True:
            # Read accelerometer and gyroscope
            acc = sense.get_accelerometer_raw()
            gyr = sense.get_gyroscope_raw()

            # Combine the six sensor axes
            sample = [
                acc["x"], acc["y"], acc["z"],
                gyr["x"], gyr["y"], gyr["z"]
            ]

            buffer.append(sample)
            total_samples += 1

            # Predict when a complete window is available.
            # Then predict again every STEP_SIZE samples.
            if (
                len(buffer) == features.WINDOW_SIZE
                and (total_samples - features.WINDOW_SIZE)
                % features.STEP_SIZE == 0
            ):
                window = np.array(buffer)

                # Extract the same features used during training
                feature_vector = features.extract_all_features(window)

                # Make prediction
                prediction = model.predict(
                    feature_vector.reshape(1, -1) # we reshape because the model expects a 2D array (n_samples, n_features)
                )[0]

                # Get prediction probabilities
                probabilities = model.predict_proba(
                    feature_vector.reshape(1, -1)
                )[0]

                confidence = np.max(probabilities) * 100

                print(
                    f"Movement: {prediction:<10} "
                    f"Confidence: {confidence:.1f}%"
                )

            # Maintain the target sampling rate
            next_tick += period
            sleep_time = next_tick - time.monotonic()

            if sleep_time > 0:
                time.sleep(sleep_time)

    except KeyboardInterrupt:
        print("\nLive detection stopped.")


if __name__ == "__main__":
    main()
