import time
from collections import deque
from pathlib import Path

import joblib
import numpy as np
from sense_hat import SenseHat

import features

SEQUENCE = ["translate", "rotate", "translate", "raise"]
IGNORE_LABELS = {"idle", "stationary", "none"}  # Adjust if your classes use another rest name


def main():
    model_path = Path("models/trained_model.pkl")

    if not model_path.exists():
        print(f"Error: Model not found at {model_path}")
        print("Run train.py first.")
        return

    model = joblib.load(model_path)
    sense = SenseHat()

    buffer = deque(maxlen=features.WINDOW_SIZE)
    period = 1.0 / features.SAMPLE_RATE_HZ
    total_samples = 0

    step_index = 0
    last_accepted_prediction = None

    print("\n----- LIVE SEQUENCE DETECTION -----")
    print("Expected sequence:", " -> ".join(SEQUENCE))
    print("Press Ctrl+C to stop.\n")

    next_tick = time.monotonic()

    try:
        while True:
            acc = sense.get_accelerometer_raw()
            gyr = sense.get_gyroscope_raw()

            sample = [
                acc["x"], acc["y"], acc["z"],
                gyr["x"], gyr["y"], gyr["z"],
            ]

            buffer.append(sample)
            total_samples += 1

            if (
                len(buffer) == features.WINDOW_SIZE
                and (total_samples - features.WINDOW_SIZE) % features.STEP_SIZE == 0
            ):
                window = np.array(buffer)
                feature_vector = features.extract_all_features(window).reshape(1, -1)

                prediction = model.predict(feature_vector)[0]
                probabilities = model.predict_proba(feature_vector)[0]
                confidence = float(np.max(probabilities)) * 100.0

                expected = SEQUENCE[step_index]
                status = "HOLD"

                if prediction in IGNORE_LABELS or prediction == last_accepted_prediction:
                    status = "IGNORED (same/rest)"
                elif prediction == expected:
                    step_index += 1
                    last_accepted_prediction = prediction
                    if step_index == len(SEQUENCE):
                        status = "SEQUENCE COMPLETE!"
                        step_index = 0
                        last_accepted_prediction = None
                    else:
                        status = f"STEP OK -> next: {SEQUENCE[step_index]}"
                else:
                    # Wrong order: restart sequence, or start at step 1 if it matches first move
                    if prediction == SEQUENCE[0]:
                        step_index = 1
                        last_accepted_prediction = prediction
                        status = f"WRONG ORDER (restarted at step 1 -> next: {SEQUENCE[step_index]})"
                    else:
                        step_index = 0
                        last_accepted_prediction = None
                        status = f"WRONG ORDER (expected '{expected}', reset to start)"

                print(
                    f"Pred: {prediction:<10} ({confidence:5.1f}%) | "
                    f"Step: {step_index}/{len(SEQUENCE)} | {status}"
                )

            next_tick += period
            sleep_time = next_tick - time.monotonic()
            if sleep_time > 0:
                time.sleep(sleep_time)

    except KeyboardInterrupt:
        print("\nLive detection stopped.")


if __name__ == "__main__":
    main()