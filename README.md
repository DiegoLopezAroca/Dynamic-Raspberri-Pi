# Movement Recognition with an IMU (Raspberry Pi + Sense HAT)

**Course:** Pervasive Computing: Design and Development and Systems and Environments (2026W)  
**Institution:** Institute of Pervasive Computing, Johannes Kepler University (JKU) Linz  
**Assignment:** Assignment 2 – Movement Recognition with an IMU  

---

## 1. Project Overview

This project implements a real-time, on-device movement recognition pipeline on a **Raspberry Pi 4** equipped with a **Sense HAT**. The system samples raw inertial data (accelerometer and gyroscope), segments the stream into fixed-length sliding windows, extracts time/frequency-domain features, classifies individual movements using a custom-trained machine learning model, and tracks a predefined sequence of actions via a finite state machine (FSM).

All data collection, training, and real-time inference run locally on the Raspberry Pi without external datasets, pre-trained models, or network dependencies.

---

## 2. Movement Set & Target Sequence

### Movement Classes
We define **3 active movements** (combining translational and rotational motion) plus **1 idle class**:

1. **`idle`**: Hand rests stationary on the table with the Raspberry Pi held firmly in a consistent starting orientation.
2. **`translate`**: Slide the forearm sideways across/above the table without rotating the wrist.
3. **`rotate`**: Twist the forearm along its longitudinal axis (palm down to palm up and back).
4. **`raise`**: Bend the elbow to lift the forearm upward and lower it back to the starting position.

### Target Sequence
To trigger a successful sequence detection, the user must perform the following 4-step sequence in exact order:

$$\text{translate} \longrightarrow \text{rotate} \longrightarrow \text{translate} \longrightarrow \text{raise}$$

### Grip & Safety Protocol
* **Consistent Grip:** The Raspberry Pi + Sense HAT is held firmly in the hand with the Sense HAT LED matrix facing upward in every trial.
* **Safety:** Performed while seated, away from table edges, ensuring cables have sufficient slack and movements are controlled.

---

## 3. Hardware & Software Requirements

### Hardware
* Raspberry Pi 4 (4 GB RAM) running Raspberry Pi OS Lite
* Raspberry Pi Sense HAT (Accelerometer & Gyroscope)

### Software Dependencies
Ensure the Python environment has the required libraries installed (runs completely offline during live execution):
* `sense-hat`
* `numpy`
* `scipy`
* `scikit-learn`
* `joblib`
* `pandas`

---

## 4. Repository Structure

```text
.
├── data/
│   ├── train/              # Labeled training trials (min. 8 trials per class, ~5s each)
│   └── test/               # Separately recorded test trials (min. 4 trials per class, ~5s each)
├── models/
│   └── classifier.joblib   # Trained classifier and scaler/pipeline artifact
├── src/
│   ├── inspect_sensor.py   # Script to verify sampling interval and axis responses
│   ├── record.py           # CLI tool to record labeled IMU trials
│   ├── features.py         # Windowing and feature extraction logic
│   ├── train.py            # Model training and trial-wise evaluation
│   └── live_detect.py      # Real-time inference and sequence state machine on the Pi
└── README.md
```

---

## 5. How to Run Everything

### Step 1: Sensor Inspection & Data Recording
Before collecting the full dataset, verify the effective sampling interval and axis orientation:
```bash
python3 src/inspect_sensor.py
```

Record labeled trials (~5 seconds per trial, varying speed and amplitude slightly across trials). Training and test sets **must** be recorded as separate trials to prevent data leakage across overlapping windows:
```bash
# Example: Record training trials (8 per class)
python3 src/record.py --split train --label translate --trials 8 --duration 5
python3 src/record.py --split train --label rotate --trials 8 --duration 5
python3 src/record.py --split train --label raise --trials 8 --duration 5
python3 src/record.py --split train --label idle --trials 8 --duration 5

# Example: Record test trials (4 per class)
python3 src/record.py --split test --label translate --trials 4 --duration 5
python3 src/record.py --split test --label rotate --trials 4 --duration 5
python3 src/record.py --split test --label raise --trials 4 --duration 5
python3 src/record.py --split test --label idle --trials 4 --duration 5
```
*Each CSV file records: `timestamp`, `acc_x`, `acc_y`, `acc_z`, `gyro_x`, `gyro_y`, `gyro_z`, `label`, `trial_id`.*

### Step 2: Feature Extraction & Model Training
Train the classifier strictly on `data/train/` and evaluate on `data/test/` (split by complete trial):
```bash
python3 src/train.py
```
This script outputs:
* Window size and overlap configuration
* Extracted feature count
* Test accuracy and confusion matrix
* Saved model artifact at `models/classifier.joblib`

### Step 3: Live Sequence Recognition (On-Device)
Run the real-time classifier and sequence state machine directly on the Raspberry Pi (no network connection required):
```bash
python3 src/live_detect.py
```

#### Sequence State Machine Rules
* **Debouncing / Stability:** Consecutive identical window predictions are debounced so a single sustained movement does not advance multiple states at once.
* **Idle Handling:** `idle` predictions are ignored and do not reset or advance the current progress.
* **Order Enforcement:** Performing an out-of-order active movement resets the state machine back to the initial state (`STATE_0`).
* **Reset:** The sequence automatically resets upon completion (or via manual trigger/timeout) so it can be performed again.

---

## 6. Design Parameters & Results *(To Be Updated After Experiments)*

* **Effective Sampling Rate:** `[TBD Hz]`
* **Window Length & Overlap:** `[TBD s / TBD samples, TBD% overlap]`
* **Features Used:** `[TBD - e.g., mean, std, min, max, RMS, acc/gyro magnitudes]`
* **Classifier:** `[TBD - e.g., Random Forest / SVM / k-NN]`
* **Test Accuracy (Trial-Split):** `[TBD %]`