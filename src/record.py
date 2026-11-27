import argparse
import csv
import time
from pathlib import Path
from sense_hat import SenseHat


def record_one_trial(sense: SenseHat, duration_s: float, hz: float, label: str, trial_id: str) -> list[list]:
    """Record a single trial of raw accelerometer and gyroscope samples."""
    period = 1.0 / hz # 1.0 is the time between samples in seconds, and hz is the number of samples per second.
    rows = []

    # Get the current time in seconds since an arbitrary point (monotonic clock)
    start = time.monotonic()
    next_tick = start

    while True:
        now = time.monotonic()
        elapsed = now - start
        if elapsed >= duration_s:
            break

        # Read raw sensor vectors and attach timestamp, label, and trial_id
        # The accelerometer measures acceleration in g's (gravitational force) along the x, y, and z axes.
        # Returns a dictionary with keys 'x', 'y', 'z' for accelerometer readings.
        acc = sense.get_accelerometer_raw()

        # The gyroscope measures angular velocity in degrees per second along the x, y, and z axes.
        # Returns a dictionary with keys 'x', 'y', 'z' for gyroscope readings.
        gyr = sense.get_gyroscope_raw()
        rows.append([
            f"{now:.6f}",
            acc["x"], acc["y"], acc["z"],
            gyr["x"], gyr["y"], gyr["z"],
            label,
            trial_id,
        ])

        # Wait until the next tick to maintain the desired sampling rate
        next_tick += period
        sleep_s = next_tick - time.monotonic()
        if sleep_s > 0:
            time.sleep(sleep_s)

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Record labeled IMU trials.")
    parser.add_argument("--split", choices=["train", "test"], required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--trials", type=int, default=8)
    parser.add_argument("--duration", type=float, default=5.0)
    parser.add_argument("--hz", type=float, default=33.0)
    parser.add_argument("--start-id", type=int, default=1)
    args = parser.parse_args()

    sense = SenseHat()
    out_dir = Path("data") / args.split / args.label
    out_dir.mkdir(parents=True, exist_ok=True)

    header = ["timestamp", "acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z", "label", "trial_id"]

    for i in range(args.trials):
        trial_num = args.start_id + i
        trial_id = f"{args.split}_{args.label}_{trial_num:02d}"

        input(f"\n[{i + 1}/{args.trials}] Get ready for '{args.label}' ({trial_id}). Press Enter to start...")
        print(f"Recording for {args.duration}s...")
        rows = record_one_trial(sense, args.duration, args.hz, args.label, trial_id)

        out_file = out_dir / f"{trial_id}.csv"
        with out_file.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)

        print(f"Saved {len(rows)} samples to {out_file}")


if __name__ == "__main__":
    main()