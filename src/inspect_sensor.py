import argparse
import csv
import time
from pathlib import Path
import numpy as np
from sense_hat import SenseHat


def collect_samples(
    sense: SenseHat,
    duration_s: float,
    target_hz: float,
) -> list[list[float]]:
    """Collect accelerometer and gyroscope samples with monotonic timestamps."""
    sample_period = 1.0 / target_hz
    rows: list[list[float]] = []

    start_time = time.monotonic()
    next_tick = start_time

    while True:
        now = time.monotonic()
        elapsed = now - start_time
        if elapsed >= duration_s:
            break

        # Read raw accelerometer and gyroscope vectors from the Sense HAT API
        acc = sense.get_accelerometer_raw()
        gyr = sense.get_gyroscope_raw()

        rows.append([
            elapsed,
            float(acc["x"]),
            float(acc["y"]),
            float(acc["z"]),
            float(gyr["x"]),
            float(gyr["y"]),
            float(gyr["z"]),
        ])

        # Sleep until the next scheduled tick without drifting from monotonic time
        next_tick += sample_period
        sleep_time = next_tick - time.monotonic()
        if sleep_time > 0.0:
            time.sleep(sleep_time)

    return rows


def save_csv(rows: list[list[float]], output_path: Path) -> None:
    """Save sampled sensor rows to a CSV file for inspection."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    header = ["t_rel_s", "acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z"]

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for r in rows:
            writer.writerow([
                f"{r[0]:.6f}",
                f"{r[1]:.6f}",
                f"{r[2]:.6f}",
                f"{r[3]:.6f}",
                f"{r[4]:.6f}",
                f"{r[5]:.6f}",
                f"{r[6]:.6f}",
            ])


def print_summary(rows: list[list[float]], target_hz: float) -> None:
    """Print effective sampling interval statistics and per-axis signal summaries."""
    arr = np.array(rows, dtype=float)
    timestamps = arr[:, 0]

    print(f"\nTotal samples collected: {len(arr)}")
    if len(timestamps) > 1:
        dt = np.diff(timestamps)
        mean_dt = float(np.mean(dt))
        std_dt = float(np.std(dt))
        min_dt = float(np.min(dt))
        max_dt = float(np.max(dt))
        eff_hz = (1.0 / mean_dt) if mean_dt > 0.0 else 0.0

        print(f"Nominal target rate: {target_hz:.2f} Hz (period: {1.0 / target_hz:.5f} s)")
        print(
            f"Actual dt (s) -> mean: {mean_dt:.5f}, std: {std_dt:.5f}, "
            f"min: {min_dt:.5f}, max: {max_dt:.5f}"
        )
        print(f"Effective sampling rate: {eff_hz:.2f} Hz")
    else:
        print("Not enough samples to compute sampling interval statistics.")

    axis_names = ["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z"]
    print("\nPer-axis summary:")
    for idx, name in enumerate(axis_names, start=1):
        vals = arr[:, idx]
        print(
            f"  {name:6s} | mean: {np.mean(vals):+8.4f} | std: {np.std(vals):8.4f} | "
            f"min: {np.min(vals):+8.4f} | max: {np.max(vals):+8.4f}"
        )

    # Compute vector magnitudes to observe overall acceleration and angular rate
    acc_mag = np.sqrt(arr[:, 1] ** 2 + arr[:, 2] ** 2 + arr[:, 3] ** 2)
    gyro_mag = np.sqrt(arr[:, 4] ** 2 + arr[:, 5] ** 2 + arr[:, 6] ** 2)
    print(
        f"  |acc|  | mean: {np.mean(acc_mag):+8.4f} | std: {np.std(acc_mag):8.4f} | "
        f"min: {np.min(acc_mag):+8.4f} | max: {np.max(acc_mag):+8.4f}"
    )
    print(
        f"  |gyro| | mean: {np.mean(gyro_mag):+8.4f} | std: {np.std(gyro_mag):+8.4f} | "
        f"min: {np.min(gyro_mag):+8.4f} | max: {np.max(gyro_mag):+8.4f}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect Sense HAT accelerometer and gyroscope sampling rate and axis behavior."
    )
    parser.add_argument("--duration", type=float, default=5.0, help="Recording duration in seconds.")
    parser.add_argument("--hz", type=float, default=50.0, help="Target sampling frequency in Hz.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/probe_sample.csv"),
        help="Path to save the inspection CSV file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sense = SenseHat()

    print(
        f"Starting sensor inspection for {args.duration:.1f}s at ~{args.hz:.1f} Hz. "
        "Hold the Pi firmly with slack on cables."
    )
    rows = collect_samples(sense=sense, duration_s=args.duration, target_hz=args.hz)

    if not rows:
        print("No samples were collected. Check --duration and sensor connection.")
        return

    save_csv(rows=rows, output_path=args.out)
    print_summary(rows=rows, target_hz=args.hz)
    print(f"\nProbe CSV written to: {args.out}")


if __name__ == "__main__":
    main()