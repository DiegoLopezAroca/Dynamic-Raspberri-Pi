
import csv
import statistics
from pathlib import Path

folders = [
    Path("data/train"),
    Path("data/test")
]

for folder in folders:
    if not folder.exists():
        continue

    print(f"\n===== {folder} =====")

    for file in sorted(folder.rglob("*.csv")):
        with file.open("r", newline="") as f:
            rows = list(csv.DictReader(f))

        if len(rows) < 2:
            print(f"{file}: insufficient samples")
            continue

        timestamps = [
            float(row["timestamp"]) for row in rows
        ]

        intervals = [
            timestamps[i + 1] - timestamps[i]
            for i in range(len(timestamps) - 1)
        ]

        mean_dt = statistics.mean(intervals)
        effective_hz = 1 / mean_dt
        duration = timestamps[-1] - timestamps[0]

        print(
            f"{file.name:35} "
            f"samples={len(rows):3} "
            f"duration={duration:.2f}s "
            f"frequency={effective_hz:.2f} Hz"
        )
