import csv
import json
from pathlib import Path
from collections import Counter

root = Path(
    "results/asr/"
    "qwen3_asr_1_7b_gpu_fp16_words_dev_v2"
)

evaluation = Path(
    "results/evaluation/"
    "asr_open_model_comparison_v1"
)

with (
    evaluation / "timestamp_quality_per_recording.csv"
).open(encoding="utf-8-sig", newline="") as f:

    rows = [
        r for r in csv.DictReader(f)
        if r["model"] == "O3_Qwen3_ASR_1_7B"
    ]

assert len(rows) == 24

print("=" * 70)
print("QWEN TIMESTAMP QUALITY BY RECORDING")
print("=" * 70)

for row in sorted(
    rows,
    key=lambda r: float(r["zero_duration_pct"]),
    reverse=True
):

    print(
        row["case_id"],
        row["speaker"],
        "items:", row["timestamp_items"],
        "zero:", row["zero_duration_items"],
        "zero_pct:",
        round(float(row["zero_duration_pct"]), 3),
        "long:", row["items_longer_than_2s"],
        "max_s:",
        round(float(row["maximum_duration_seconds"]), 3),
        "out_of_bounds:",
        row["out_of_bounds_timestamps"]
    )

out_of_bounds = []
long_items = []
zero_by_role = Counter()
items_by_role = Counter()

for row in rows:

    case = row["case_id"]
    role = row["speaker"]

    path = root / case / "asr_transcript.json"

    data = json.loads(
        path.read_text(encoding="utf-8")
    )

    details = data["roles"][role]

    duration = float(
        details["audio_duration_seconds"]
    )

    words = [
        word
        for segment in details["segments"]
        for word in segment.get("words", [])
    ]

    for index, word in enumerate(words):

        start = float(word["start_seconds"])
        end = float(word["end_seconds"])
        length = end - start

        items_by_role[role] += 1

        if length == 0:
            zero_by_role[role] += 1

        record = {
            "case_id": case,
            "speaker": role,
            "item_index": index,
            "start_seconds": start,
            "end_seconds": end,
            "duration_seconds": length,
            "audio_duration_seconds": duration
        }

        if start < -1e-6 or end > duration + 1e-6:

            out_of_bounds.append({
                **record,
                "before_audio_seconds":
                    max(0, -start),
                "after_audio_seconds":
                    max(0, end - duration)
            })

        if length > 2:
            long_items.append(record)

assert len(out_of_bounds) == 1
assert len(long_items) == 229
assert sum(zero_by_role.values()) == 1645
assert sum(items_by_role.values()) == 15926

print("\n" + "=" * 70)
print("OUT-OF-BOUNDS TIMESTAMP")
print("=" * 70)

print(json.dumps(out_of_bounds, indent=2))

print("\n" + "=" * 70)
print("TOP 15 LONGEST TIMESTAMP ITEMS")
print("=" * 70)

long_items.sort(
    key=lambda r: r["duration_seconds"],
    reverse=True
)

print(json.dumps(long_items[:15], indent=2))

print("\n" + "=" * 70)
print("LONG TIMESTAMP DISTRIBUTION")
print("=" * 70)

for threshold in [2, 5, 10, 20, 30, 60]:

    count = sum(
        r["duration_seconds"] > threshold
        for r in long_items
    )

    print(f"Duration above {threshold}s:", count)

print("\n" + "=" * 70)
print("ZERO-DURATION ITEMS BY SPEAKER")
print("=" * 70)

for role in ["doctor", "patient"]:

    print(
        role,
        "items:", items_by_role[role],
        "zero:", zero_by_role[role],
        "zero_pct:",
        round(
            100 * zero_by_role[role]
            / items_by_role[role], 4
        )
    )

print("\nAffected recordings:")

print(
    "Zero-duration:",
    sum(int(r["zero_duration_items"]) > 0 for r in rows),
    "/ 24"
)

print(
    "Long-duration:",
    sum(int(r["items_longer_than_2s"]) > 0 for r in rows),
    "/ 24"
)

print("\nQWEN TIMESTAMP DIAGNOSTIC: PASS")
