import csv
import json
import math
from pathlib import Path
from collections import defaultdict

root = Path("results/asr")

output = Path(
    "results/evaluation/asr_open_model_comparison_v1"
)

models = {
    "B0_Whisper_small_en":
        "small_en_cpu_int8_words_v2",

    "O1_Whisper_large_v3":
        "large_v3_gpu_fp16_words_dev_v1/large-v3",

    "O2_Parakeet":
        "parakeet_tdt_0_6b_v2_gpu_fp32_chunked_words_dev_v3",

    "O3_Qwen3_ASR_1_7B":
        "qwen3_asr_1_7b_gpu_fp16_words_dev_v2"
}

with (output / "per_consultation_comparison.csv").open(
    encoding="utf-8-sig", newline=""
) as f:
    cases = sorted({
        row["case_id"]
        for row in csv.DictReader(f)
    })

assert len(cases) == 12

runtime_rows = []
timestamp_rows = []

audio_baseline = {}

tolerance = 1e-6

for model, experiment in models.items():

    print("\nInspecting:", model)

    for case in cases:

        path = (
            root / experiment / case
            / "asr_transcript.json"
        )

        data = json.loads(
            path.read_text(encoding="utf-8")
        )

        assert data["case_id"] == case

        for role in ["doctor", "patient"]:

            details = data["roles"][role]

            duration = float(
                details["audio_duration_seconds"]
            )

            runtime = float(
                details["runtime_seconds"]
            )

            assert math.isfinite(duration)
            assert math.isfinite(runtime)
            assert duration > 0
            assert runtime > 0

            key = (case, role)

            identity = (
                details["audio_sha256"],
                duration
            )

            if model == "B0_Whisper_small_en":
                audio_baseline[key] = identity
            else:
                assert identity == audio_baseline[key], (
                    model, case, role
                )

            rtf = runtime / duration

            assert math.isclose(
                rtf,
                details["real_time_factor"],
                rel_tol=1e-6,
                abs_tol=1e-8
            )

            runtime_rows.append({
                "model": model,
                "case_id": case,
                "speaker": role,
                "device": data.get("device"),
                "compute_type": data.get("compute_type"),
                "audio_seconds": duration,
                "runtime_seconds": runtime,
                "rtf": rtf,
                "processed_audio_seconds":
                    details.get("processed_audio_seconds"),
                "model_load_seconds":
                    details.get("model_load_seconds"),
                "subprocess_wall_seconds":
                    details.get("subprocess_wall_seconds"),
                "peak_gpu_memory_gib":
                    details.get("peak_gpu_memory_gib")
            })

            words = [
                word
                for segment in details["segments"]
                for word in segment.get("words", [])
            ]

            invalid = 0
            out_of_bounds = 0
            zero_duration = 0
            nonmonotonic = 0
            overlap = 0
            long_duration = 0

            previous_start = None
            previous_end = None
            durations = []

            for word in words:

                try:
                    start = float(word["start_seconds"])
                    end = float(word["end_seconds"])
                except (KeyError, TypeError, ValueError):
                    invalid += 1
                    continue

                if (
                    not math.isfinite(start)
                    or not math.isfinite(end)
                    or end < start
                ):
                    invalid += 1
                    continue

                if (
                    start < -tolerance
                    or end > duration + tolerance
                ):
                    out_of_bounds += 1

                length = end - start
                durations.append(length)

                if length == 0:
                    zero_duration += 1

                if length > 2:
                    long_duration += 1

                if previous_start is not None:

                    if start < previous_start - tolerance:
                        nonmonotonic += 1

                    if start < previous_end - tolerance:
                        overlap += 1

                previous_start = start
                previous_end = end

            timestamp_rows.append({
                "model": model,
                "case_id": case,
                "speaker": role,
                "timestamp_items": len(words),
                "invalid_timestamps": invalid,
                "out_of_bounds_timestamps": out_of_bounds,
                "zero_duration_items": zero_duration,
                "nonmonotonic_pairs": nonmonotonic,
                "overlapping_pairs": overlap,
                "items_longer_than_2s": long_duration,
                "maximum_duration_seconds":
                    max(durations, default=0),
                "zero_duration_pct":
                    100 * zero_duration / len(words)
                    if words else None
            })

        print("PASS:", case)

assert len(runtime_rows) == 96
assert len(timestamp_rows) == 96

def optional_sum(rows, field):
    values = [r[field] for r in rows]

    if any(v is None for v in values):
        return None

    return sum(values)

runtime_summary = []
timestamp_summary = []

for model in models:

    rr = [
        r for r in runtime_rows
        if r["model"] == model
    ]

    tr = [
        r for r in timestamp_rows
        if r["model"] == model
    ]

    assert len(rr) == 24
    assert len(tr) == 24

    audio = sum(r["audio_seconds"] for r in rr)
    runtime = sum(r["runtime_seconds"] for r in rr)

    assert math.isclose(
        audio, 12270.18, abs_tol=0.01
    )

    memory = [
        r["peak_gpu_memory_gib"]
        for r in rr
        if r["peak_gpu_memory_gib"] is not None
    ]

    runtime_summary.append({
        "model": model,
        "recordings": len(rr),
        "device": rr[0]["device"],
        "compute_type": rr[0]["compute_type"],
        "total_audio_seconds": audio,
        "total_runtime_seconds": runtime,
        "total_runtime_minutes": runtime / 60,
        "pooled_rtf": runtime / audio,
        "audio_speed_multiple": audio / runtime,
        "total_processed_audio_seconds":
            optional_sum(rr, "processed_audio_seconds"),
        "total_model_load_seconds":
            optional_sum(rr, "model_load_seconds"),
        "total_subprocess_wall_seconds":
            optional_sum(rr, "subprocess_wall_seconds"),
        "maximum_recorded_gpu_memory_gib":
            max(memory) if memory else None,
        "gpu_memory_recordings_available": len(memory)
    })

    fields = [
        "timestamp_items",
        "invalid_timestamps",
        "out_of_bounds_timestamps",
        "zero_duration_items",
        "nonmonotonic_pairs",
        "overlapping_pairs",
        "items_longer_than_2s"
    ]

    summary = {
        "model": model,
        "recordings": len(tr)
    }

    for field in fields:
        summary[field] = sum(r[field] for r in tr)

    summary["zero_duration_pct"] = (
        100 * summary["zero_duration_items"]
        / summary["timestamp_items"]
        if summary["timestamp_items"] else None
    )

    summary["maximum_duration_seconds"] = max(
        r["maximum_duration_seconds"] for r in tr
    )

    timestamp_summary.append(summary)

exports = {
    "runtime_per_recording.csv": runtime_rows,
    "runtime_comparison.csv": runtime_summary,
    "timestamp_quality_per_recording.csv": timestamp_rows,
    "timestamp_quality_summary.csv": timestamp_summary
}

for filename in exports:
    assert not (output / filename).exists(), filename

for filename, rows in exports.items():

    with (output / filename).open(
        "x", encoding="utf-8", newline=""
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)

    print(filename, len(rows), "rows")

print("\nRUNTIME SUMMARY")

print(json.dumps(runtime_summary, indent=2))

print("\nTIMESTAMP QUALITY SUMMARY")

print(json.dumps(timestamp_summary, indent=2))

print("\nAudio identity consistency: PASS")
print("Recording comparisons: 96/96")
print("COMPUTATIONAL AND TIMESTAMP EXPORT: PASS")
