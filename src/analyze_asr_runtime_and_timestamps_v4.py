import csv
import json
import math
import hashlib
from pathlib import Path
from collections import defaultdict

root = Path("results/asr")

output = Path(
    "results/evaluation/asr_open_model_comparison_v4"
)

models = {
    "B0_Whisper_small_en":
        "small_en_cpu_int8_words_v2",

    "O1_Whisper_large_v3":
        "large_v3_gpu_fp16_words_dev_v1/large-v3",

    "O2_Parakeet":
        "parakeet_tdt_0_6b_v2_gpu_fp32_chunked_words_dev_v3",

    "O3_Qwen3_ASR_1_7B":
        "qwen3_asr_1_7b_gpu_fp16_words_dev_v2",
    "O18_Cohere_Transcribe_2": "cohere_development_evidence_v1/scoring_v1/common/cohere_transcribe_2_gpu_fp16_words_dev_v1",
    "O19_Cohere_Nano": "cohere_development_evidence_v1/scoring_v1/common/cohere_transcribe_2_nano_gpu_fp16_words_dev_v1",
    "MedASR": "medasr_development_evidence_v1/development/common",
    "TranscribePsy2_0_6B": "transcribepsy2_development_evidence_v1/common"
}

with (output / "per_consultation_comparison.csv").open(
    encoding="utf-8-sig", newline=""
) as f:
    cases = sorted({
        row["case_id"]
        for row in csv.DictReader(f)
    })

split = json.loads(Path("configs/primock57_split_v1.json").read_text(encoding="utf-8"))
assert len(cases) == 12 and set(cases) == set(split["development"])
assert len(split["evaluation_reserved"]) == 45
assert not set(cases).intersection(split["evaluation_reserved"])

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

inputs = {}
cohere = {}
for model, experiment in models.items():
    if model.startswith(("O18_", "O19_")):
        folder = root / "cohere_development_evidence_v1" / Path(experiment).name
        sp = folder / "development_execution_summary_v1.json"
        summary = json.loads(sp.read_text(encoding="utf-8"))
        inputs[str(sp)] = sha(sp)
        records = {(r["case_id"], r["speaker"]): r for r in summary["recording_results"]}
        assert len(records) == len(summary["recording_results"]) == 24
        assert set(records) == {(c, r) for c in cases for r in ("doctor", "patient")}
        cohere[model] = (folder, summary, records)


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
        inputs[str(path)] = sha(path)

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

            if model in cohere:
                folder, summary, records = cohere[model]
                record = records[key]
                native_path = folder / record["native_file"]
                assert sha(native_path) == record["native_sha256"] == details["native_evidence_sha256"]
                inputs[str(native_path)] = sha(native_path)
                native = json.loads(native_path.read_text(encoding="utf-8"))
                assert native["audio_sha256"] == identity[0]
                assert native["case_id"] == case and native["speaker"] == role
                assert math.isclose(record["runtime_seconds"], runtime)
                assert math.isclose(record["audio_seconds"], duration)
                assert math.isclose(native["runtime_seconds"], runtime)
                assert math.isclose(native["peak_gpu_memory_gib"], record["peak_gpu_memory_gib"])
                details["peak_gpu_memory_gib"] = record["peak_gpu_memory_gib"]
            if model == "TranscribePsy2_0_6B":

                chunk_dir = (
                    root / "transcribepsy2_development_evidence_v1"
                    / "chunk_evidence" / case / role
                )

                chunk_paths = sorted(
                    chunk_dir.glob("chunk_*.json")
                )

                assert chunk_paths

                chunks = []

                for chunk_path in chunk_paths:

                    inputs[str(chunk_path)] = sha(chunk_path)

                    chunk = json.loads(
                        chunk_path.read_text(encoding="utf-8")
                    )

                    assert chunk["case_id"] == case
                    assert chunk["speaker"] == role
                    assert chunk["audio_sha256"] == identity[0]

                    chunks.append(chunk)

                assert math.isclose(
                    sum(c["runtime_seconds"] for c in chunks),
                    runtime,
                    abs_tol=1e-8
                )

                details["peak_gpu_memory_gib"] = max(
                    c["gpu_peak_allocated_gb"]
                    for c in chunks
                )

                details["processed_audio_seconds"] = sum(
                    c["input_duration_seconds"]
                    for c in chunks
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

            if model in cohere:
                actual = timestamp_rows[-1]
                assert actual["timestamp_items"] == record["word_count"]
                for a, b in {"invalid_timestamps":"invalid_timestamps", "out_of_bounds_timestamps":"out_of_bounds_timestamps", "zero_duration_items":"zero_duration_words", "nonmonotonic_pairs":"nonmonotonic_starts", "overlapping_pairs":"overlapping_words", "items_longer_than_2s":"words_longer_than_2s"}.items():
                    assert actual[a] == record["issue_counts"][b], (model, key, a)
        print("PASS:", case)

assert len(runtime_rows) == 192
assert len(timestamp_rows) == 192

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

# Reproduce all historical V1 fields, including missing values.
v1 = output.with_name("asr_open_model_comparison_v2")
for filename, rows in exports.items():
    old_path = v1 / filename
    inputs[str(old_path)] = sha(old_path)
    with old_path.open(encoding="utf-8-sig", newline="") as f:
        old = list(csv.DictReader(f))
    keys = ["model"] + (["case_id", "speaker"] if "case_id" in old[0] else [])
    index = {tuple(str(r[k]) for k in keys): r for r in rows}
    assert len(old) == (144 if len(keys) == 3 else 6)
    for r in old:
        new = index[tuple(r[k] for k in keys)]
        for k, v in r.items():
            a = new[k]
            if isinstance(a, (int, float)):
                assert math.isclose(a, float(v), rel_tol=1e-9, abs_tol=1e-9), (filename, k, a, v)
            else:
                assert ("" if a is None else str(a)) == v, (filename, k, a, v)
    print("Historical V2 regression: PASS", filename)
for r, t in zip(runtime_summary, timestamp_summary):
    model = r["model"]
    if model in cohere:
        _, summary, _ = cohere[model]
        for a,b in [("total_runtime_seconds","total_runtime_seconds"),("total_audio_seconds","total_audio_seconds"),("maximum_recorded_gpu_memory_gib","peak_gpu_memory_gib")]:
            assert math.isclose(r[a], summary[b], rel_tol=1e-9)
        assert t["timestamp_items"] == summary["total_word_entries"]
        assert t["items_longer_than_2s"] == summary["timestamp_quality_warnings"]
        print("Cohere evidence regression: PASS", model)
manifest_path = output / "runtime_timestamp_verification.json"
assert not manifest_path.exists()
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

with manifest_path.open("x", encoding="utf-8") as f:
    json.dump({"scope":"12 development consultations", "reserved_cases_inspected":0,
               "timestamp_tolerance_seconds":tolerance, "long_word_threshold_seconds":2,
               "input_sha256":inputs, "historical_regression":"PASS",
               "cohere_batch_wall_seconds":{m:s[1]["current_batch_wall_seconds"] for m,s in cohere.items()},
               "timing_comparability":"Descriptive; hardware, measurement boundaries and memory instrumentation differ",
               "runtime_summary":runtime_summary,"timestamp_summary":timestamp_summary}, f, indent=2)
print("\nRUNTIME SUMMARY")

print(json.dumps(runtime_summary, indent=2))

print("\nTIMESTAMP QUALITY SUMMARY")

print(json.dumps(timestamp_summary, indent=2))

print("\nAudio identity consistency: PASS")
print("Recording comparisons: 192/192")
print("COMPUTATIONAL AND TIMESTAMP EXPORT: PASS")
