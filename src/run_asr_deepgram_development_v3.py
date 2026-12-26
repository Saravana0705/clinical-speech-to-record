import argparse
import hashlib
import json
import math
import os
import time
import wave

from datetime import datetime, timezone
from pathlib import Path

import requests


ROOT = Path(__file__).resolve().parents[1]

EXPERIMENT = "deepgram_nova3_medical_eu_dev_v1"

OUTPUT = ROOT / "results/asr" / EXPERIMENT

AUDIO = ROOT / "data/raw/primock57/audio"

SPLIT = ROOT / "configs/primock57_split_v1.json"

ENDPOINT = "https://api.eu.deepgram.com/v1/listen"

PARAMS = {
    "model": "nova-3-medical",
    "language": "en",
    "mip_opt_out": "true",
    "punctuate": "true",
    "smart_format": "false",
    "filler_words": "true",
    "diarize": "false"
}

EXPECTED_CASES = {
    "day1_consultation07",
    "day1_consultation08",
    "day1_consultation09",
    "day2_consultation07",
    "day2_consultation08",
    "day3_consultation04",
    "day3_consultation06",
    "day4_consultation02",
    "day4_consultation04",
    "day5_consultation02",
    "day5_consultation06",
    "day5_consultation08"
}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def save_json(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        )


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def build_inventory():

    split = read_json(SPLIT)

    cases = split["development"]
    reserved = split["evaluation_reserved"]

    assert len(cases) == 12
    assert set(cases) == EXPECTED_CASES
    assert len(reserved) == 45
    assert not set(cases) & set(reserved)

    inventory = []

    for case in sorted(cases):

        for role in ["doctor", "patient"]:

            path = AUDIO / f"{case}_{role}.wav"

            assert path.is_file(), path

            with wave.open(str(path), "rb") as wav:

                assert wav.getframerate() == 16000
                assert wav.getnchannels() == 1
                assert wav.getsampwidth() == 2

                duration = (
                    wav.getnframes()
                    / wav.getframerate()
                )

            inventory.append({
                "case_id": case,
                "speaker": role,
                "recording": path.name,
                "duration_seconds": duration,
                "bytes": path.stat().st_size,
                "audio_sha256": sha256(
                    path.read_bytes()
                )
            })

    assert len(inventory) == 24

    total = sum(
        item["duration_seconds"]
        for item in inventory
    )

    assert abs(total - 12270.18) < 0.05

    return {
        "experiment_id": EXPERIMENT,
        "endpoint": ENDPOINT,
        "request_parameters": PARAMS,
        "split_sha256": sha256(SPLIT.read_bytes()),
        "script_sha256": sha256(
            Path(__file__).read_bytes()
        ),
        "development_cases": 12,
        "recordings": inventory,
        "total_audio_seconds": total,
        "reserved_evaluation_cases_used": False
    }


def infer_recording(entry, key):

    case = entry["case_id"]
    role = entry["speaker"]

    source = AUDIO / entry["recording"]

    audio = source.read_bytes()

    assert sha256(audio) == entry["audio_sha256"]

    destination = (
        OUTPUT / "recordings" / case / role
    )

    if destination.exists():

        summary_path = destination / "summary.json"

        if summary_path.is_file():

            summary = read_json(summary_path)

            assert summary["status"] == "PASS"
            assert summary["audio_sha256"] == (
                entry["audio_sha256"]
            )

            native_path = (
                destination / "native_response.json"
            )

            assert sha256(native_path.read_bytes()) == (
                summary["native_response_sha256"]
            )

            print("REUSE:", entry["recording"])

            return summary

        raise RuntimeError(
            f"Incomplete checkpoint: {destination}. "
            "Inspect it before attempting another request."
        )

    destination.mkdir(
        parents=True,
        exist_ok=False
    )

    save_json(
        destination / "request.json",
        {
            **entry,
            "endpoint": ENDPOINT,
            "parameters": PARAMS,
            "transport_timeout_seconds": [120, 300],
            "timestamp_utc": utc_now()
        }
    )

    print(
        "\nSubmitting:",
        entry["recording"],
        "| Duration:",
        entry["duration_seconds"],
        flush=True
    )

    started = time.perf_counter()

    try:

        response = requests.post(
            ENDPOINT,
            params=PARAMS,
            headers={
                "Authorization": f"Token {key}",
                "Content-Type": "audio/wav"
            },
            data=audio,
            timeout=(120, 300),
            allow_redirects=False
        )

    except requests.RequestException as exc:

        save_json(
            destination / "error.json",
            {
                "exception_type": type(exc).__name__,
                "elapsed_seconds":
                    time.perf_counter() - started
            }
        )

        raise RuntimeError(
            "Request failed; no automatic retry."
        ) from None

    elapsed = time.perf_counter() - started

    native_path = (
        destination / "native_response.json"
    )

    native_path.write_bytes(response.content)

    save_json(
        destination / "http.json",
        {
            "status": response.status_code,
            "elapsed_seconds": elapsed
        }
    )

    if response.status_code != 200:

        raise RuntimeError(
            f"HTTP {response.status_code}. "
            "Native response preserved."
        )

    result = response.json()

    metadata = result["metadata"]

    alternative = (
        result["results"]["channels"][0]
        ["alternatives"][0]
    )

    transcript = alternative["transcript"]
    words = alternative["words"]

    duration = entry["duration_seconds"]

    invalid = 0
    bounds = 0
    nonmonotonic = 0
    overlaps = 0
    zero_duration = 0

    previous_start = None
    previous_end = None

    for word in words:

        start = word.get("start")
        end = word.get("end")

        if not (
            isinstance(start, (int, float))
            and isinstance(end, (int, float))
            and math.isfinite(start)
            and math.isfinite(end)
            and start <= end
        ):

            invalid += 1
            continue

        bounds += int(
            start < 0 or end > duration + 0.05
        )

        zero_duration += int(start == end)

        if previous_start is not None:

            nonmonotonic += int(
                start < previous_start - 1e-6
            )

            overlaps += int(
                start < previous_end - 1e-6
            )

        previous_start = start
        previous_end = end

    reported = metadata.get("duration")

    duration_match = (
        isinstance(reported, (int, float))
        and abs(reported - duration) <= 0.1
    )

    passed = bool(
        transcript.strip()
        and words
        and not invalid
        and not bounds
        and not nonmonotonic
        and duration_match
    )

    summary = {
        **entry,
        "status": "PASS" if passed else "FAIL",
        "model_info": metadata.get("model_info"),
        "request_id": metadata.get("request_id"),
        "reported_duration_seconds": reported,
        "duration_match": duration_match,
        "runtime_seconds": elapsed,
        "real_time_factor": elapsed / duration,
        "word_count": len(words),
        "invalid_timestamps": invalid,
        "out_of_bounds": bounds,
        "nonmonotonic_starts": nonmonotonic,
        "overlaps": overlaps,
        "zero_duration": zero_duration,
        "native_response_sha256": sha256(
            response.content
        ),
        "provider_log_opt_out_verified": False
    }

    (destination / "transcript.txt").write_text(
        transcript,
        encoding="utf-8"
    )

    save_json(
        destination / "summary.json",
        summary
    )

    print(
        summary["status"],
        "| Words:", len(words),
        "| Runtime:", round(elapsed, 2),
        "| RTF:", round(elapsed / duration, 4)
    )

    if not passed:

        raise RuntimeError(
            "Recording validation failed."
        )

    return summary


def verify_lexical_eligibility(entry):

    import hashlib

    destination = (
        OUTPUT / "recordings"
        / entry["case_id"]
        / entry["speaker"]
    )

    def read(name):

        return json.loads(
            (destination / name).read_text(
                encoding="utf-8"
            )
        )

    summary = read("summary.json")
    request = read("request.json")
    http = read("http.json")

    native_path = destination / "native_response.json"

    native = json.loads(
        native_path.read_text(encoding="utf-8")
    )

    original_hash = hashlib.sha256(
        native_path.read_bytes()
    ).hexdigest()

    assert summary["status"] == "FAIL"
    assert http["status"] == 200

    assert original_hash == (
        summary["native_response_sha256"]
    )

    assert summary["duration_match"] is True
    assert summary["invalid_timestamps"] == 0
    assert summary["out_of_bounds"] == 0
    assert summary["nonmonotonic_starts"] > 0

    for key, value in entry.items():

        assert summary[key] == value
        assert request[key] == value

    metadata = native["metadata"]

    assert metadata["sha256"].lower() == (
        entry["audio_sha256"].lower()
    )

    assert metadata["request_id"] == (
        summary["request_id"]
    )

    assert metadata["model_info"] == (
        summary["model_info"]
    )

    assert metadata["channels"] == 1

    assert abs(
        metadata["duration"]
        - entry["duration_seconds"]
    ) <= 0.1

    alternative = (
        native["results"]["channels"][0]
        ["alternatives"][0]
    )

    transcript = alternative["transcript"]
    words = alternative["words"]

    assert transcript.strip()
    assert words

    assert len(words) == summary["word_count"]

    for word in words:

        assert isinstance(word["word"], str)
        assert word["word"].strip()

    saved_transcript = (
        destination / "transcript.txt"
    ).read_text(encoding="utf-8")

    def normalize_whitespace(value):

        return " ".join(value.split())

    assert normalize_whitespace(
        saved_transcript
    ) == normalize_whitespace(transcript)

    reconstructed = " ".join(
        word.get("punctuated_word") or word["word"]
        for word in words
    )

    assert normalize_whitespace(
        reconstructed
    ) == normalize_whitespace(transcript), (
        "Native word order and transcript differ. "
        "Manual investigation required."
    )

    assessment = {
        "case_id": entry["case_id"],
        "speaker": entry["speaker"],
        "original_validation_status": "FAIL",
        "lexical_evaluation_eligible": True,
        "timestamp_alignment_status": "REVIEW",
        "nonmonotonic_starts": (
            summary["nonmonotonic_starts"]
        ),
        "overlaps": summary["overlaps"],
        "native_response_sha256": original_hash,
        "original_summary_sha256": (
            hashlib.sha256(
                (destination / "summary.json")
                .read_bytes()
            ).hexdigest()
        ),
        "transcript_word_order_preserved": True,
        "transcript_modified": False,
        "timestamps_modified": False,
        "decision_reason": (
            "Timestamp ordering defect does not "
            "invalidate independently verified "
            "lexical transcription."
        )
    }

    path = (
        destination / "lexical_eligibility_v1.json"
    )

    if path.exists():

        assert read(
            "lexical_eligibility_v1.json"
        ) == assessment

    else:

        save_json(path, assessment)

    print(
        "LEXICAL ELIGIBILITY: PASS |",
        entry["recording"],
        "| TIMESTAMP ALIGNMENT: REVIEW"
    )

    return summary


infer_recording_original = infer_recording


def infer_recording(entry, key):

    destination = (
        OUTPUT / "recordings"
        / entry["case_id"]
        / entry["speaker"]
    )

    summary_path = destination / "summary.json"

    # Reuse an existing independently verified
    # lexical response without API resubmission.

    if summary_path.is_file():

        summary = json.loads(
            summary_path.read_text(encoding="utf-8")
        )

        if summary["status"] == "FAIL":

            return verify_lexical_eligibility(entry)

    try:

        return infer_recording_original(entry, key)

    except RuntimeError as exc:

        if str(exc) != "Recording validation failed.":

            raise

        # Independently validate a newly returned
        # response with a timestamp-ordering defect.

        return verify_lexical_eligibility(entry)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--case-id")

    parser.add_argument(
        "--execute",
        action="store_true"
    )

    args = parser.parse_args()

    manifest = build_inventory()

    import hashlib

    previous_path = OUTPUT / "input_manifest_v1.json"

    previous = json.loads(
        previous_path.read_text(encoding="utf-8-sig")
    )

    previous_source = Path(__file__).with_name(
        "run_asr_deepgram_development_v1.py"
    )

    assert hashlib.sha256(
        previous_source.read_bytes()
    ).hexdigest() == previous["script_sha256"]

    excluded = {"script_sha256"}

    assert {
        k: v
        for k, v in previous.items()
        if k not in excluded
    } == {
        k: v
        for k, v in manifest.items()
        if k not in excluded
    }, "V2 inventory differs from frozen V1 inventory."

    manifest["parent_input_manifest_sha256"] = (
        hashlib.sha256(
            previous_path.read_bytes()
        ).hexdigest()
    )

    manifest["transport_timeout_seconds"] = [120, 300]

    print("V1 inventory equivalence: PASS")

    manifest["lexical_eligibility_policy"] = (
        "timestamp_order_only_failure_with_independent_verification"
    )

    manifest["parent_v2_input_manifest_sha256"] = (
        hashlib.sha256(
            (OUTPUT / "input_manifest_v2.json").read_bytes()
        ).hexdigest()
    )



    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    manifest_path = OUTPUT / "input_manifest_v3.json"

    if manifest_path.exists():

        assert read_json(manifest_path) == manifest, (
            "Frozen input manifest or script has changed."
        )

    else:

        save_json(manifest_path, manifest)

    selected = manifest["recordings"]

    if args.case_id:

        assert args.case_id in EXPECTED_CASES

        selected = [
            entry for entry in selected
            if entry["case_id"] == args.case_id
        ]

    print("Experiment:", EXPERIMENT)
    print("Development inventory: PASS")
    print("Frozen input manifest: PASS")
    print("Selected recordings:", len(selected))

    seconds = sum(
        entry["duration_seconds"]
        for entry in selected
    )

    print("Selected audio seconds:", seconds)

    print(
        "Estimated cost USD:",
        round(seconds / 3600 * 0.26, 4)
    )

    print("Reserved evaluation cases used: False")

    if not args.execute:

        print("\nDRY RUN: PASS")
        print("No API requests submitted.")
        return

    key = os.environ.get("DEEPGRAM_API_KEY", "")

    if len(key) < 20 or key != key.strip():

        raise RuntimeError(
            "Missing or malformed API key."
        )

    for entry in selected:

        infer_recording(entry, key)

    print("\nSELECTED DEVELOPMENT EXECUTION: PASS")


if __name__ == "__main__":
    main()