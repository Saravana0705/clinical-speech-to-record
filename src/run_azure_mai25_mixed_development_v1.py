import argparse
import hashlib
import json
import math
import os
import time
import wave

from collections import Counter
from pathlib import Path

import requests


EXPERIMENT = "azure_mai25_mixed_development_v1"

SOURCE = Path(
    "results/asr/speaker_attribution_mixed_dev_v1"
)

SHORT = Path(
    "results/asr/azure_mai25_diarization_synthetic_v2"
)

LONG = Path(
    "results/asr/"
    "azure_mai25_diarization_long_synthetic_v1"
)

OUTPUT = Path("results/asr") / EXPERIMENT

SPLIT = Path("configs/primock57_split_v1.json")

EXPECTED = {
    "day3_consultation06": (
        228.6,
        "a3da35667a7774403243f06a6539f82099"
        "c90193d971df386e43051be49900be"
    ),
    "day2_consultation07": (
        457.44,
        "d914a094a19821c347151e897a71aa80"
        "ca94df9ef8bd17f876b3a64d9cd109af"
    ),
    "day1_consultation07": (
        858.24,
        "1b003264b1d3bc081453947aa9cdd0c1"
        "bc4cf4761629a71dcfd8b92c1dfa940c"
    )
}

ENDPOINT = (
    "https://northeurope.api.cognitive.microsoft.com"
    "/speechtotext/transcriptions:transcribe"
    "?api-version=2025-10-15"
)

DEFINITION = {
    "locales": ["en"],
    "enhancedMode": {
        "enabled": True,
        "model": "MAI-Transcribe-2.5",
        "modelOptions": {
            "timestamps": "word",
            "transcribeStyle": "verbatim"
        }
    },
    "diarization": {
        "enabled": True
    }
}


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def write_json(path, value):

    with path.open("x", encoding="utf-8") as file:

        json.dump(value, file, indent=2)


def validate_inputs():

    cases = set(EXPECTED)

    split = read_json(SPLIT)

    assert cases <= set(split["development"])

    assert not cases & set(
        split["evaluation_reserved"]
    )

    eligibility_path = (
        LONG / "mixed_processing_eligibility_v1.json"
    )

    eligibility = read_json(eligibility_path)

    assert eligibility["researcher_confirmation"] is True

    assert eligibility["region"] == "northeurope"

    assert eligibility["model"] == "MAI-Transcribe-2.5"

    assert eligibility["processing_mode"] == (
        "native_speaker_diarization"
    )

    assert eligibility["input_type"] == (
        "mixed_consultation_audio"
    )

    assert eligibility["reserved_cases_authorized"] is False

    assert set(eligibility["authorized_scope"]) == cases

    short_summary = read_json(
        SHORT / "feasibility_summary_v2.json"
    )

    short_attempt = read_json(
        SHORT / "request_attempt_v2.json"
    )

    long_summary = read_json(
        LONG / "feasibility_summary_v1.json"
    )

    long_attempt = read_json(
        LONG / "request_attempt_v1.json"
    )

    assert short_summary["status"] == "PASS"
    assert long_summary["status"] == "PASS"

    assert long_summary["speaker_count_matches"] is True

    assert short_attempt["definition"] == DEFINITION
    assert long_attempt["definition"] == DEFINITION

    assert short_attempt["endpoint"] == ENDPOINT
    assert long_attempt["endpoint"] == ENDPOINT

    assert sha256(
        SHORT / "native_response.json"
    ) == (
        "771c240adaacc8e88d1aa7958787bdde"
        "7c48125bccacbe476080ddbd1d701b23"
    )

    assert sha256(
        LONG / "native_response.json"
    ) == (
        "9fe949d740f12da9819a826d994a0956f"
        "a202c7b8bdc2b6ceda8cdbefc8b977e"
    )

    manifest_path = SOURCE / "input_manifest_v1.json"

    review_path = SOURCE / "listening_review_v1.json"

    manifest = read_json(manifest_path)
    review = read_json(review_path)

    assert manifest["reserved_evaluation_cases_used"] is False

    assert review["status"] == "PASS"

    assert review[
        "reserved_evaluation_cases_used"
    ] is False

    assert len(manifest["recordings"]) == 3
    assert len(review["recordings"]) == 3

    rows = {
        row["case_id"]: row
        for row in manifest["recordings"]
    }

    reviews = {
        row["case_id"]: row
        for row in review["recordings"]
    }

    assert set(rows) == cases
    assert set(reviews) == cases

    inventory = []

    for case, (expected_duration, expected_hash) in (
        EXPECTED.items()
    ):

        row = rows[case]

        assert row["mixed_recording"] == (
            f"{case}_mixed.wav"
        )

        path = SOURCE / row["mixed_recording"]

        actual_hash = sha256(path)

        assert actual_hash == expected_hash
        assert actual_hash == row["mixed_sha256"]

        listening = reviews[case]

        assert listening["review_status"] == "PASS"
        assert listening["mixed_sha256"] == actual_hash

        for check in [
            "both_voices_audible",
            "natural_conversation_sequence",
            "no_obvious_timing_misalignment",
            "no_obvious_echo_or_distortion",
            "overlapping_speech_retained_where_observed"
        ]:

            assert listening[check] is True

        with wave.open(str(path), "rb") as wav:

            assert wav.getnchannels() == 1
            assert wav.getframerate() == 16000
            assert wav.getsampwidth() == 2

            duration = (
                wav.getnframes()
                / wav.getframerate()
            )

        assert abs(
            duration - expected_duration
        ) < 0.001

        assert abs(
            duration - row["duration_seconds"]
        ) < 0.001

        inventory.append({
            "case_id": case,
            "audio_file": path.as_posix(),
            "audio_sha256": actual_hash,
            "duration_seconds": duration
        })

        print(
            case,
            "| Seconds:", duration,
            "| Integrity: PASS"
        )

    total = sum(
        item["duration_seconds"]
        for item in inventory
    )

    assert abs(total - 1544.28) < 0.001

    return {
        "experiment_id": EXPERIMENT,
        "script_sha256": sha256(Path(__file__)),
        "split_sha256": sha256(SPLIT),
        "input_manifest_sha256": sha256(manifest_path),
        "listening_review_sha256": sha256(review_path),
        "eligibility_sha256": sha256(eligibility_path),
        "short_feasibility_sha256": sha256(
            SHORT / "feasibility_summary_v2.json"
        ),
        "long_feasibility_sha256": sha256(
            LONG / "feasibility_summary_v1.json"
        ),
        "endpoint": ENDPOINT,
        "definition": DEFINITION,
        "recordings": inventory,
        "consultations": 3,
        "total_audio_seconds": total,
        "planned_api_requests": 3,
        "automatic_retries": False,
        "reference_transcripts_supplied": False,
        "ground_truth_roles_supplied": False,
        "diarization_predictions_supplied": False,
        "reserved_cases_used": False
    }


def summarize_native(native, duration):

    phrases = native.get("phrases", [])

    assert isinstance(phrases, list)
    assert phrases, "No phrases returned."

    speakers = Counter()
    speaker_words = Counter()

    missing_speaker = 0
    missing_words = 0

    invalid_phrase_times = 0
    invalid_word_times = 0

    word_count = 0
    word_starts = []
    word_ends = []
    sequence = []

    duration_ms = duration * 1000

    def valid_timestamp(item):

        start = item.get("offsetMilliseconds")
        length = item.get("durationMilliseconds")

        if not isinstance(start, (int, float)):
            return False

        if not isinstance(length, (int, float)):
            return False

        return (
            math.isfinite(start)
            and math.isfinite(length)
            and start >= 0
            and length > 0
            and start + length <= duration_ms + 1
        )

    for phrase in phrases:

        speaker = phrase.get("speaker")

        if speaker is None or speaker == "":

            label = "UNKNOWN"
            missing_speaker += 1

        else:

            label = str(speaker)

        speakers[label] += 1

        if not sequence or sequence[-1] != label:
            sequence.append(label)

        if not valid_timestamp(phrase):
            invalid_phrase_times += 1

        words = phrase.get("words")

        if not isinstance(words, list) or not words:

            missing_words += 1
            continue

        for word in words:

            word_count += 1
            speaker_words[label] += 1

            if not valid_timestamp(word):

                invalid_word_times += 1
                continue

            start = word["offsetMilliseconds"]

            end = start + word["durationMilliseconds"]

            word_starts.append(start)
            word_ends.append(end)

    detected = sorted(
        speaker for speaker in speakers
        if speaker != "UNKNOWN"
    )

    native_duration = native.get(
        "durationMilliseconds"
    )

    duration_match = (
        isinstance(native_duration, (int, float))
        and abs(
            native_duration - duration_ms
        ) <= 100
    )

    passed = (
        word_count > 0
        and len(detected) >= 1
        and missing_speaker == 0
        and missing_words == 0
        and invalid_phrase_times == 0
        and invalid_word_times == 0
        and duration_match
    )

    return {
        "phrase_count": len(phrases),
        "word_count": word_count,
        "detected_speakers": detected,
        "detected_speaker_count": len(detected),
        "expected_speaker_count": 2,
        "speaker_count_matches": len(detected) == 2,
        "phrases_per_speaker": dict(speakers),
        "words_per_speaker": dict(speaker_words),
        "speaker_switch_count": max(0, len(sequence) - 1),
        "phrases_missing_speaker": missing_speaker,
        "phrases_missing_words": missing_words,
        "invalid_phrase_timestamps": invalid_phrase_times,
        "invalid_word_timestamps": invalid_word_times,
        "native_duration_milliseconds": native_duration,
        "native_duration_matches_input": duration_match,
        "first_word_seconds": (
            min(word_starts) / 1000
            if word_starts else None
        ),
        "last_word_seconds": (
            max(word_ends) / 1000
            if word_ends else None
        ),
        "speaker_accuracy_evaluated": False,
        "clinical_role_accuracy_evaluated": False,
        "technical_status": (
            "PASS" if passed else "REVIEW"
        )
    }


def execute(freeze):

    key = os.environ.get("AZURE_SPEECH_KEY")

    assert key, "Azure Speech key missing."

    assert os.environ.get(
        "AZURE_SPEECH_REGION"
    ) == "northeurope"

    saved = read_json(
        OUTPUT / "input_freeze_v1.json"
    )

    assert saved == freeze, "Frozen inputs differ."

    assert set(
        item.name for item in OUTPUT.iterdir()
    ) == {"input_freeze_v1.json"}, (
        "Existing execution evidence detected."
    )

    recordings_root = OUTPUT / "recordings"

    recordings_root.mkdir(exist_ok=False)

    results = []

    for item in freeze["recordings"]:

        case = item["case_id"]
        duration = item["duration_seconds"]

        path = Path(item["audio_file"])

        audio_bytes = path.read_bytes()

        assert hashlib.sha256(
            audio_bytes
        ).hexdigest() == item["audio_sha256"]

        destination = recordings_root / case

        destination.mkdir(exist_ok=False)

        attempt = {
            "case_id": case,
            "audio_sha256": item["audio_sha256"],
            "audio_duration_seconds": duration,
            "endpoint": ENDPOINT,
            "definition": DEFINITION,
            "retry_enabled": False
        }

        write_json(
            destination / "request_attempt.json",
            attempt
        )

        print("\nSubmitting:", case, flush=True)

        start = time.perf_counter()

        try:

            response = requests.post(
                ENDPOINT,
                headers={
                    "Ocp-Apim-Subscription-Key": key
                },
                files={
                    "audio": (
                        path.name,
                        audio_bytes,
                        "audio/wav"
                    ),
                    "definition": (
                        None,
                        json.dumps(DEFINITION)
                    )
                },
                timeout=(30, 600),
                allow_redirects=False
            )

        except requests.RequestException as error:

            print(
                "Request failed:",
                type(error).__name__
            )

            print("Attempt evidence preserved.")

            raise SystemExit(1)

        elapsed = time.perf_counter() - start

        native_path = (
            destination / "native_response.json"
        )

        with native_path.open("xb") as file:

            file.write(response.content)

        metadata = {
            "case_id": case,
            "http_status": response.status_code,
            "audio_sha256": item["audio_sha256"],
            "audio_duration_seconds": duration,
            "runtime_seconds": elapsed,
            "real_time_factor": elapsed / duration,
            "native_sha256": sha256(native_path),
            "request_count": 1
        }

        write_json(
            destination / "request_metadata.json",
            metadata
        )

        if response.status_code != 200:

            raise SystemExit(
                f"HTTP {response.status_code}: "
                f"{case}. Native response preserved."
            )

        native = read_json(native_path)

        summary = {
            **metadata,
            **summarize_native(native, duration)
        }

        write_json(
            destination / "summary.json",
            summary
        )

        results.append(summary)

        print(json.dumps(summary, indent=2))

    total_runtime = sum(
        row["runtime_seconds"]
        for row in results
    )

    total_audio = sum(
        row["audio_duration_seconds"]
        for row in results
    )

    passed = all(
        row["technical_status"] == "PASS"
        for row in results
    )

    summary = {
        "experiment_id": EXPERIMENT,
        "consultations": len(results),
        "total_audio_seconds": total_audio,
        "total_runtime_seconds": total_runtime,
        "pooled_real_time_factor":
            total_runtime / total_audio,
        "total_word_entries": sum(
            row["word_count"] for row in results
        ),
        "api_requests": len(results),
        "reserved_cases_used": False,
        "reference_transcripts_supplied": False,
        "ground_truth_roles_supplied": False,
        "speaker_accuracy_evaluated": False,
        "clinical_role_accuracy_evaluated": False,
        "recording_results": results,
        "technical_status": (
            "PASS" if passed else "REVIEW"
        )
    }

    write_json(
        OUTPUT / "development_summary_v1.json",
        summary
    )

    evidence = {
        path.relative_to(OUTPUT).as_posix(): sha256(path)
        for path in sorted(OUTPUT.rglob("*"))
        if path.is_file()
    }

    write_json(
        OUTPUT / "evidence_sha256.json",
        evidence
    )

    print("\nDEVELOPMENT SUMMARY:")

    print(json.dumps(summary, indent=2))

    print(
        "\nAZURE MIXED DEVELOPMENT TECHNICAL STATUS:",
        summary["technical_status"]
    )


def main():

    parser = argparse.ArgumentParser()

    modes = parser.add_mutually_exclusive_group(
        required=True
    )

    modes.add_argument(
        "--dry-run", action="store_true"
    )

    modes.add_argument(
        "--prepare", action="store_true"
    )

    modes.add_argument(
        "--execute", action="store_true"
    )

    args = parser.parse_args()

    freeze = validate_inputs()

    print("\nConsultations:", freeze["consultations"])

    print(
        "Total audio seconds:",
        freeze["total_audio_seconds"]
    )

    if args.dry_run:

        print("API requests submitted: 0")
        print("\nAZURE MIXED DEVELOPMENT DRY RUN: PASS")

    elif args.prepare:

        OUTPUT.mkdir(parents=True, exist_ok=False)

        write_json(
            OUTPUT / "input_freeze_v1.json",
            freeze
        )

        print("API requests submitted: 0")
        print("\nAZURE MIXED DEVELOPMENT PREPARATION: PASS")

    else:

        execute(freeze)


if __name__ == "__main__":

    main()
