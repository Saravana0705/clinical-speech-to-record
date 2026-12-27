"""Resumable Azure MAI-Transcribe-2.5 development benchmark."""

import argparse
import hashlib
import json
import os
import time
import wave

from datetime import datetime, timezone
from pathlib import Path

import requests

from test_azure_full_length_synthetic import (
    MODEL,
    REGION,
    API_VERSION,
    ENDPOINT,
    DEFINITION,
    normalize,
    numeric
)

ROOT = Path(__file__).resolve().parents[1]

OUTPUT = (
    ROOT / "results/asr/"
    "azure_mai_transcribe_2_5_eu_dev_v1"
)

SOURCE_MANIFEST = (
    ROOT / "results/asr/"
    "deepgram_nova3_medical_eu_dev_v1/"
    "input_manifest_v3.json"
)

SPLIT = ROOT / "configs/primock57_split_v1.json"
AUDIO = ROOT / "data/raw/primock57/audio"

TIMEOUT = (120, 300)
ESTIMATED_USD_PER_HOUR = 0.10


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def save(path, data):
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


def prepare_inventory():

    split = read_json(SPLIT)
    development = set(split["development"])
    reserved = set(split["evaluation_reserved"])

    assert len(development) == 12
    assert len(reserved) == 45
    assert not development & reserved

    source = read_json(SOURCE_MANIFEST)
    entries = source["recordings"]

    expected = {
        (case, speaker)
        for case in development
        for speaker in ["doctor", "patient"]
    }

    actual = {
        (entry["case_id"], entry["speaker"])
        for entry in entries
    }

    assert len(entries) == 24
    assert actual == expected

    recordings = []

    for entry in entries:

        case = entry["case_id"]
        speaker = entry["speaker"]

        filename = f"{case}_{speaker}.wav"

        assert filename == entry["recording"]

        path = AUDIO / filename

        assert path.is_file()
        assert sha(path) == entry["audio_sha256"].lower()

        with wave.open(str(path), "rb") as wav:

            assert wav.getframerate() == 16000
            assert wav.getnchannels() == 1
            assert wav.getsampwidth() == 2
            assert wav.getcomptype() == "NONE"

            duration = (
                wav.getnframes() / wav.getframerate()
            )

        assert abs(
            duration - entry["duration_seconds"]
        ) < 0.001

        size = path.stat().st_size

        assert duration < 7200
        assert size < 250000000

        recordings.append({
            "case_id": case,
            "speaker": speaker,
            "recording": filename,
            "duration_seconds": round(duration, 3),
            "bytes": size,
            "audio_sha256": sha(path)
        })

    assert abs(
        sum(x["duration_seconds"] for x in recordings)
        - 12270.18
    ) < 0.001

    return recordings


def freeze_manifest(recordings):

    manifest = {
        "experiment_id": OUTPUT.name,
        "provider": "Microsoft Azure Speech",
        "requested_model": MODEL,
        "region": REGION,
        "api_version": API_VERSION,
        "endpoint": ENDPOINT,
        "definition": DEFINITION,
        "timeout_seconds": list(TIMEOUT),
        "automatic_retries": False,
        "reference_derived_prompting": False,
        "reserved_evaluation_cases_used": False,
        "source_manifest_sha256": sha(SOURCE_MANIFEST),
        "split_sha256": sha(SPLIT),
        "recordings": recordings
    }

    OUTPUT.mkdir(parents=True, exist_ok=True)

    path = OUTPUT / "input_manifest_v1.json"

    if path.exists():

        if read_json(path) != manifest:
            raise RuntimeError(
                "Frozen manifest mismatch."
            )

    else:
        save(path, manifest)

    return path


def parse_native(native, duration):

    phrases = native.get("phrases", [])

    transcript = " ".join(
        item.get("text", "")
        for item in native.get("combinedPhrases", [])
    ).strip()

    source = "combinedPhrases"

    if not transcript:

        transcript = " ".join(
            phrase.get("text", "")
            for phrase in phrases
        ).strip()

        source = "phrases"

    words = [
        word
        for phrase in phrases
        for word in phrase.get("words", [])
    ]

    invalid = backward = bounds = zero = overlap = 0

    previous_start = None
    previous_end = None

    for word in words:

        offset = word.get("offsetMilliseconds")
        length = word.get("durationMilliseconds")

        if not (
            numeric(offset)
            and numeric(length)
            and length >= 0
        ):
            invalid += 1
            continue

        start = offset / 1000
        end = (offset + length) / 1000

        bounds += int(
            start < -1e-6 or end > duration + 1e-6
        )

        zero += int(start == end)

        backward += int(
            previous_start is not None
            and start < previous_start - 1e-6
        )

        overlap += int(
            previous_end is not None
            and start < previous_end - 1e-6
        )

        previous_start = start
        previous_end = end

    word_text = " ".join(
        word.get("text", "") for word in words
    ).strip()

    word_match = (
        normalize(word_text) == normalize(transcript)
    )

    reported_ms = native.get("durationMilliseconds")

    reported = (
        reported_ms / 1000
        if numeric(reported_ms)
        else None
    )

    duration_match = (
        abs(reported - duration) <= 0.1
        if reported is not None
        else None
    )

    passed = bool(
        normalize(transcript)
        and normalize(word_text)
        and words
        and not (invalid or backward or bounds)
        and word_match
        and duration_match is not False
    )

    if not passed:
        status = "FAIL"

    elif duration_match is None:
        status = "REVIEW_REQUIRED"

    else:
        status = "PASS"

    return transcript, word_text, {
        "status": status,
        "returned_model": native.get("model"),
        "returned_model_version": native.get("modelVersion"),
        "reported_duration_seconds": reported,
        "duration_match": duration_match,
        "phrase_count": len(phrases),
        "word_count": len(words),
        "invalid_timestamps": invalid,
        "nonmonotonic_starts": backward,
        "out_of_bounds": bounds,
        "zero_duration": zero,
        "overlaps": overlap,
        "transcript_source": source,
        "word_text_matches_transcript": word_match
    }


def recording_directory(entry):

    return (
        OUTPUT / "recordings"
        / entry["case_id"]
        / entry["speaker"]
    )


def checkpoint_status(entry, manifest_hash):

    out = recording_directory(entry)

    if not out.exists():
        return "NOT_STARTED"

    required = [
        "request.json",
        "http.json",
        "native_response.json",
        "summary.json",
        "transcript.txt",
        "word_transcript.txt"
    ]

    if not all(
        (out / name).is_file()
        for name in required
    ):
        return "INCOMPLETE"

    summary = read_json(out / "summary.json")
    request = read_json(out / "request.json")

    assert request["manifest_sha256"] == manifest_hash
    assert request["audio_sha256"] == entry["audio_sha256"]

    assert sha(out / "native_response.json") == (
        summary["native_response_sha256"]
    )

    assert sha(out / "transcript.txt") == (
        summary["transcript_sha256"]
    )

    assert sha(out / "word_transcript.txt") == (
        summary["word_transcript_sha256"]
    )

    return summary["status"]


def infer_recording(entry, key, manifest_hash):

    out = recording_directory(entry)

    audio_path = AUDIO / entry["recording"]
    audio = audio_path.read_bytes()

    assert hashlib.sha256(audio).hexdigest() == (
        entry["audio_sha256"]
    )

    out.mkdir(parents=True, exist_ok=False)

    request = {
        **entry,
        "provider": "Microsoft Azure Speech",
        "endpoint": ENDPOINT,
        "region": REGION,
        "api_version": API_VERSION,
        "requested_model": MODEL,
        "definition": DEFINITION,
        "manifest_sha256": manifest_hash,
        "timestamp_utc": utc_now(),
        "script_sha256": sha(Path(__file__)),
        "requests_version": requests.__version__,
        "timeout_seconds": list(TIMEOUT),
        "automatic_retries": False
    }

    save(out / "request.json", request)

    started = time.perf_counter()

    try:

        response = requests.post(
            ENDPOINT,
            headers={
                "Ocp-Apim-Subscription-Key": key
            },
            files={
                "audio": (
                    audio_path.name,
                    audio,
                    "audio/wav"
                ),
                "definition": (
                    None,
                    json.dumps(DEFINITION)
                )
            },
            timeout=TIMEOUT,
            allow_redirects=False
        )

    except requests.RequestException as exc:

        save(out / "error.json", {
            "exception_type": type(exc).__name__,
            "elapsed_seconds": (
                time.perf_counter() - started
            )
        })

        raise RuntimeError(
            "Request failed; evidence retained; "
            "no automatic retry."
        ) from None

    elapsed = time.perf_counter() - started

    native_path = out / "native_response.json"
    native_path.write_bytes(response.content)

    request_id = (
        response.headers.get("apim-request-id")
        or response.headers.get("x-ms-request-id")
    )

    save(out / "http.json", {
        "status": response.status_code,
        "request_id": request_id,
        "elapsed_seconds": elapsed
    })

    if response.status_code != 200:

        raise RuntimeError(
            f"HTTP {response.status_code}; "
            "response preserved; no automatic retry."
        )

    native = response.json()

    transcript, word_text, summary = parse_native(
        native,
        entry["duration_seconds"]
    )

    transcript_path = out / "transcript.txt"
    word_path = out / "word_transcript.txt"

    transcript_path.write_text(
        transcript,
        encoding="utf-8"
    )

    word_path.write_text(
        word_text,
        encoding="utf-8"
    )

    summary.update({
        **entry,
        "dataset_audio_used": True,
        "requested_model": MODEL,
        "request_id": request_id,
        "request_elapsed_seconds": elapsed,
        "real_time_factor": (
            elapsed / entry["duration_seconds"]
        ),
        "native_response_sha256": sha(native_path),
        "transcript_sha256": sha(transcript_path),
        "word_transcript_sha256": sha(word_path),
        "actual_cost_usd": None
    })

    save(out / "summary.json", summary)

    print(
        summary["status"],
        "| Words:", summary["word_count"],
        "| Runtime:", round(elapsed, 2),
        "| RTF:", round(summary["real_time_factor"], 4),
        "| Overlaps:", summary["overlaps"],
        flush=True
    )

    if summary["status"] != "PASS":
        raise RuntimeError(
            "Result requires review; native response preserved."
        )


def main():

    parser = argparse.ArgumentParser(description=__doc__)

    selection = parser.add_mutually_exclusive_group()

    selection.add_argument("--case-id")
    selection.add_argument("--all", action="store_true")

    parser.add_argument("--execute", action="store_true")

    args = parser.parse_args()

    if args.execute and not (args.case_id or args.all):
        parser.error(
            "Execution requires --case-id or --all."
        )

    assert MODEL == "MAI-Transcribe-2.5"
    assert REGION == "northeurope"
    assert API_VERSION == "2025-10-15"

    recordings = prepare_inventory()

    selected = [
        entry for entry in recordings
        if args.case_id is None
        or entry["case_id"] == args.case_id
    ]

    if args.case_id and len(selected) != 2:
        parser.error("Not a development consultation.")

    manifest = freeze_manifest(recordings)
    manifest_hash = sha(manifest)

    pending = []

    for entry in selected:

        status = checkpoint_status(entry, manifest_hash)

        print(entry["recording"], "|", status)

        if status == "NOT_STARTED":
            pending.append(entry)

        elif status != "PASS":
            raise RuntimeError(
                "Existing incomplete or failed checkpoint. "
                "Review before further requests."
            )

    duration = sum(
        x["duration_seconds"] for x in pending
    )

    print("\nExperiment:", OUTPUT.name)
    print("Frozen input manifest: PASS")
    print("Selected recordings:", len(selected))
    print("Completed checkpoints:", len(selected) - len(pending))
    print("Pending recordings:", len(pending))
    print("Pending audio seconds:", round(duration, 2))
    print(
        "Estimated pending cost USD:",
        round(duration / 3600 * ESTIMATED_USD_PER_HOUR, 4)
    )
    print("Reserved evaluation cases used: False")

    if not args.execute:

        print("\nDRY RUN: PASS")
        print("API requests submitted: 0")
        return

    key = os.environ.get("AZURE_SPEECH_KEY", "")

    assert len(key) >= 20
    assert key == key.strip()
    assert os.environ.get("AZURE_SPEECH_REGION") == REGION

    for entry in pending:

        print(
            "\nSubmitting:", entry["recording"],
            "| Duration:", entry["duration_seconds"],
            flush=True
        )

        infer_recording(entry, key, manifest_hash)

    print("\nSELECTED DEVELOPMENT EXECUTION: PASS")


if __name__ == "__main__":
    main()
