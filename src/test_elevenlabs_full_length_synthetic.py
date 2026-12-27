"""Synthetic-only ElevenLabs Scribe v2 Medical feasibility."""

import argparse
import hashlib
import json
import math
import os
import re
import time
import wave

from datetime import datetime, timezone
from pathlib import Path

import jiwer
import requests


ROOT = (
    Path(__file__).resolve().parents[1]
    / "results/asr/api_full_length_synthetic_v1"
)

ENDPOINT = "https://api.elevenlabs.io/v1/speech-to-text"

PARAMETERS = {
    "model_id": "scribe_v2_medical",
    "language_code": "eng",
    "timestamps_granularity": "word",
    "diarize": "false",
    "tag_audio_events": "false",
    "no_verbatim": "false"
}

INPUTS = {
    "2min": (
        120,
        "1a17382cd3bfc16b48df3ca99094a1b573523aa562e3a097da67efeddf70d197",
        "09a2b3887f578b22aa2fa9f537d495036ffd381079f1c519611f62931a1e9778"
    ),
    "15min": (
        900,
        "0dea2aecad7a4e5808d28bc4b91951425efbebe9700b1444605633c0605dbccf",
        "85a36e2f8d414f8875a6e89fc4fa51213c903d1fb94b82895790a8a93a5d9241"
    )
}


def sha256(data):

    return hashlib.sha256(data).hexdigest()


def save_json(path, data):

    with path.open("x", encoding="utf-8") as file:

        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        )


def normalize(text):

    return " ".join(
        re.sub(
            r"[^a-z0-9\s]",
            " ",
            text.lower()
        ).split()
    )


def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--recording",
        required=True,
        choices=INPUTS
    )

    parser.add_argument(
        "--execute",
        action="store_true"
    )

    args = parser.parse_args()

    duration, expected_audio, expected_reference = (
        INPUTS[args.recording]
    )

    name = f"synthetic_clinical_{args.recording}_v1"

    audio_path = ROOT / f"{name}.wav"

    reference_path = ROOT / f"{name}.txt"

    manifest = json.loads(
        (ROOT / "synthetic_audio_manifest_v1.json")
        .read_text(encoding="utf-8-sig")
    )

    assert manifest["dataset_audio_used"] is False

    entry, = [
        item
        for item in manifest["recordings"]
        if item["name"] == name
    ]

    audio_bytes = audio_path.read_bytes()
    reference_bytes = reference_path.read_bytes()

    assert (
        sha256(audio_bytes)
        == expected_audio
        == entry["audio_sha256"]
    )

    assert (
        sha256(reference_bytes)
        == expected_reference
        == entry["reference_sha256"]
    )

    assert entry["duration_seconds"] == duration

    with wave.open(str(audio_path), "rb") as audio:

        assert audio.getframerate() == 16000
        assert audio.getnchannels() == 1
        assert audio.getsampwidth() == 2
        assert audio.getcomptype() == "NONE"
        assert audio.getnframes() == duration * 16000

    print("Synthetic input verification: PASS")
    print("Recording:", name)
    print("Duration seconds:", duration)
    print("Requested model:", PARAMETERS["model_id"])
    print("Dataset audio used: False")

    if not args.execute:

        print("\nDRY RUN: PASS")
        print("No API requests submitted.")

        return

    key = os.environ.get(
        "ELEVENLABS_API_KEY",
        ""
    )

    if len(key) < 20 or key != key.strip():

        raise ValueError(
            "Missing or incomplete ElevenLabs API key."
        )

    output = ROOT / "elevenlabs" / name

    output.mkdir(
        parents=True,
        exist_ok=False
    )

    save_json(
        output / "request.json",
        {
            "endpoint": ENDPOINT,
            "parameters": PARAMETERS,
            "enable_logging": True,
            "zero_retention_mode_requested": False,
            "workspace_training_opt_out_observed": True,
            "dataset_audio_used": False,
            "audio_sha256": expected_audio,
            "reference_sha256": expected_reference,
            "input_duration_seconds": duration,
            "timestamp_utc": datetime.now(
                timezone.utc
            ).isoformat(),
            "script_sha256": sha256(
                Path(__file__).read_bytes()
            ),
            "timeout_seconds": [30, 600]
        }
    )

    started = time.perf_counter()

    try:

        response = requests.post(
            ENDPOINT,
            params={"enable_logging": "true"},
            headers={"xi-api-key": key},
            files={
                "file": (
                    audio_path.name,
                    audio_bytes,
                    "audio/wav"
                )
            },
            data=PARAMETERS,
            timeout=(30, 600),
            allow_redirects=False
        )

    except requests.RequestException as exc:

        save_json(
            output / "error.json",
            {
                "exception_type": type(exc).__name__,
                "elapsed_seconds": (
                    time.perf_counter() - started
                )
            }
        )

        raise RuntimeError(
            "Request failed; no automatic retry."
        ) from None

    elapsed = time.perf_counter() - started

    (output / "native_response.json").write_bytes(
        response.content
    )

    save_json(
        output / "http.json",
        {
            "status": response.status_code,
            "request_id": response.headers.get(
                "request-id"
            ),
            "elapsed_seconds": elapsed
        }
    )

    print("HTTP status:", response.status_code)

    if response.status_code != 200:

        raise RuntimeError(
            "HTTP failure; response preserved."
        )

    result = response.json()

    transcript = result.get("text", "")

    tokens = result.get("words", [])

    words = [
        token
        for token in tokens
        if token.get("type") == "word"
    ]

    invalid = 0
    backward = 0
    bounds = 0
    zero = 0
    overlap = 0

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
            and end >= start
        ):

            invalid += 1
            continue

        bounds += int(
            start < -1e-6
            or end > duration + 1e-6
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

    reference = normalize(
        reference_bytes.decode("utf-8-sig")
    )

    hypothesis = normalize(transcript)

    score = jiwer.process_words(
        reference,
        hypothesis
    )

    reconstructed = normalize(
        "".join(
            token.get("text", "")
            for token in tokens
        )
    )

    text_match = reconstructed == hypothesis

    passed = bool(
        transcript.strip()
        and words
        and not (
            invalid or backward or bounds
        )
        and text_match
    )

    summary = {
        "status": "PASS" if passed else "REVIEW",
        "dataset_audio_used": False,
        "requested_model": PARAMETERS["model_id"],
        "returned_model_id": result.get("model_id"),
        "returned_model_version": result.get(
            "model_version"
        ),
        "request_id": response.headers.get(
            "request-id"
        ),
        "transcription_id": result.get(
            "transcription_id"
        ),
        "language_code": result.get("language_code"),
        "input_duration_seconds": duration,
        "reported_duration_seconds": None,
        "request_elapsed_seconds": elapsed,
        "real_time_factor": elapsed / duration,
        "native_token_count": len(tokens),
        "word_count": len(words),
        "invalid_timestamps": invalid,
        "nonmonotonic_starts": backward,
        "out_of_bounds": bounds,
        "zero_duration": zero,
        "overlaps": overlap,
        "reference_words": len(reference.split()),
        "substitutions": score.substitutions,
        "deletions": score.deletions,
        "insertions": score.insertions,
        "diagnostic_wer": score.wer,
        "diagnostic_cer": jiwer.cer(
            reference,
            hypothesis
        ),
        "normalization": (
            "lowercase ASCII alphanumeric; "
            "punctuation replaced by spaces; "
            "whitespace collapsed"
        ),
        "token_text_matches_transcript": text_match,
        "workspace_training_opt_out_observed": True,
        "provider_zero_retention_verified": False,
        "actual_cost_usd": None,
        "actual_credits_used": None
    }

    (output / "transcript.txt").write_text(
        transcript,
        encoding="utf-8"
    )

    save_json(
        output / "summary.json",
        summary
    )

    print(json.dumps(summary, indent=2))

    print(
        "\nELEVENLABS SYNTHETIC FEASIBILITY:",
        summary["status"]
    )


if __name__ == "__main__":

    main()
