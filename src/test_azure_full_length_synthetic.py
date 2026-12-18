
"""Synthetic-only Azure ASR duration test; no dataset paths accepted."""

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

MODEL = "MAI-Transcribe-2.5"
REGION = "northeurope"
API_VERSION = "2025-10-15"

ENDPOINT = (
    f"https://{REGION}.api.cognitive.microsoft.com"
    "/speechtotext/transcriptions:transcribe"
    f"?api-version={API_VERSION}"
)

DEFINITION = {
    "locales": ["en"],
    "enhancedMode": {
        "enabled": True,
        "model": MODEL,
        "modelOptions": {
            "transcribeStyle": "verbatim",
            "timestamps": "word"
        }
    },
    "diarization": {
        "enabled": False
    }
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


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save(path, data):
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
        re.sub(r"[^a-z0-9\s]", " ", text.lower()).split()
    )


def numeric(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--recording",
        required=True,
        choices=INPUTS
    )

    parser.add_argument(
        "--verify-only",
        action="store_true"
    )

    args = parser.parse_args()

    duration, audio_hash, ref_hash = INPUTS[args.recording]

    name = f"synthetic_clinical_{args.recording}_v1"

    manifest = json.loads(
        (ROOT / "synthetic_audio_manifest_v1.json")
        .read_text(encoding="utf-8-sig")
    )

    entry, = [
        item for item in manifest["recordings"]
        if item["name"] == name
    ]

    audio_path = ROOT / (name + ".wav")
    audio = audio_path.read_bytes()
    reference = (ROOT / (name + ".txt")).read_bytes()

    if not (
        manifest["dataset_audio_used"] is False
        and sha(audio) == audio_hash == entry["audio_sha256"]
        and sha(reference) == ref_hash == entry["reference_sha256"]
        and entry["duration_seconds"] == duration
    ):
        raise ValueError("Synthetic input identity verification failed")

    with wave.open(str(audio_path), "rb") as wav:
        actual_format = (
            wav.getframerate(),
            wav.getnchannels(),
            wav.getsampwidth(),
            wav.getcomptype(),
            wav.getnframes()
        )

    expected_format = (
        16000, 1, 2, "NONE", duration * 16000
    )

    if actual_format != expected_format:
        raise ValueError("Synthetic audio format mismatch")

    print(
        "Synthetic input verification: PASS",
        name,
        duration,
        flush=True
    )

    if args.verify_only:
        return

    key = os.getenv("AZURE_SPEECH_KEY", "")
    region = os.getenv("AZURE_SPEECH_REGION", "")

    if len(key) < 20 or key != key.strip():
        raise ValueError("Missing or incomplete Azure Speech key")

    if region != REGION:
        raise ValueError("Unexpected Azure Speech region")

    out = ROOT / "azure" / name
    out.mkdir(parents=True, exist_ok=False)

    save(out / "request.json", {
        "provider": "Microsoft Azure Speech",
        "endpoint": ENDPOINT,
        "region": REGION,
        "api_version": API_VERSION,
        "requested_model": MODEL,
        "definition": DEFINITION,
        "dataset_audio_used": False,
        "audio_file": audio_path.name,
        "audio_sha256": audio_hash,
        "reference_sha256": ref_hash,
        "duration_seconds": duration,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "script_sha256": sha(Path(__file__).read_bytes()),
        "requests_version": requests.__version__,
        "timeout_seconds": [30, 300]
    })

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
            timeout=(30, 300),
            allow_redirects=False
        )

    except requests.RequestException as exc:
        save(out / "error.json", {
            "exception_type": type(exc).__name__,
            "elapsed_seconds": time.perf_counter() - started
        })

        raise RuntimeError(
            "Request failed; inspect saved evidence before retrying"
        ) from None

    elapsed = time.perf_counter() - started

    (out / "native_response.json").write_bytes(response.content)

    request_id = (
        response.headers.get("apim-request-id")
        or response.headers.get("x-ms-request-id")
    )

    save(out / "http.json", {
        "status": response.status_code,
        "elapsed_seconds": elapsed,
        "request_id": request_id
    })

    print("HTTP status:", response.status_code)

    if response.status_code != 200:
        raise RuntimeError(
            "HTTP failure; response preserved; no automatic retry"
        )

    native = response.json()

    transcript = " ".join(
        item.get("text", "")
        for item in native.get("combinedPhrases", [])
    ).strip()

    phrases = native.get("phrases", [])

    transcript_source = "combinedPhrases"

    if not transcript:
        transcript = " ".join(
            phrase.get("text", "")
            for phrase in phrases
        ).strip()

        transcript_source = "phrases"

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

    r = normalize(reference.decode("utf-8-sig"))
    h = normalize(transcript)

    score = jiwer.process_words(r, h)

    word_match = normalize(
        " ".join(word.get("text", "") for word in words)
    ) == h

    reported_ms = native.get("durationMilliseconds")

    reported_duration = (
        reported_ms / 1000
        if numeric(reported_ms)
        else None
    )

    duration_match = (
        abs(reported_duration - duration) <= 0.1
        if reported_duration is not None
        else None
    )

    passed = bool(
        transcript.strip()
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

    summary = {
        "status": status,
        "dataset_audio_used": False,
        "request_id": request_id,
        "requested_model": MODEL,
        "returned_model": native.get("model"),
        "returned_model_version": native.get("modelVersion"),
        "input_duration_seconds": duration,
        "reported_duration_seconds": reported_duration,
        "duration_match": duration_match,
        "request_elapsed_seconds": elapsed,
        "real_time_factor": elapsed / duration,
        "phrase_count": len(phrases),
        "word_count": len(words),
        "invalid_timestamps": invalid,
        "nonmonotonic_starts": backward,
        "out_of_bounds": bounds,
        "zero_duration": zero,
        "overlaps": overlap,
        "reference_words": len(r.split()),
        "substitutions": score.substitutions,
        "deletions": score.deletions,
        "insertions": score.insertions,
        "diagnostic_wer": score.wer,
        "diagnostic_cer": jiwer.cer(r, h),
        "normalization": (
            "lowercase ASCII alphanumeric; punctuation "
            "replaced by spaces; whitespace collapsed"
        ),
        "transcript_source": transcript_source,
        "word_text_matches_transcript": word_match,
        "actual_cost_usd": None,
        "data_handling_eligibility": "pending"
    }

    save(out / "summary.json", summary)

    (out / "transcript.txt").write_text(
        transcript,
        encoding="utf-8"
    )

    print(json.dumps(summary, indent=2))

    if status != "PASS":
        raise RuntimeError(
            "Validation requires review; inspect preserved evidence"
        )


if __name__ == "__main__":
    main()
