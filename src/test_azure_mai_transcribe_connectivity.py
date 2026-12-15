
import hashlib
import json
import os
import re
import time
import wave
from datetime import datetime, timezone
from pathlib import Path

import requests


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/asr/api_connectivity_test"
AUDIO = OUTPUT / "synthetic_clinical_v1.wav"

EXPECTED_SHA256 = (
    "437a3bce846719231106fa2ee645b217488"
    "eafedb596b0c21410a5618f71541f"
)

EXPECTED_TEXT = (
    "The patient reports a dry cough for three days. "
    "There is no history of asthma. "
    "The patient is not taking any medication. "
    "Paracetamol was recommended for pain relief. "
    "A follow-up appointment is scheduled for next week."
)

MODEL = "MAI-Transcribe-2.5"
API_VERSION = "2025-10-15"
REGION = "northeurope"
RESOURCE = "clinical-asr-benchmark-speech"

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


def save_json(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)


def normalize(text):
    return " ".join(
        re.sub(r"[^\w\s]", "", text.lower()).split()
    )


def main():
    key = os.environ.get("AZURE_SPEECH_KEY", "")
    region = os.environ.get("AZURE_SPEECH_REGION", "")

    if not key:
        raise RuntimeError("Azure Speech key is missing.")

    if region != REGION:
        raise RuntimeError("Unexpected Azure Speech region.")

    audio_hash = hashlib.sha256(
        AUDIO.read_bytes()
    ).hexdigest()

    if audio_hash != EXPECTED_SHA256:
        raise RuntimeError("Synthetic audio hash mismatch.")

    with wave.open(str(AUDIO), "rb") as wav:
        duration = wav.getnframes() / wav.getframerate()

    request_path = OUTPUT / "azure_mai_request_v1.json"
    native_path = OUTPUT / "azure_mai_native_v1.json"
    summary_path = OUTPUT / "azure_mai_summary_v1.json"
    error_path = OUTPUT / "azure_mai_error_v1.json"

    for path in (
        request_path, native_path,
        summary_path, error_path
    ):
        if path.exists():
            raise FileExistsError(
                f"Existing evidence must not be overwritten: {path}"
            )

    request_metadata = {
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "provider": "Microsoft Azure Speech",
        "requested_model": MODEL,
        "api_version": API_VERSION,
        "region": REGION,
        "endpoint": ENDPOINT,
        "definition": DEFINITION,
        "audio_file": AUDIO.name,
        "audio_sha256": audio_hash,
        "audio_duration_seconds": duration,
        "synthetic_audio_only": True,
        "requests_version": requests.__version__
    }

    save_json(request_path, request_metadata)

    print("Audio SHA256: PASS")
    print("Region:", REGION)
    print("Requested model:", MODEL)
    print("API version:", API_VERSION)
    print("Audio duration:", round(duration, 4))
    print("Sending synthetic audio only...")

    started = time.perf_counter()

    try:
        with AUDIO.open("rb") as audio_file:
            response = requests.post(
                ENDPOINT,
                headers={
                    "Ocp-Apim-Subscription-Key": key
                },
                files={
                    "audio": (
                        AUDIO.name,
                        audio_file,
                        "audio/wav"
                    ),
                    "definition": (
                        None,
                        json.dumps(DEFINITION)
                    )
                },
                timeout=(30, 180),
                allow_redirects=False
            )
    except requests.RequestException as exc:
        save_json(error_path, {
            "error_type": type(exc).__name__,
            "elapsed_seconds": time.perf_counter() - started
        })
        raise RuntimeError(
            "Azure request failed. Review saved error evidence."
        ) from None

    elapsed = time.perf_counter() - started

    print("HTTP status:", response.status_code)

    if response.status_code != 200:
        save_json(error_path, {
            "http_status": response.status_code,
            "response_body": response.text,
            "elapsed_seconds": elapsed
        })
        print(response.text)
        raise RuntimeError("Azure API request failed.")

    native = response.json()
    save_json(native_path, native)

    transcript = " ".join(
        item.get("text", "")
        for item in native.get("combinedPhrases", [])
    ).strip()

    phrases = native.get("phrases", [])

    if not transcript:
        transcript = " ".join(
            phrase.get("text", "")
            for phrase in phrases
        ).strip()

    words = [
        word
        for phrase in phrases
        for word in phrase.get("words", [])
    ]

    invalid = 0
    nonmonotonic = 0
    zero_duration = 0
    previous_start = -1

    for word in words:
        offset = word.get("offsetMilliseconds")
        length = word.get("durationMilliseconds")

        if not isinstance(offset, (int, float)):
            invalid += 1
            continue

        if not isinstance(length, (int, float)):
            invalid += 1
            continue

        start = offset / 1000
        end = (offset + length) / 1000

        if (
            start < 0
            or end < start
            or end > duration + 0.1
        ):
            invalid += 1

        if start < previous_start:
            nonmonotonic += 1

        if length == 0:
            zero_duration += 1

        previous_start = start

    word_text = " ".join(
        word.get("text", "") for word in words
    )

    timestamp_pass = (
        bool(words)
        and invalid == 0
        and nonmonotonic == 0
    )

    word_match = (
        normalize(word_text) == normalize(transcript)
    )

    exact_match = (
        normalize(transcript) == normalize(EXPECTED_TEXT)
    )

    technical_pass = (
        bool(transcript)
        and timestamp_pass
        and word_match
    )

    summary = {
        **request_metadata,
        "http_status": response.status_code,
        "request_id": (
            response.headers.get("apim-request-id")
            or response.headers.get("x-ms-request-id")
        ),
        "returned_model": native.get("model"),
        "returned_model_version": native.get("modelVersion"),
        "elapsed_seconds": elapsed,
        "expected_text": EXPECTED_TEXT,
        "transcript": transcript,
        "returned_word_count": len(words),
        "invalid_timestamps": invalid,
        "nonmonotonic_starts": nonmonotonic,
        "zero_duration_words": zero_duration,
        "timestamp_validation_pass": timestamp_pass,
        "word_transcript_match": word_match,
        "normalized_exact_match": exact_match,
        "technical_pass": technical_pass,
        "native_response_sha256": hashlib.sha256(
            native_path.read_bytes()
        ).hexdigest()
    }

    save_json(summary_path, summary)

    print("\n--- Transcription ---")
    print(transcript)

    print("\n--- Validation ---")
    print("API call: PASS")
    print("Returned word count:", len(words))
    print("Invalid timestamps:", invalid)
    print("Nonmonotonic starts:", nonmonotonic)
    print("Zero-duration words:", zero_duration)
    print(
        "Timestamp validation:",
        "PASS" if timestamp_pass else "FAIL"
    )
    print("Word/transcript match:", word_match)
    print("Normalized exact match:", exact_match)
    print("Elapsed seconds:", round(elapsed, 4))
    print("Native response:", native_path)
    print("Summary:", summary_path)

    if not technical_pass:
        raise RuntimeError(
            "Technical validation failed. Preserve evidence."
        )

    print("\nAzure MAI-Transcribe connectivity: PASS")


if __name__ == "__main__":
    main()
