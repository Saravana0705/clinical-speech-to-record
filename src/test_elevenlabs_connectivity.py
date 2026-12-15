
import hashlib
import json
import os
import time
import wave
from datetime import datetime, timezone
from pathlib import Path

import requests


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "results/asr/api_connectivity_test"
AUDIO_PATH = OUTPUT_DIR / "synthetic_clinical_v1.wav"

ENDPOINT = "https://api.elevenlabs.io/v1/speech-to-text"

EXPECTED_AUDIO_SHA256 = (
    "437a3bce846719231106fa2ee645b217"
    "488eafedb596b0c21410a5618f71541f"
)

EXPECTED_TEXT = (
    "The patient reports a dry cough for three days. "
    "There is no history of asthma. "
    "The patient is not taking any medication. "
    "Paracetamol was recommended for pain relief. "
    "A follow-up appointment is scheduled for next week."
)

CONFIG = {
    "model_id": "scribe_v2_medical",
    "language_code": "eng",
    "timestamps_granularity": "word",
    "diarize": "false",
    "tag_audio_events": "false",
    "no_verbatim": "false",
}


def save_json(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)


def main():
    api_key = os.getenv("ELEVENLABS_API_KEY", "")

    if len(api_key) < 20:
        raise RuntimeError(
            "ElevenLabs API key missing or incomplete."
        )

    if api_key != api_key.strip():
        raise RuntimeError(
            "API key contains surrounding whitespace."
        )

    if not AUDIO_PATH.is_file():
        raise FileNotFoundError(AUDIO_PATH)

    audio_bytes = AUDIO_PATH.read_bytes()
    audio_sha256 = hashlib.sha256(audio_bytes).hexdigest()

    if audio_sha256 != EXPECTED_AUDIO_SHA256:
        raise RuntimeError(
            "Synthetic audio hash mismatch. Upload blocked."
        )

    with wave.open(str(AUDIO_PATH), "rb") as wav:
        duration = wav.getnframes() / wav.getframerate()

    native_path = OUTPUT_DIR / (
        "elevenlabs_native_response_v1.json"
    )

    summary_path = OUTPUT_DIR / (
        "elevenlabs_connectivity_summary_v1.json"
    )

    if native_path.exists() or summary_path.exists():
        raise RuntimeError(
            "Previous test artifacts exist. "
            "Inspect them before submitting another request."
        )

    print("Endpoint:", ENDPOINT)
    print("Request configuration:", CONFIG)
    print("Audio duration:", duration)
    print("Synthetic audio hash: PASS")
    print("Submitting one synthetic audio request...")

    started = time.perf_counter()

    response = requests.post(
        ENDPOINT,
        headers={"xi-api-key": api_key},
        data=CONFIG,
        files={
            "file": (
                AUDIO_PATH.name,
                audio_bytes,
                "audio/wav",
            )
        },
        timeout=(10, 180),
        allow_redirects=False,
    )

    elapsed = time.perf_counter() - started

    print("HTTP status:", response.status_code)

    if response.status_code != 200:
        error_path = OUTPUT_DIR / (
            "elevenlabs_error_"
            + datetime.now(timezone.utc).strftime(
                "%Y%m%d_%H%M%S_%f"
            )
            + ".json"
        )

        save_json(error_path, {
            "http_status": response.status_code,
            "request_configuration": CONFIG,
            "response_body": response.text,
        })

        print("Error details saved:", error_path)
        raise RuntimeError("ElevenLabs request failed.")

    result = response.json()

    save_json(native_path, result)

    transcript = result.get("text") or ""
    all_items = result.get("words") or []

    # ElevenLabs may return spaces and audio events
    # alongside actual spoken words.
    words = [
        item for item in all_items
        if item.get("type") == "word"
    ]

    timestamps_valid = bool(words) and all(
        isinstance(word.get("start"), (int, float))
        and isinstance(word.get("end"), (int, float))
        and 0 <= word["start"] <= word["end"]
        <= duration + 0.05
        for word in words
    )

    timestamps_monotonic = timestamps_valid and all(
        words[i]["start"] >= words[i - 1]["start"]
        for i in range(1, len(words))
    )

    summary = {
        "test_type": "synthetic_connectivity_only",
        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "endpoint": ENDPOINT,
        "request_configuration": CONFIG,
        "audio_sha256": audio_sha256,
        "audio_duration_seconds": duration,
        "http_status": response.status_code,
        "request_id": response.headers.get("request-id"),
        "character_cost_header": response.headers.get(
            "character-cost"
        ),
        "requested_model": CONFIG["model_id"],
        "returned_model_id": result.get("model_id"),
        "returned_model_version": result.get(
            "model_version"
        ),
        "language_code": result.get("language_code"),
        "language_probability": result.get(
            "language_probability"
        ),
        "request_elapsed_seconds": elapsed,
        "transcript": transcript,
        "exact_text_match": transcript == EXPECTED_TEXT,
        "native_item_count": len(all_items),
        "word_count": len(words),
        "timestamp_unit": "seconds",
        "basic_timestamp_validation": timestamps_valid,
        "timestamps_monotonic": timestamps_monotonic,
        "first_three_words": words[:3],
        "last_three_words": words[-3:],
        "provider_log_verified": False,
        "model_improvement_opt_out_verified": False,
        "dataset_audio_uploaded": False,
    }

    save_json(summary_path, summary)

    print(json.dumps(summary, indent=2))

    if not (
        transcript.strip()
        and timestamps_valid
        and timestamps_monotonic
    ):
        raise RuntimeError(
            "Transcript or timestamp validation failed."
        )

    print("Connectivity test: PASS")
    print("Provider model verification: PENDING")
    print("Provider privacy verification: PENDING")


if __name__ == "__main__":
    main()
