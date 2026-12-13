
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import requests


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "results/asr/api_connectivity_test"

AUDIO_PATH = OUTPUT_DIR / "synthetic_clinical_v1.wav"
RESPONSE_PATH = OUTPUT_DIR / "deepgram_native_response_v1.json"
SUMMARY_PATH = OUTPUT_DIR / "deepgram_connectivity_summary_v1.json"

ENDPOINT = "https://api.eu.deepgram.com/v1/listen"

PARAMS = {
    "model": "nova-3-medical",
    "language": "en",
    "mip_opt_out": "true",
    "punctuate": "true",
    "smart_format": "false",
    "filler_words": "true",
    "diarize": "false",
}


def main():
    api_key = os.getenv("DEEPGRAM_API_KEY")

    if not api_key:
        raise RuntimeError("DEEPGRAM_API_KEY is not configured.")

    if len(api_key) < 20:
        raise RuntimeError(
            "DEEPGRAM_API_KEY appears incomplete. "
            "Please configure the full API key."
        )

    if api_key != api_key.strip():
        raise RuntimeError(
            "DEEPGRAM_API_KEY contains surrounding whitespace."
        )

    if not AUDIO_PATH.is_file():
        raise FileNotFoundError(AUDIO_PATH)

    if RESPONSE_PATH.exists() or SUMMARY_PATH.exists():
        raise FileExistsError(
            "Previous test output exists. "
            "Stopping to prevent duplicate API usage."
        )

    audio = AUDIO_PATH.read_bytes()

    if len(audio) > 2_000_000:
        raise ValueError("Synthetic test audio exceeds size limit.")

    print("Endpoint:", ENDPOINT)
    print("Request parameters:", PARAMS)
    print("Audio bytes:", len(audio))
    print("Submitting one synthetic audio request...")

    started = time.perf_counter()

    response = requests.post(
        ENDPOINT,
        params=PARAMS,
        headers={
            "Authorization": f"Token {api_key}",
            "Content-Type": "audio/wav",
        },
        data=audio,
        timeout=(10, 120),
        allow_redirects=False,
    )

    elapsed = time.perf_counter() - started

    print("HTTP status:", response.status_code)

    if response.status_code != 200:
        print("Request URL:", response.request.url)
        print("Response reason:", response.reason)
        print("Response headers:", dict(response.headers))
        print("Response body length:", len(response.content))
        print("API error:", repr(response.text[:2000]))

        error_path = OUTPUT_DIR / (
            "deepgram_error_"
            + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
            + ".json"
        )

        error_details = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "endpoint": ENDPOINT,
            "request_parameters": PARAMS,
            "http_status": response.status_code,
            "response_reason": response.reason,
            "response_headers": dict(response.headers),
            "response_body": response.text,
        }

        with error_path.open("x", encoding="utf-8") as file:
            json.dump(error_details, file, indent=2)

        print("Error details saved:", error_path)

        raise RuntimeError("Deepgram connectivity test failed.")

    result = response.json()

    with RESPONSE_PATH.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, ensure_ascii=False)

    metadata = result["metadata"]
    alternative = result["results"]["channels"][0]["alternatives"][0]

    transcript = alternative.get("transcript", "")
    words = alternative.get("words", [])

    timestamps_valid = bool(words) and all(
        "start" in word
        and "end" in word
        and 0 <= word["start"] <= word["end"]
        for word in words
    )

    summary = {
        "test_type": "synthetic_connectivity_only",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "endpoint": ENDPOINT,
        "request_parameters": PARAMS,
        "audio_sha256": hashlib.sha256(audio).hexdigest(),
        "http_status": response.status_code,
        "request_id": metadata.get("request_id"),
        "model_info": metadata.get("model_info"),
        "audio_duration_seconds": metadata.get("duration"),
        "request_elapsed_seconds": elapsed,
        "transcript": transcript,
        "word_count": len(words),
        "basic_timestamp_validation": timestamps_valid,
        "first_three_words": words[:3],
        "last_three_words": words[-3:],
        "provider_log_opt_out_verified": False,
    }

    with SUMMARY_PATH.open("x", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)

    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if not transcript or not timestamps_valid:
        raise RuntimeError("Transcript or timestamp validation failed.")

    print("Connectivity test: PASS")
    print("Provider privacy log verification: PENDING")


if __name__ == "__main__":
    main()
