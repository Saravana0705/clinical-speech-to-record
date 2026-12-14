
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

BASE_URL = "https://api.assemblyai.com"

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
    "speech_models": ["universal-3-pro"],
    "domain": "medical-v1",
    "language_code": "en",
    "speaker_labels": False,
    "punctuate": True,
}


def save_json(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)


def check_response(response, stage):
    print(f"{stage} HTTP status:", response.status_code)

    if not response.ok:
        error_path = OUTPUT_DIR / (
            "assemblyai_error_"
            + datetime.now(timezone.utc).strftime(
                "%Y%m%d_%H%M%S_%f"
            )
            + ".json"
        )

        save_json(error_path, {
            "stage": stage,
            "http_status": response.status_code,
            "response_body": response.text,
        })

        print("Error details saved:", error_path)
        raise RuntimeError(f"AssemblyAI {stage} failed.")

    return response.json()


def main():
    api_key = os.getenv("ASSEMBLYAI_API_KEY", "")

    if len(api_key) < 20:
        raise RuntimeError(
            "AssemblyAI API key missing or incomplete."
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
        "assemblyai_native_response_v1.json"
    )

    summary_path = OUTPUT_DIR / (
        "assemblyai_connectivity_summary_v1.json"
    )

    job_path = OUTPUT_DIR / (
        "assemblyai_submitted_job_v1.json"
    )

    if any(p.exists() for p in [
        native_path, summary_path, job_path
    ]):
        raise RuntimeError(
            "Previous test artifacts exist. "
            "Inspect them before submitting another request."
        )

    headers = {"authorization": api_key}

    print("Endpoint:", BASE_URL)
    print("Request configuration:", CONFIG)
    print("Audio duration:", duration)
    print("Synthetic audio hash: PASS")
    print("Uploading synthetic audio only...")

    started = time.perf_counter()

    upload_response = requests.post(
        BASE_URL + "/v2/upload",
        headers={
            **headers,
            "content-type": "application/octet-stream",
        },
        data=audio_bytes,
        timeout=60,
    )

    upload = check_response(upload_response, "Upload")

    submission = requests.post(
        BASE_URL + "/v2/transcript",
        headers=headers,
        json={
            "audio_url": upload["upload_url"],
            **CONFIG,
        },
        timeout=60,
    )

    job = check_response(submission, "Submission")
    transcript_id = job["id"]

    save_json(job_path, job)

    print("Transcript ID:", transcript_id)

    polling_url = (
        BASE_URL + "/v2/transcript/" + transcript_id
    )

    deadline = time.monotonic() + 300

    while True:
        response = requests.get(
            polling_url,
            headers=headers,
            timeout=30,
        )

        result = check_response(response, "Polling")
        status = result["status"]

        print("Transcription status:", status)

        if status in {"completed", "error"}:
            break

        if time.monotonic() >= deadline:
            raise TimeoutError(
                "Polling timed out. Inspect the existing "
                "transcript ID before retrying."
            )

        time.sleep(3)

    elapsed = time.perf_counter() - started

    save_json(native_path, result)

    if status == "error":
        raise RuntimeError(
            f"Transcription failed: {result.get('error')}"
        )

    words = result.get("words") or []
    transcript = result.get("text") or ""

    timestamps_valid = bool(words) and all(
        0 <= word["start"] <= word["end"]
        <= duration * 1000 + 1
        for word in words
    )

    timestamps_monotonic = all(
        words[i]["start"] >= words[i - 1]["start"]
        for i in range(1, len(words))
    )

    summary = {
        "test_type": "synthetic_connectivity_only",
        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "endpoint": BASE_URL,
        "request_configuration": CONFIG,
        "audio_sha256": audio_sha256,
        "audio_duration_seconds": duration,
        "transcript_id": transcript_id,
        "status": status,
        "speech_model_used": result.get(
            "speech_model_used"
        ),
        "speech_model": result.get("speech_model"),
        "domain_returned": result.get("domain"),
        "warnings": result.get("warnings"),
        "request_elapsed_seconds": elapsed,
        "transcript": transcript,
        "exact_text_match": transcript == EXPECTED_TEXT,
        "word_count": len(words),
        "timestamp_unit": "milliseconds",
        "basic_timestamp_validation": timestamps_valid,
        "timestamps_monotonic": timestamps_monotonic,
        "first_three_words": words[:3],
        "last_three_words": words[-3:],
        "provider_log_verified": False,
        "dataset_audio_uploaded": False,
        "model_improvement_opt_out_verified": False,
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
    print("Actual model and Medical Mode verification: PENDING")
    print("Provider privacy verification: PENDING")


if __name__ == "__main__":
    main()
