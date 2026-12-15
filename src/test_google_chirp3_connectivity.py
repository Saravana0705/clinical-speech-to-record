
import hashlib
import json
import re
import time
import wave
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import google.auth
from google.api_core.client_options import ClientOptions
from google.cloud.speech_v2 import SpeechClient
from google.cloud.speech_v2.types import cloud_speech


PROJECT_ID = "project-679cf89a-4ee6-4d5f-8af"
REGION = "eu"
ENDPOINT = "eu-speech.googleapis.com"
MODEL = "chirp_3"
LANGUAGE = "en-GB"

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


def save_json(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)


def normalize(text):
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def main():
    raw_path = OUTPUT / "google_chirp3_native_v1.json"
    summary_path = OUTPUT / "google_chirp3_summary_v1.json"
    request_path = OUTPUT / "google_chirp3_request_v1.json"
    error_path = OUTPUT / "google_chirp3_error_v1.json"

    for path in (
        raw_path, summary_path, request_path, error_path
    ):
        if path.exists():
            raise FileExistsError(
                f"Existing evidence must be preserved: {path}"
            )

    audio_bytes = AUDIO.read_bytes()
    audio_hash = hashlib.sha256(audio_bytes).hexdigest()

    assert audio_hash == EXPECTED_SHA256, (
        "Unexpected audio file. Request cancelled."
    )

    with wave.open(str(AUDIO), "rb") as wav:
        duration = wav.getnframes() / wav.getframerate()
        sample_rate = wav.getframerate()
        channels = wav.getnchannels()

    assert 0 < duration < 60
    assert len(audio_bytes) < 10_000_000

    credentials, detected_project = google.auth.default(
        scopes=[
            "https://www.googleapis.com/auth/cloud-platform"
        ]
    )

    quota_project = getattr(
        credentials, "quota_project_id", None
    )

    assert quota_project == PROJECT_ID, (
        f"Unexpected ADC quota project: {quota_project}"
    )

    recognizer = (
        f"projects/{PROJECT_ID}/locations/"
        f"{REGION}/recognizers/_"
    )

    config = cloud_speech.RecognitionConfig(
        auto_decoding_config=(
            cloud_speech.AutoDetectDecodingConfig()
        ),
        language_codes=[LANGUAGE],
        model=MODEL,
        features=cloud_speech.RecognitionFeatures(
            enable_word_time_offsets=True,
            enable_automatic_punctuation=True,
            profanity_filter=False,
        ),
    )

    request = cloud_speech.RecognizeRequest(
        recognizer=recognizer,
        config=config,
        content=audio_bytes,
    )

    request_metadata = {
        "requested_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "project_id": PROJECT_ID,
        "adc_detected_project": detected_project,
        "adc_quota_project": quota_project,
        "region": REGION,
        "endpoint": ENDPOINT,
        "recognizer": recognizer,
        "requested_model": MODEL,
        "language": LANGUAGE,
        "method": "synchronous_recognize",
        "word_timestamps": True,
        "automatic_punctuation": True,
        "profanity_filter": False,
        "diarization": False,
        "phrase_adaptation": False,
        "custom_prompt": False,
        "audio_file": AUDIO.name,
        "audio_sha256": audio_hash,
        "audio_duration_seconds": duration,
        "sample_rate_hz": sample_rate,
        "channels": channels,
        "dataset_audio_uploaded": False,
        "package_versions": {
            name: version(name)
            for name in (
                "google-cloud-speech",
                "google-auth",
                "google-api-core",
                "grpcio",
                "protobuf",
                "proto-plus",
            )
        },
    }

    save_json(request_path, request_metadata)

    print("Audio SHA256: PASS")
    print("ADC quota project: PASS")
    print("Endpoint:", ENDPOINT)
    print("Requested model:", MODEL)
    print("Language:", LANGUAGE)
    print("Audio duration:", round(duration, 4))
    print("Sending synthetic audio only...")

    started = time.perf_counter()

    try:
        client = SpeechClient(
            credentials=credentials,
            client_options=ClientOptions(
                api_endpoint=ENDPOINT,
                quota_project_id=PROJECT_ID,
            ),
        )

        response = client.recognize(
            request=request,
            retry=None,
            timeout=120,
        )

    except Exception as exc:
        save_json(
            error_path,
            {
                "error_type": type(exc).__name__,
                "message": str(exc),
                "elapsed_seconds": (
                    time.perf_counter() - started
                ),
            },
        )
        raise

    elapsed = time.perf_counter() - started

    native = json.loads(
        cloud_speech.RecognizeResponse.to_json(response)
    )

    save_json(raw_path, native)

    transcript_parts = []
    words = []
    detected_languages = []

    for result in response.results:
        if result.language_code:
            detected_languages.append(
                result.language_code
            )

        if not result.alternatives:
            continue

        alternative = result.alternatives[0]
        transcript_parts.append(alternative.transcript)

        for word in alternative.words:
            words.append({
                "text": word.word,
                "start_seconds": (
                    word.start_offset.total_seconds()
                ),
                "end_seconds": (
                    word.end_offset.total_seconds()
                ),
            })

    transcript = " ".join(transcript_parts).strip()

    invalid_timestamps = sum(
        not (
            0 <= word["start_seconds"]
            <= word["end_seconds"]
            <= duration + 0.1
        )
        for word in words
    )

    nonmonotonic_starts = sum(
        current["start_seconds"]
        < previous["start_seconds"]
        for previous, current in zip(words, words[1:])
    )

    zero_duration_words = sum(
        word["start_seconds"] == word["end_seconds"]
        for word in words
    )

    timestamps_pass = (
        bool(words)
        and invalid_timestamps == 0
        and nonmonotonic_starts == 0
    )

    word_text = " ".join(word["text"] for word in words)

    summary = {
        "completed_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "api_call": "PASS",
        "requested_model": MODEL,
        "returned_model_version": None,
        "endpoint": ENDPOINT,
        "requested_language": LANGUAGE,
        "detected_languages": detected_languages,
        "audio_sha256": audio_hash,
        "audio_duration_seconds": duration,
        "elapsed_seconds": elapsed,
        "expected_text": EXPECTED_TEXT,
        "transcript": transcript,
        "normalized_exact_match": (
            normalize(transcript)
            == normalize(EXPECTED_TEXT)
        ),
        "word_count": len(words),
        "invalid_timestamps": invalid_timestamps,
        "nonmonotonic_starts": nonmonotonic_starts,
        "zero_duration_words": zero_duration_words,
        "timestamp_validation": (
            "PASS" if timestamps_pass else "FAIL"
        ),
        "word_transcript_match": (
            normalize(word_text)
            == normalize(transcript)
        ),
        "dataset_audio_uploaded": False,
        "words": words,
    }

    save_json(summary_path, summary)

    print("\n--- Transcription ---")
    print(transcript)

    print("\n--- Validation ---")
    print("API call: PASS")
    print("Returned word count:", len(words))
    print("Invalid timestamps:", invalid_timestamps)
    print("Nonmonotonic starts:", nonmonotonic_starts)
    print("Zero-duration words:", zero_duration_words)
    print(
        "Timestamp validation:",
        summary["timestamp_validation"],
    )
    print(
        "Word/transcript match:",
        summary["word_transcript_match"],
    )
    print(
        "Normalized exact match:",
        summary["normalized_exact_match"],
    )
    print("Elapsed seconds:", round(elapsed, 4))
    print("Native response:", raw_path)
    print("Summary:", summary_path)

    if not transcript or not timestamps_pass:
        raise RuntimeError(
            "API responded, but technical validation failed."
        )

    print("\nGoogle Chirp 3 connectivity: PASS")


if __name__ == "__main__":
    main()
