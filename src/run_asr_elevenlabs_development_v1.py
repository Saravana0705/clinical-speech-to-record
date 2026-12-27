"""Resumable ElevenLabs Scribe v2 Medical development benchmark.

Default execution is local-only. Network submission requires --execute,
an explicit selection, a current credit allowance, and a reviewed local
data-handling eligibility record. No retry or reference-derived prompting.
"""
import argparse
import hashlib
import json
import math
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUDIO = ROOT / "data/raw/primock57/audio"
SPLIT = ROOT / "configs/primock57_split_v1.json"
SOURCE_MANIFEST = ROOT / "results/asr/deepgram_nova3_medical_eu_dev_v1/input_manifest_v3.json"
SYNTHETIC = ROOT / "results/asr/api_full_length_synthetic_v1/elevenlabs"
OUTPUT = ROOT / "results/asr/elevenlabs_scribe_v2_medical_dev_v1"
ENDPOINT = "https://api.elevenlabs.io/v1/speech-to-text"
PARAMETERS = {
    "model_id": "scribe_v2_medical",
    "language_code": "eng",
    "timestamps_granularity": "word",
    "diarize": "false",
    "tag_audio_events": "false",
    "no_verbatim": "false",
}
LOGGING = True
TIMEOUT = (30, 600)
CREDIT_RATE = 500 / 900
MIN_CREDIT_BUFFER = 100
REQUIRED = (
    "request.json", "http.json", "native_response.json",
    "transcript.txt", "word_transcript.txt", "summary.json",
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save_json(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False, allow_nan=False)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def normalize(text):
    return " ".join(re.sub(r"[^a-z0-9\s]", " ", text.lower()).split())


def numeric(value):
    return type(value) in (int, float) and math.isfinite(value)


def parse_native(native, duration):
    require(isinstance(native, dict), "Native response must be an object.")
    transcript = native.get("text", "")
    tokens = native.get("words", [])
    require(isinstance(transcript, str), "Invalid transcript type.")
    require(isinstance(tokens, list), "Invalid native token list.")
    require(all(isinstance(t, dict) and isinstance(t.get("text"), str)
                for t in tokens), "Invalid native token.")
    words = [token for token in tokens if token.get("type") == "word"]
    invalid = backward = bounds = zero = overlap = 0
    previous_start = previous_end = None

    for word in words:
        start, end = word.get("start"), word.get("end")
        if not (numeric(start) and numeric(end) and end >= start):
            invalid += 1
            continue
        bounds += int(start < -1e-6 or end > duration + 1e-6)
        zero += int(start == end)
        backward += int(previous_start is not None and start < previous_start - 1e-6)
        overlap += int(previous_end is not None and start < previous_end - 1e-6)
        previous_start, previous_end = start, end

    # Preserve spacing and punctuation using the provider's full token sequence.
    reconstructed = "".join(token["text"] for token in tokens)
    text_match = normalize(reconstructed) == normalize(transcript)
    passed = bool(normalize(transcript) and words and text_match
                  and not (invalid or backward or bounds))
    return transcript, reconstructed, {
        "status": "PASS" if passed else "REVIEW",
        "timestamp_quality": (
            "PASS" if passed and not (zero or overlap) else "REVIEW"
        ),
        "requested_model": PARAMETERS["model_id"],
        "returned_model_id": native.get("model_id"),
        "returned_model_version": native.get("model_version"),
        "transcription_id": native.get("transcription_id"),
        "language_code": native.get("language_code"),
        "reported_duration_seconds": None,
        "native_token_count": len(tokens),
        "word_count": len(words),
        "invalid_timestamps": invalid,
        "nonmonotonic_starts": backward,
        "out_of_bounds": bounds,
        "zero_duration": zero,
        "overlaps": overlap,
        "token_text_matches_transcript": text_match,
    }


def verify_synthetic_configuration():
    manifest = read_json(SYNTHETIC / "synthetic_evidence_manifest_v1.json")
    require(manifest["files_verified"] == 10, "Synthetic evidence count mismatch.")
    expected_paths = {
        SYNTHETIC / f"synthetic_clinical_{length}_v1" / name
        for length in ("2min", "15min")
        for name in ("request.json", "http.json", "native_response.json",
                     "transcript.txt", "summary.json")
    }
    observed_paths = set()
    for entry in manifest["files"]:
        path = (ROOT / entry["path"]).resolve()
        require(path in expected_paths, "Unexpected evidence path.")
        require(path not in observed_paths, "Duplicate evidence path.")
        require(path.stat().st_size == entry["bytes"] and sha(path) == entry["sha256"],
                "Synthetic evidence changed.")
        observed_paths.add(path)
    require(observed_paths == expected_paths, "Missing synthetic evidence.")
    for length in ("2min", "15min"):
        folder = SYNTHETIC / f"synthetic_clinical_{length}_v1"
        request = read_json(folder / "request.json")
        require(request["endpoint"] == ENDPOINT and request["parameters"] == PARAMETERS
                and request["enable_logging"] is LOGGING
                and request["zero_retention_mode_requested"] is False
                and request["dataset_audio_used"] is False
                and request["timeout_seconds"] == list(TIMEOUT), "Synthetic settings mismatch.")
        require(request["workspace_training_opt_out_observed"] is True,
                "Historical training opt-out was not observed.")
        duration = request["input_duration_seconds"]
        _, _, parsed = parse_native(read_json(folder / "native_response.json"), duration)
        original = read_json(folder / "summary.json")
        keys = ("status", "native_token_count", "word_count", "invalid_timestamps",
                "nonmonotonic_starts", "out_of_bounds", "zero_duration",
                "overlaps", "token_text_matches_transcript")
        require(all(parsed[k] == original[k] for k in keys),
                "Synthetic parser regression.")
        print(f"Synthetic parser regression ({length}): PASS")


def estimated_credits(entries):
    return sum(math.ceil(row["duration_seconds"] * CREDIT_RATE) for row in entries)


def freeze_manifest(recordings):
    manifest = {
        "experiment_id": OUTPUT.name,
        "provider": "ElevenLabs",
        "requested_model": PARAMETERS["model_id"],
        "endpoint": ENDPOINT,
        "parameters": PARAMETERS,
        "enable_logging": LOGGING,
        "zero_retention_mode_requested": False,
        "timeout_seconds": list(TIMEOUT),
        "automatic_retries": False,
        "reference_derived_prompting": False,
        "reserved_evaluation_cases_used": False,
        "source_manifest_sha256": sha(SOURCE_MANIFEST),
        "split_sha256": sha(SPLIT),
        "synthetic_evidence_manifest_sha256": sha(SYNTHETIC / "synthetic_evidence_manifest_v1.json"),
        "recordings": recordings,
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / "input_manifest_v1.json"
    if path.exists():
        require(read_json(path) == manifest, "Frozen development manifest mismatch.")
    else:
        save_json(path, manifest)
    return path


def recording_directory(entry):
    return OUTPUT / "recordings" / entry["case_id"] / entry["speaker"]


def checkpoint_status(entry, manifest_hash):
    folder = recording_directory(entry)
    if not folder.exists():
        return "NOT_STARTED"
    if not all((folder / name).is_file() for name in REQUIRED):
        return "INCOMPLETE"
    request = read_json(folder / "request.json")
    summary = read_json(folder / "summary.json")
    http = read_json(folder / "http.json")
    require(request["manifest_sha256"] == manifest_hash
            and request["audio_sha256"] == entry["audio_sha256"]
            and request["parameters"] == PARAMETERS
            and request["enable_logging"] is LOGGING, "Checkpoint configuration mismatch.")
    require(all(summary[k] == entry[k] for k in entry), "Checkpoint identity mismatch.")
    require(http["status"] == 200 and summary["dataset_audio_used"] is True,
            "Checkpoint not a successful development response.")
    for name in ("native_response", "transcript", "word_transcript"):
        extension = ".json" if name == "native_response" else ".txt"
        require(sha(folder / (name + extension)) == summary[name + "_sha256"],
                "Checkpoint evidence hash mismatch.")
    _, _, parsed = parse_native(read_json(folder / "native_response.json"),
                                entry["duration_seconds"])
    require(all(summary[k] == v for k, v in parsed.items()), "Checkpoint parser mismatch.")
    return summary["status"]


def eligibility_record():
    # Deliberately separate from the immutable audio manifest. This record
    # must document a genuine confirmed decision, not a bypass or assumption.
    path = OUTPUT / "eligibility_decision_v1.json"
    require(path.is_file(), "DATA-HANDLING HOLD: no reviewed eligibility record.")
    decision = read_json(path)
    require(decision.get("dataset") == "PriMock57"
            and decision.get("provider") == "ElevenLabs"
            and decision.get("account_plan") == "free"
            and decision.get("requested_model") == PARAMETERS["model_id"]
            and decision.get("enable_logging") is True
            and decision.get("training_opt_out_confirmed") is True
            and decision.get("development_submission_eligible") is True
            and decision.get("reserved_evaluation_cases_authorized") is False
            and isinstance(decision.get("decision_basis"), str)
            and bool(decision["decision_basis"].strip())
            and isinstance(decision.get("reviewed_on"), str)
            and bool(decision["reviewed_on"].strip()),
            "DATA-HANDLING HOLD: eligibility record is incomplete or incompatible.")
    return sha(path)


def infer_recording(entry, key, manifest_hash, decision_hash):
    import requests

    audio_path = AUDIO / entry["recording"]
    audio = audio_path.read_bytes()
    require(hashlib.sha256(audio).hexdigest() == entry["audio_sha256"],
            "Audio changed after inventory validation.")
    folder = recording_directory(entry)
    folder.mkdir(parents=True, exist_ok=False)

    save_json(folder / "request.json", {
        **entry,
        "provider": "ElevenLabs",
        "endpoint": ENDPOINT,
        "parameters": PARAMETERS,
        "enable_logging": LOGGING,
        "zero_retention_mode_requested": False,
        "workspace_training_opt_out_confirmed_by_operator": True,
        "eligibility_decision_sha256": decision_hash,
        "dataset_audio_used": True,
        "reserved_evaluation_cases_used": False,
        "manifest_sha256": manifest_hash,
        "script_sha256": sha(Path(__file__)),
        "requests_version": requests.__version__,
        "timestamp_utc": utc_now(),
        "timeout_seconds": list(TIMEOUT),
        "automatic_retries": False,
    })

    started = time.perf_counter()
    try:
        # Same multipart request and timeout as the successful synthetic test.
        response = requests.post(
            ENDPOINT,
            params={"enable_logging": "true"},
            headers={"xi-api-key": key},
            files={"file": (audio_path.name, audio, "audio/wav")},
            data=PARAMETERS,
            timeout=TIMEOUT,
            allow_redirects=False,
        )
    except requests.RequestException as exc:
        save_json(folder / "error.json", {
            "exception_type": type(exc).__name__,
            "elapsed_seconds": time.perf_counter() - started,
        })
        raise RuntimeError("Request failed; evidence retained; no automatic retry.") from None

    elapsed = time.perf_counter() - started
    native_path = folder / "native_response.json"
    native_path.write_bytes(response.content)
    request_id = response.headers.get("request-id")
    save_json(folder / "http.json", {
        "status": response.status_code,
        "request_id": request_id,
        "elapsed_seconds": elapsed,
    })
    require(response.status_code == 200,
            f"HTTP {response.status_code}; evidence retained; no automatic retry.")
    try:
        transcript, reconstructed, summary = parse_native(
            response.json(), entry["duration_seconds"]
        )
    except (ValueError, TypeError, RuntimeError) as exc:
        save_json(folder / "error.json", {"stage": "parse", "exception_type": type(exc).__name__})
        raise RuntimeError("Native response requires review; no automatic retry.") from None

    transcript_path = folder / "transcript.txt"
    reconstructed_path = folder / "word_transcript.txt"
    # Preserve native text; native_response.json is kept byte-exact.
    transcript_path.write_bytes(transcript.encode("utf-8"))
    reconstructed_path.write_bytes(reconstructed.encode("utf-8"))
    summary.update({
        **entry,
        "dataset_audio_used": True,
        "reserved_evaluation_cases_used": False,
        "request_id": request_id,
        "request_elapsed_seconds": elapsed,
        "real_time_factor": elapsed / entry["duration_seconds"],
        "native_response_sha256": sha(native_path),
        "transcript_sha256": sha(transcript_path),
        "word_transcript_sha256": sha(reconstructed_path),
        "actual_cost_usd": None,
        "actual_credits_used": None,
        "workspace_training_opt_out_confirmed_by_operator": True,
        "provider_zero_retention_verified": False,
    })
    save_json(folder / "summary.json", summary)
    print(summary["status"], "| Words:", summary["word_count"],
          "| Runtime:", round(elapsed, 2), "| Timestamp quality:", summary["timestamp_quality"],
          "| Zero duration:", summary["zero_duration"], "| Overlaps:", summary["overlaps"], flush=True)
    require(summary["status"] == "PASS", "Result requires review; evidence retained; no retry.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--case-id")
    selection.add_argument("--all", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--available-credits", type=int)
    args = parser.parse_args()
    if args.execute and not (args.case_id or args.all):
        parser.error("--execute requires --case-id or --all.")
    if args.execute and (args.available_credits is None or args.available_credits < 0):
        parser.error("--execute requires a current --available-credits value.")

    # Existing verified, read-only inventory routine from the Azure experiment.
    from run_asr_azure_development_v1 import prepare_inventory

    verify_synthetic_configuration()
    recordings = prepare_inventory()
    require(len(recordings) == 24 and len({r["case_id"] for r in recordings}) == 12,
            "Unexpected development inventory.")
    require(abs(sum(r["duration_seconds"] for r in recordings) - 12270.18) < 0.001,
            "Development duration mismatch.")
    selected = [r for r in recordings if args.case_id is None or r["case_id"] == args.case_id]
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
            raise RuntimeError("Incomplete or review checkpoint; stop before further requests.")

    credits = estimated_credits(pending)
    print("\nExperiment:", OUTPUT.name)
    print("Frozen input manifest: PASS")
    print("Manifest SHA256:", manifest_hash)
    print("Selected recordings:", len(selected))
    print("Completed checkpoints:", len(selected) - len(pending))
    print("Pending recordings:", len(pending))
    print("Pending audio seconds:", round(sum(r["duration_seconds"] for r in pending), 3))
    print("Estimated pending credits:", credits)
    print("Reserved evaluation cases used: False")

    if not args.execute:
        print("Eligibility record exists:", (OUTPUT / "eligibility_decision_v1.json").is_file())
        print("\nDRY RUN: PASS")
        print("API requests submitted: 0")
        return

    decision_hash = eligibility_record()
    require(args.available_credits >= credits + MIN_CREDIT_BUFFER,
            "Insufficient estimated credit allowance including safety buffer.")
    key = os.environ.get("ELEVENLABS_API_KEY", "")
    require(len(key) >= 20 and key == key.strip(), "Missing or incomplete ElevenLabs API key.")
    for entry in pending:
        require(eligibility_record() == decision_hash, "Eligibility record changed during execution.")
        print("\nSubmitting:", entry["recording"], "| Duration:", entry["duration_seconds"], flush=True)
        infer_recording(entry, key, manifest_hash, decision_hash)
    print("\nSELECTED DEVELOPMENT EXECUTION: PASS")


if __name__ == "__main__":
    main()
