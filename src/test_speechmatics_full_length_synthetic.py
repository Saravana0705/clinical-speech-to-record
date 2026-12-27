"""Speechmatics EU1 Oak 1 synthetic feasibility. No PriMock57 inputs.
Default: offline verification. --execute: one new job. --delete-remote:
delete only this previously saved synthetic job, after checksum verification.
Run from the repository root. Never put API keys into files or arguments.
"""
import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
import wave
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("results/asr/api_full_length_synthetic_v1")
ENDPOINT = "https://eu1.asr.api.speechmatics.com/v2/jobs"
CONFIG = {
    "type": "transcription",
    "transcription_config": {
        "model": "oak-1", "language": "multi", "language_hints": ["en"]
    }
}
INPUTS = {
    "2min": (120, 240,
        "1a17382cd3bfc16b48df3ca99094a1b573523aa562e3a097da67efeddf70d197",
        "09a2b3887f578b22aa2fa9f537d495036ffd381079f1c519611f62931a1e9778"),
    "15min": (900, 1881,
        "0dea2aecad7a4e5808d28bc4b91951425efbebe9700b1444605633c0605dbccf",
        "85a36e2f8d414f8875a6e89fc4fa51213c903d1fb94b82895790a8a93a5d9241")
}

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def now():
    return datetime.now(timezone.utc).isoformat()

def write_bytes(path, data):
    with path.open("xb") as f:
        f.write(data)
    require(path.read_bytes() == data, f"Read-back failed: {path}")

def write_json(path, data):
    write_bytes(path, (json.dumps(data, indent=2, allow_nan=False) + "\n").encode("utf-8"))

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def normalize(text):
    return " ".join(re.sub(r"[^a-z0-9\s]", " ", text.lower()).split())

def verify(recording):
    duration, nwords, audio_hash, reference_hash = INPUTS[recording]
    name = f"synthetic_clinical_{recording}_v1"
    audio, reference = ROOT / (name + ".wav"), ROOT / (name + ".txt")
    require(sha(audio) == audio_hash, "Unexpected audio SHA256")
    require(sha(reference) == reference_hash, "Unexpected reference SHA256")
    evidence = read_json(ROOT / "elevenlabs" / name / "request.json")
    require(evidence["dataset_audio_used"] is False, "Dataset audio forbidden")
    require(evidence["audio_sha256"] == audio_hash and evidence["reference_sha256"] == reference_hash,
            "Historical input differs")
    require(evidence["input_duration_seconds"] == duration, "Historical duration differs")
    with wave.open(str(audio), "rb") as wav:
        require(wav.getframerate() == 16000 and wav.getnchannels() == 1, "Unexpected WAV format")
        require(abs(wav.getnframes() / wav.getframerate() - duration) < .001, "Duration differs")
    require(len(normalize(reference.read_text(encoding="utf-8-sig")).split()) == nwords, "Reference count differs")
    print(f"Synthetic input verification: PASS | {name} | {duration}s | {nwords} words")
    return audio, reference, duration, ROOT / "speechmatics" / name

def inspect_native(native, duration):
    results = native["results"]
    require(isinstance(results, list) and results, "Missing native results")
    types = Counter()
    words = []
    counts = dict(invalid_timestamps=0, nonmonotonic_starts=0,
                  out_of_bounds=0, zero_duration=0, overlaps=0)
    previous_start = previous_end = None
    for i, token in enumerate(results):
        kind = token["type"]
        types[kind] += 1
        if kind != "word":
            continue
        alt = token["alternatives"][0]
        content = alt["content"]
        require(isinstance(content, str) and content.strip(), "Invalid word content")
        start, end = token.get("start_time"), token.get("end_time")
        words.append({"native_index": i, "text": content, "start": start, "end": end,
                      "confidence": alt.get("confidence")})
        if (not isinstance(start, (int, float)) or not isinstance(end, (int, float))
                or not math.isfinite(start) or not math.isfinite(end) or end < start):
            counts["invalid_timestamps"] += 1
            continue
        counts["out_of_bounds"] += int(start < 0 or end > duration + 0.001)
        counts["zero_duration"] += int(start == end)
        if previous_start is not None:
            counts["nonmonotonic_starts"] += int(start < previous_start)
            counts["overlaps"] += int(start < previous_end - 1e-6)
        previous_start, previous_end = start, end
    require(words, "No native word tokens")
    return words, dict(types), counts

def api_session():
    import requests
    key = os.environ.get("SPEECHMATICS_API_KEY")
    require(bool(key), "Set SPEECHMATICS_API_KEY securely in the current terminal")
    session = requests.Session()
    session.headers.update({"Authorization": f"Bearer {key}"})
    # Explicitly disable transport retries.
    session.mount("https://", requests.adapters.HTTPAdapter(max_retries=0))
    return session

def response_file(path, response, allowed):
    write_bytes(path, response.content)
    print(f"{path.name}: HTTP {response.status_code}")
    require(response.status_code in allowed, f"Unexpected HTTP {response.status_code}; inspect saved response; do not resubmit")

def run(audio, reference, duration, out):
    import jiwer
    with api_session() as session:
        # Exclusive output directory creation before any submission.
        out.mkdir(parents=True, exist_ok=False)
        request = {
            "endpoint": ENDPOINT, "region": "EU1", "config": CONFIG,
            "requested_model": "oak-1", "dataset_audio_used": False,
            "workspace_training_opt_out_observed": True,
            "audio_sha256": sha(audio), "reference_sha256": sha(reference),
            "input_duration_seconds": duration, "timestamp_utc": now(),
            "script_sha256": sha(Path(__file__)), "automatic_submission_retries": False
        }
        write_json(out / "request.json", request)
        start = time.monotonic()
        with audio.open("rb") as stream:
            response = session.post(ENDPOINT + "/", data={"config": json.dumps(CONFIG)},
                files={"data_file": (audio.name, stream, "audio/wav")},
                timeout=(30, 180), allow_redirects=False)
        response_file(out / "submission.json", response, {201})
        job_id = response.json()["id"]
        require(isinstance(job_id, str) and re.fullmatch(r"[A-Za-z0-9_-]+", job_id), "Invalid job ID")
        write_json(out / "job_id.json", {"id": job_id, "submitted_at_utc": now()})
        print("Job ID:", job_id, flush=True)
        url = ENDPOINT + "/" + job_id
        deadline = time.monotonic() + 900
        poll = 0
        while True:
            require(time.monotonic() < deadline, "Polling timed out; preserve job ID; do not resubmit")
            poll += 1
            response = session.get(url, params={"wait": 0}, timeout=(30, 45), allow_redirects=False)
            response_file(out / f"poll_{poll:04d}.json", response, {200})
            job = response.json()["job"]
            require(job["id"] == job_id, "Unexpected job ID")
            status = job["status"]
            print("Job status:", status, flush=True)
            if status == "done":
                break
            require(status in {"running", "created", "queued", "pending"}, f"Unexpected terminal/status state: {status}")
            time.sleep(3)
        elapsed = time.monotonic() - start
        write_bytes(out / "job_details.json", response.content)
        response = session.get(url + "/transcript", params={"format": "json-v2"}, timeout=(30, 90), allow_redirects=False)
        response_file(out / "native_response.json", response, {200})
        native = response.json()
        require(native["job"]["id"] == job_id, "Native job ID mismatch")
        response = session.get(url + "/transcript", params={"format": "txt"}, timeout=(30, 90), allow_redirects=False)
        response_file(out / "transcript.txt", response, {200})
        transcript = response.content.decode("utf-8-sig")
        require(bool(normalize(transcript)), "Empty transcript")
        words, types, timestamps = inspect_native(native, duration)
        write_json(out / "native_words.json", words)
        ref = normalize(reference.read_text(encoding="utf-8-sig"))
        hyp = normalize(transcript)
        result = jiwer.process_words(ref, hyp)
        metadata = native.get("metadata") or {}
        echoed_config = job.get("config") or {}
        echoed_model = (echoed_config.get("transcription_config") or {}).get("model")
        # Echoed settings are NOT independent backend identity verification.
        critical = sum(timestamps[k] for k in ("invalid_timestamps", "nonmonotonic_starts", "out_of_bounds"))
        summary = {
            "status": "REVIEW" if critical or (echoed_model is not None and echoed_model != "oak-1") else "PASS",
            "timestamp_quality": "REVIEW" if any(timestamps.values()) else "PASS",
            "dataset_audio_used": False, "requested_model": "oak-1",
            "echoed_config_model": echoed_model,
            "native_model_metadata": metadata.get("model"),
            "returned_model_version": metadata.get("model_version"),
            "native_format_version": native.get("format"),
            "job_id": job_id, "input_duration_seconds": duration,
            "reported_duration_seconds": job.get("duration"),
            "elapsed_to_observed_done_seconds": elapsed,
            "real_time_factor": elapsed / duration,
            "native_token_counts": types, "word_count": len(words), **timestamps,
            "reference_words": len(ref.split()), "substitutions": result.substitutions,
            "deletions": result.deletions, "insertions": result.insertions,
            "diagnostic_wer": result.wer, "diagnostic_cer": jiwer.cer(ref, hyp),
            "normalization": "lowercase ASCII alphanumeric; punctuation replaced by spaces; whitespace collapsed",
            "normalized_native_word_text_matches_txt": normalize(" ".join(w["text"] for w in words)) == hyp,
            "workspace_training_opt_out_observed": True,
            "provider_zero_retention_verified": False,
            "actual_credits_used": None,
            "remote_deletion": "pending_separate_command"
        }
        write_json(out / "summary.json", summary)
        manifest = {p.name: sha(p) for p in sorted(out.iterdir()) if p.is_file()}
        write_json(out / "evidence_sha256.json", manifest)
        require(all(sha(out / name) == digest for name, digest in manifest.items()), "Evidence hash mismatch")
        print(json.dumps(summary, indent=2, allow_nan=False))
        require(summary["status"] == "PASS", "Technical review required; no further submission")
        print("\nSPEECHMATICS SYNTHETIC FEASIBILITY: PASS")
        print("Remote deletion pending; use --delete-remote after reviewing results.")

def delete_remote(audio, reference, out):
    require(out.is_dir(), "No local evidence")
    require(not (out / "deletion_attempt.json").exists(), "Deletion already attempted; inspect receipt before any further action")
    manifest = read_json(out / "evidence_sha256.json")
    required = {"request.json", "submission.json", "job_id.json", "job_details.json",
                "native_response.json", "transcript.txt", "native_words.json", "summary.json"}
    require(required.issubset(manifest), "Incomplete evidence")
    require(all(Path(name).name == name and sha(out / name) == digest for name, digest in manifest.items()),
            "Evidence verification failed")
    request = read_json(out / "request.json")
    summary = read_json(out / "summary.json")
    require(request["dataset_audio_used"] is False and request["audio_sha256"] == sha(audio)
            and request["reference_sha256"] == sha(reference), "Not a verified synthetic job")
    job_id = read_json(out / "job_id.json")["id"]
    require(job_id == summary["job_id"] == read_json(out / "native_response.json")["job"]["id"]
            == read_json(out / "job_details.json")["job"]["id"]
            == read_json(out / "submission.json")["id"], "Job ID mismatch")
    require(re.fullmatch(r"[A-Za-z0-9_-]+", job_id), "Invalid job ID")
    with api_session() as session:
        write_json(out / "deletion_attempt.json", {"id": job_id, "timestamp_utc": now()})
        response = session.delete(ENDPOINT + "/" + job_id, timeout=(30, 60), allow_redirects=False)
        write_json(out / "deletion_http.json", {"status": response.status_code, "timestamp_utc": now()})
        response_file(out / "deletion_response.json", response, {200})
        require(response.json()["job"]["id"] == job_id, "Deletion response job ID differs")
        print("SPEECHMATICS REMOTE JOB DELETION: PASS")
        print("Local evidence preserved. Transcription jobs submitted: 0")

def self_test():
    sample = {"results": [
        {"type": "word", "start_time": 0.1, "end_time": 0.4, "alternatives": [{"content": "Hello"}]},
        {"type": "punctuation", "start_time": 0.4, "end_time": 0.4, "alternatives": [{"content": "."}]},
        {"type": "word", "start_time": 0.5, "end_time": 0.5, "alternatives": [{"content": "world"}]}
    ]}
    words, types, counts = inspect_native(sample, 1)
    require(len(words) == 2 and counts["zero_duration"] == 1 and not counts["overlaps"], "Parser regression")
    require(types == {"word": 2, "punctuation": 1}, "Token type regression")
    require(normalize("Type 2, 500 mg!") == "type 2 500 mg", "Normalizer regression")
    print("Offline parser fixture: PASS")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", choices=INPUTS, default="2min")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--execute", action="store_true")
    action.add_argument("--delete-remote", action="store_true")
    action.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    self_test()
    if args.self_test:
        return
    audio, reference, duration, out = verify(args.recording)
    print("Requested model: oak-1 | Region: EU1 | Dataset audio used: False")
    if args.execute:
        require(not out.exists(), "Output folder already exists. Do not resubmit; inspect saved evidence.")
        run(audio, reference, duration, out)
    elif args.delete_remote:
        delete_remote(audio, reference, out)
    else:
        print("Existing output:", out.exists())
        print("Output:", out)
        print("DRY RUN: PASS | API requests submitted: 0")

if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        # Do not expose credentials or response bodies in terminal logs.
        if isinstance(exc, RuntimeError):
            print("STOP:", str(exc), file=sys.stderr)
        else:
            print("STOP:", type(exc).__name__, "(inspect local evidence; do not resubmit)", file=sys.stderr)
        sys.exit(1)
